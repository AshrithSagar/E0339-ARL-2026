"""Continuous 2-D systems discretised on a grid, and simulated from the grid policy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import override

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples.base import Example, GridLayout


class ContinuousSystem(ABC):
    """x_{t+1} = F(x_t, a_t, w_t) on R^2 with a margin l(x); vectorised over (..., 2)."""

    @abstractmethod
    def step(
        self, states: FloatArray, action: float, disturbance: float
    ) -> FloatArray: ...

    @abstractmethod
    def margin(self, states: FloatArray) -> FloatArray: ...


class DisturbanceLaw(ABC):
    """How nature picks w during a rollout."""

    @abstractmethod
    def draw(
        self,
        rng: np.random.Generator,
        system: ContinuousSystem,
        state: FloatArray,
        action: float,
    ) -> float: ...

    @abstractmethod
    def label(self) -> str: ...


@dataclass(frozen=True, slots=True)
class FiniteDisturbance(DisturbanceLaw):
    """Additive i.i.d. disturbance with finite support (the DESIGN or TRUE law)."""

    values: FloatArray
    probs: FloatArray
    name: str = "i.i.d."

    def __post_init__(self) -> None:
        if self.values.shape != self.probs.shape or self.values.ndim != 1:
            raise ValueError("values and probs must be matching 1-D arrays")
        if np.any(self.probs <= 0.0) or not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("probs must be strictly positive and sum to one")

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.choice(self.values, p=self.probs))

    @override
    def draw(
        self,
        rng: np.random.Generator,
        system: ContinuousSystem,
        state: FloatArray,
        action: float,
    ) -> float:
        return self.sample(rng)

    @override
    def label(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class GreedyAdversary(DisturbanceLaw):
    """Picks the support value that minimises the next margin (a one-step worst case)."""

    values: FloatArray

    @override
    def draw(
        self,
        rng: np.random.Generator,
        system: ContinuousSystem,
        state: FloatArray,
        action: float,
    ) -> float:
        nxt: FloatArray = np.stack(
            [system.step(state, action, float(w)) for w in self.values]
        )
        return float(self.values[int(np.argmin(system.margin(nxt)))])

    @override
    def label(self) -> str:
        return "greedy adversary"


@dataclass(frozen=True, slots=True)
class StateGrid:
    x: FloatArray
    y: FloatArray
    _points: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.x.size < 2 or self.y.size < 2:
            raise ValueError("each axis needs at least two nodes")
        gx, gy = np.meshgrid(self.x, self.y, indexing="ij")
        points: FloatArray = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        points.setflags(write=False)
        object.__setattr__(self, "_points", points)

    @classmethod
    def uniform(
        cls,
        x_bounds: tuple[float, float],
        n_x: int,
        y_bounds: tuple[float, float],
        n_y: int,
    ) -> StateGrid:
        return cls(np.linspace(*x_bounds, n_x), np.linspace(*y_bounds, n_y))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.x.size, self.y.size)

    @property
    def n_nodes(self) -> int:
        return self.x.size * self.y.size

    def points(self) -> FloatArray:
        """All nodes, shape (S, 2), flattened in C order (x major). Read-only."""
        return self._points

    def contains(self, states: FloatArray) -> BoolArray:
        return (
            (states[..., 0] >= self.x[0])
            & (states[..., 0] <= self.x[-1])
            & (states[..., 1] >= self.y[0])
            & (states[..., 1] <= self.y[-1])
        )

    def flat_index(self, i: IntArray, j: IntArray) -> IntArray:
        return (i * self.y.size + j).astype(np.intp)

    def nearest_node(self, state: FloatArray) -> int:
        """Flat index of the node nearest to one state (clamped onto the grid)."""
        i: int = int(AxisLocator.nearest(self.x, state[..., 0]))
        j: int = int(AxisLocator.nearest(self.y, state[..., 1]))
        return i * self.y.size + j


class AxisLocator:
    """Locates query coordinates on a sorted 1-D array of nodes."""

    @staticmethod
    def nearest(nodes: FloatArray, x: FloatArray) -> IntArray:
        """Nearest node, ties to the lower one. Out-of-range values clamp to the ends."""
        mids: FloatArray = 0.5 * (nodes[1:] + nodes[:-1])
        return np.searchsorted(mids, x, side="left").astype(np.intp)

    @staticmethod
    def bracket(nodes: FloatArray, x: FloatArray) -> tuple[IntArray, FloatArray]:
        """Left node and fractional position in [0, 1], clamped outside the axis."""
        idx: IntArray = np.clip(
            np.searchsorted(nodes, x, side="right") - 1, 0, nodes.size - 2
        ).astype(np.intp)
        t: FloatArray = np.clip(
            (x - nodes[idx]) / (nodes[idx + 1] - nodes[idx]), 0.0, 1.0
        )
        return idx, t


@dataclass(frozen=True, slots=True)
class Stencil:
    """Flat node indices and weights, each (K, *batch); weights sum to one over K."""

    nodes: IntArray
    weights: FloatArray


class Lookup(ABC):
    """Maps a continuous successor onto grid nodes; the weights become probabilities."""

    @abstractmethod
    def stencil(self, grid: StateGrid, states: FloatArray) -> Stencil: ...

    @abstractmethod
    def label(self) -> str: ...


class NearestLookup(Lookup):
    """Jump to the nearest node."""

    @override
    def stencil(self, grid: StateGrid, states: FloatArray) -> Stencil:
        i: IntArray = AxisLocator.nearest(grid.x, states[..., 0])
        j: IntArray = AxisLocator.nearest(grid.y, states[..., 1])
        nodes: IntArray = grid.flat_index(i, j)[np.newaxis]
        return Stencil(nodes=nodes, weights=np.ones(nodes.shape))

    @override
    def label(self) -> str:
        return "snap"


class LinearLookup(Lookup):
    """Jump to one of the four surrounding nodes with the bilinear weights."""

    @override
    def stencil(self, grid: StateGrid, states: FloatArray) -> Stencil:
        i, ti = AxisLocator.bracket(grid.x, states[..., 0])
        j, tj = AxisLocator.bracket(grid.y, states[..., 1])
        nodes: IntArray = np.stack(
            [
                grid.flat_index(i, j),
                grid.flat_index(i + 1, j),
                grid.flat_index(i, j + 1),
                grid.flat_index(i + 1, j + 1),
            ]
        )
        weights: FloatArray = np.stack(
            [(1 - ti) * (1 - tj), ti * (1 - tj), (1 - ti) * tj, ti * tj]
        )
        return Stencil(nodes=nodes, weights=weights)

    @override
    def label(self) -> str:
        return "linear"


class OutOfBounds(Enum):
    """What happens to a successor that leaves the grid."""

    CLAMP = "clamp"  # treat it as the nearest boundary point
    SINK = "sink"  # absorb it in an extra unsafe state


@dataclass(frozen=True, slots=True)
class GridMDPBuilder:
    """Discretises a ContinuousSystem: successor weights times P(w) are the transitions."""

    system: ContinuousSystem
    grid: StateGrid
    actions: FloatArray
    disturbance: FiniteDisturbance
    lookup: Lookup
    out_of_bounds: OutOfBounds = OutOfBounds.CLAMP
    sink_margin: float = -1.0

    @property
    def n_states(self) -> int:
        return self.grid.n_nodes + (1 if self.out_of_bounds is OutOfBounds.SINK else 0)

    def _kernel(self, action: float) -> tuple[IntArray, FloatArray]:
        points: FloatArray = self.grid.points()
        nodes: list[IntArray] = []
        probs: list[FloatArray] = []
        for w, p in zip(self.disturbance.values, self.disturbance.probs, strict=True):
            successor: FloatArray = self.system.step(points, action, float(w))
            stencil: Stencil = self.lookup.stencil(self.grid, successor)
            idx: IntArray = stencil.nodes.copy()
            weight: FloatArray = float(p) * stencil.weights
            if self.out_of_bounds is OutOfBounds.SINK:
                outside: BoolArray = ~self.grid.contains(successor)
                idx[:, outside] = self.grid.n_nodes
                weight[:, outside] = 0.0
                weight[0, outside] = float(p)
            nodes.append(idx)
            probs.append(weight)
        successors: IntArray = np.concatenate(nodes).T
        transition: FloatArray = np.concatenate(probs).T
        if self.out_of_bounds is OutOfBounds.SINK:
            sink: int = self.grid.n_nodes
            sink_row: IntArray = np.full((1, successors.shape[1]), sink, dtype=np.intp)
            sink_probs: FloatArray = np.zeros((1, transition.shape[1]))
            sink_probs[0, 0] = 1.0
            successors = np.vstack([successors, sink_row])
            transition = np.vstack([transition, sink_probs])
        return successors.astype(np.intp), transition

    def margin(self) -> FloatArray:
        grid_margin: FloatArray = self.system.margin(self.grid.points())
        if self.out_of_bounds is OutOfBounds.SINK:
            return np.append(grid_margin, self.sink_margin)
        return grid_margin

    def build(self) -> FiniteMDP:
        kernels = [self._kernel(float(a)) for a in self.actions]
        return FiniteMDP(
            margin=self.margin(),
            successors=np.stack([s for s, _ in kernels]),
            probs=np.stack([p for _, p in kernels]),
        )

    def layout(self, x_label: str, y_label: str) -> GridLayout:
        return GridLayout(self.grid.x, self.grid.y, x_label, y_label)


class GridExample(Example):
    """An example built from a ContinuousSystem on a grid (so it can also be simulated)."""

    @abstractmethod
    def builder(self) -> GridMDPBuilder: ...

    @property
    @abstractmethod
    def design_law(self) -> FiniteDisturbance: ...


@dataclass(frozen=True, slots=True)
class GridPolicy:
    """Acts on a continuous state by snapping it to the nearest node's action."""

    grid: StateGrid
    actions: FloatArray
    table: IntArray  # (S,), indexed like the grid MDP

    def action_at(self, state: FloatArray) -> float:
        return float(self.actions[self.table[self.grid.nearest_node(state)]])


@dataclass(frozen=True, slots=True)
class RolloutOutcome:
    min_margin: float
    steps: int

    @property
    def failed(self) -> bool:
        """Entered the unsafe set {l < 0} at some step."""
        return self.min_margin < 0.0


@dataclass(frozen=True, slots=True)
class RolloutSimulator:
    """Runs the continuous system under a grid policy and a disturbance law."""

    system: ContinuousSystem
    law: DisturbanceLaw
    horizon: int = 300

    def run(self, policy: GridPolicy, start: FloatArray, seed: int) -> RolloutOutcome:
        rng = np.random.default_rng(seed)
        state: FloatArray = np.asarray(start, dtype=np.float64).copy()
        lowest: float = float(self.system.margin(state))
        for _ in range(self.horizon):
            action: float = policy.action_at(state)
            state = self.system.step(
                state, action, self.law.draw(rng, self.system, state, action)
            )
            lowest = min(lowest, float(self.system.margin(state)))
        return RolloutOutcome(min_margin=lowest, steps=self.horizon)

    def failure_rate(self, policy: GridPolicy, starts: FloatArray) -> float:
        """Share of rollouts from `starts` (shape (n, 2)) that enter {l < 0}."""
        if starts.shape[0] == 0:
            return float("nan")
        fails: int = sum(
            self.run(policy, s, seed).failed for seed, s in enumerate(starts)
        )
        return fails / starts.shape[0]
