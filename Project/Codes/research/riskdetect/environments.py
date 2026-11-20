"""Environments for the study: two new ones, and the suite that also holds existing ones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.crosscheck import (
    DoubleIntegratorSystem,
    IntegerIntegratorExample,
    RiverCrossing,
)
from viability.examples import (
    Example,
    ExampleInstance,
    GridLayout,
    RandomMDP,
    SlipperyGridworld,
)


class DistanceMargin:
    """Euclidean distance to the nearest unsafe cell minus 1/2; `unsafe_value` on U."""

    @staticmethod
    def of(
        x: FloatArray, y: FloatArray, unsafe: BoolArray, unsafe_value: float = -1.0
    ) -> FloatArray:
        dx: FloatArray = x[:, np.newaxis] - x[unsafe][np.newaxis]
        dy: FloatArray = y[:, np.newaxis] - y[unsafe][np.newaxis]
        distance: FloatArray = np.sqrt(dx**2 + dy**2).min(axis=1) - 0.5
        return np.where(unsafe, unsafe_value, distance)


@dataclass(frozen=True, slots=True)
class SlipperyCliffWalk(Example):
    """The cliff-walking grid with a gust towards the cliff.

    Rows 0..rows-1 (row rows-1 at the bottom), columns 0..cols-1. The bottom row
    between the first and last column is the cliff: unsafe and absorbing. Actions
    N, E, S, W move one cell (blocked at the walls). After the move, with
    probability `slip` a gust pushes the agent one row down, unless it is already
    on the bottom row. Every non-viable pair fails within one gust.
    """

    MOVES: ClassVar[tuple[tuple[int, int], ...]] = ((-1, 0), (0, 1), (1, 0), (0, -1))

    rows: int = 4
    cols: int = 12
    slip: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 < self.slip < 1.0:
            raise ValueError("slip must lie in (0, 1)")
        if self.rows < 3 or self.cols < 3:
            raise ValueError("need at least a 3x3 grid")

    @property
    @override
    def name(self) -> str:
        return f"cliff walk (slip {self.slip:g})"

    def coordinates(self) -> tuple[IntArray, IntArray]:
        """Column (x) and row (y) of every state, x major (the GridLayout order)."""
        gx, gy = np.meshgrid(np.arange(self.cols), np.arange(self.rows), indexing="ij")
        return gx.ravel().astype(np.intp), gy.ravel().astype(np.intp)

    def index(self, col: IntArray, row: IntArray) -> IntArray:
        return (col * self.rows + row).astype(np.intp)

    def unsafe(self) -> BoolArray:
        col, row = self.coordinates()
        return (row == self.rows - 1) & (col > 0) & (col < self.cols - 1)

    def _kernel(self, move: tuple[int, int]) -> tuple[IntArray, FloatArray]:
        col, row = self.coordinates()
        r1: IntArray = np.clip(row + move[0], 0, self.rows - 1)
        c1: IntArray = np.clip(col + move[1], 0, self.cols - 1)
        r2: IntArray = np.minimum(r1 + 1, self.rows - 1)
        stay: IntArray = np.arange(col.size, dtype=np.intp)
        bad: BoolArray = self.unsafe()
        calm: IntArray = np.where(bad, stay, self.index(c1, r1))
        gust: IntArray = np.where(bad, stay, self.index(c1, r2))
        successors: IntArray = np.stack([calm, gust], axis=-1)
        probs: FloatArray = np.empty(successors.shape)
        probs[..., 0] = 1.0 - self.slip
        probs[..., 1] = self.slip
        return successors, probs

    @override
    def build(self) -> ExampleInstance:
        kernels = [self._kernel(m) for m in self.MOVES]
        col, row = self.coordinates()
        margin: FloatArray = DistanceMargin.of(
            col.astype(np.float64), row.astype(np.float64), self.unsafe()
        )
        return ExampleInstance(
            name=self.name,
            description=(
                f"{self.rows}x{self.cols} cliff walk; a gust pushes one row towards the "
                f"cliff with probability {self.slip:g} after every move."
            ),
            mdp=FiniteMDP(
                margin=margin,
                successors=np.stack([s for s, _ in kernels]),
                probs=np.stack([p for _, p in kernels]),
            ),
            layout=GridLayout(
                np.arange(self.cols, dtype=np.float64),
                np.arange(self.rows, dtype=np.float64),
                "column",
                "row (cliff at the bottom)",
            ),
        )


@dataclass(frozen=True, slots=True)
class DelayedRiskChain(Example):
    """A choice between a safe exit and a corridor that fails late and rarely.

    State 0: action 0 goes to the safe sink, action 1 commits to the corridor.
    Corridor states 1..depth move forward whatever the action. From the last one,
    the next state is the unsafe sink with probability p, else the safe sink.
    Under the 0/-1 margin and discount gamma, the committed pair (0, 1) has
        Q*_P = -p gamma^(depth+1) / (1 - gamma),  W = -gamma^(depth+1) / (1 - gamma).
    """

    depth: int = 10
    p: float = 0.01

    def __post_init__(self) -> None:
        if self.depth < 1 or not 0.0 < self.p < 1.0:
            raise ValueError("need depth >= 1 and 0 < p < 1")

    @property
    @override
    def name(self) -> str:
        return f"delayed-risk chain (depth {self.depth}, p {self.p:g})"

    @property
    def safe_sink(self) -> int:
        return self.depth + 1

    @property
    def unsafe_sink(self) -> int:
        return self.depth + 2

    @override
    def build(self) -> ExampleInstance:
        n: int = self.depth + 3
        kernel: FloatArray = np.zeros((2, n, n))
        kernel[0, 0, self.safe_sink] = 1.0
        kernel[1, 0, 1] = 1.0
        for s in range(1, self.depth):
            kernel[:, s, s + 1] = 1.0
        kernel[:, self.depth, self.unsafe_sink] = self.p
        kernel[:, self.depth, self.safe_sink] = 1.0 - self.p
        kernel[:, self.safe_sink, self.safe_sink] = 1.0
        kernel[:, self.unsafe_sink, self.unsafe_sink] = 1.0
        margin: FloatArray = np.zeros(n)
        margin[self.unsafe_sink] = -1.0
        return ExampleInstance(
            name=self.name,
            description=(
                f"Safe exit or a {self.depth}-step corridor that fails with probability "
                f"{self.p:g} at its end."
            ),
            mdp=FiniteMDP.from_dense(margin, kernel),
        )

    def risk_neutral(self, gamma: float) -> float:
        return -self.p * gamma ** (self.depth + 1) / (1.0 - gamma)

    def robust(self, gamma: float) -> float:
        return -(gamma ** (self.depth + 1)) / (1.0 - gamma)


class EnvironmentSuite:
    """The six environments of the plan, built once each."""

    @staticmethod
    def examples() -> tuple[Example, ...]:
        return (
            SlipperyCliffWalk(slip=0.1),
            DelayedRiskChain(depth=10, p=0.01),
            RiverCrossing(slip=0.2),
            SlipperyGridworld(),
            RandomMDP(seed=1),
            IntegerIntegratorExample(DoubleIntegratorSystem(dt=0.5), slip=0.2),
        )

    @classmethod
    def instances(cls) -> tuple[ExampleInstance, ...]:
        return tuple(e.build() for e in cls.examples())
