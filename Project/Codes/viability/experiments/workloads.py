"""Standard instances shared by experiments, with smaller sizes in quick mode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.schedules import PowerRationalSchedule
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples import (
    CarWallExample,
    DisturbanceLaw,
    ExampleInstance,
    FiniteDisturbance,
    GreedyAdversary,
    GridExample,
    GridMDPBuilder,
    GridPolicy,
    Lookup,
    NearestLookup,
    PendulumExample,
    RandomMDP,
    RolloutSimulator,
    SlipperyGridworld,
)
from viability.part2.exact import MinMarginResult, MinMarginValue
from viability.part2.iteration import IterationObserver


@dataclass(frozen=True, slots=True)
class Workloads:
    quick: bool = False
    gamma: float = 0.95

    @property
    def schedule(self) -> PowerRationalSchedule:
        return PowerRationalSchedule(scale=5.0, power=2.0)

    @property
    def beta_target(self) -> float:
        return 60.0 if self.quick else 200.0

    def car_wall(
        self, lookup: Lookup | None = None, n: int | None = None
    ) -> CarWallExample:
        size: int = n if n is not None else (41 if self.quick else 121)
        return CarWallExample(
            n_distance=size,
            n_speed=size,
            lookup=lookup if lookup is not None else NearestLookup(),
        )

    def pendulum(
        self, lookup: Lookup | None = None, n: int | None = None
    ) -> PendulumExample:
        size: int = n if n is not None else (41 if self.quick else 101)
        if lookup is None:
            return PendulumExample(n_theta=size, n_omega=size)
        return PendulumExample(n_theta=size, n_omega=size, lookup=lookup)

    def gridworld(self) -> SlipperyGridworld:
        return SlipperyGridworld()

    def random_mdps(self) -> list[RandomMDP]:
        return [RandomMDP(seed=s) for s in range(4 if self.quick else 20)]

    @staticmethod
    def true_law(design: FiniteDisturbance) -> FiniteDisturbance:
        """Same support as the design law, more weight on the extremes."""
        probs: FloatArray = design.probs**0.5
        return FiniteDisturbance(design.values, probs / probs.sum(), name="true law")


@dataclass(frozen=True, slots=True)
class Reference:
    """Exact viability of an instance, computed once."""

    instance: ExampleInstance
    result: MinMarginResult

    @classmethod
    def of(cls, instance: ExampleInstance) -> Reference:
        return cls(instance, MinMarginValue(instance.mdp).solve())

    @property
    def mdp(self) -> FiniteMDP:
        return self.instance.mdp

    @property
    def viable(self) -> BoolArray:
        return self.result.viable_states()


@dataclass(frozen=True, slots=True)
class ContinuousCase:
    """A grid example plus what rollouts need: the grid, the system and the laws of w."""

    example: GridExample
    builder: GridMDPBuilder
    reference: Reference

    @classmethod
    def of(cls, example: GridExample) -> ContinuousCase:
        return cls(example, example.builder(), Reference.of(example.build()))

    @property
    def name(self) -> str:
        return self.reference.instance.name

    def starts(
        self, mask: BoolArray, count: int, seed: int, min_speed: float = 0.0
    ) -> FloatArray:
        """Up to `count` grid nodes with mask True (and |y| >= min_speed), as (n, 2) states."""
        points: FloatArray = self.builder.grid.points()
        nodes: IntArray = np.flatnonzero(
            mask[: self.builder.grid.n_nodes] & (np.abs(points[:, 1]) >= min_speed)
        ).astype(np.intp)
        rng = np.random.default_rng(seed)
        chosen = (
            rng.choice(nodes, size=min(count, nodes.size), replace=False)
            if nodes.size
            else nodes
        )
        return points[np.sort(chosen)]

    def policy(self, table: IntArray) -> GridPolicy:
        return GridPolicy(self.builder.grid, self.builder.actions, table)

    def laws(self) -> dict[str, DisturbanceLaw]:
        design: FiniteDisturbance = self.example.design_law
        return {
            "true law": Workloads.true_law(design),
            "greedy adversary": GreedyAdversary(design.values),
        }

    def simulator(self, law: DisturbanceLaw, horizon: int = 300) -> RolloutSimulator:
        return RolloutSimulator(self.builder.system, law, horizon)


class SignTracker(IterationObserver):
    """Records, per level, sign disagreement with V*_inf and the error where V*_inf < 0."""

    def __init__(self, reference: Reference, every: int = 1) -> None:
        self.reference: Reference = reference
        self.every: int = every
        self.steps: list[int] = []
        self.betas: list[float] = []
        self.false_viable: list[int] = []
        self.missed_viable: list[int] = []
        self.unsafe_error: list[float] = []

    def on_level(self, step: int, beta: float, value: FloatArray) -> None:
        if step % self.every:
            return
        viable: BoolArray = self.reference.viable
        predicted: BoolArray = value >= 0.0
        negative: BoolArray = self.reference.result.value < 0.0
        self.steps.append(step)
        self.betas.append(beta)
        self.false_viable.append(int(np.sum(predicted & ~viable)))
        self.missed_viable.append(int(np.sum(~predicted & viable)))
        self.unsafe_error.append(
            float(np.max(np.abs(value - self.reference.result.value)[negative]))
            if negative.any()
            else 0.0
        )

    @property
    def disagreements(self) -> list[int]:
        return [
            a + b for a, b in zip(self.false_viable, self.missed_viable, strict=True)
        ]
