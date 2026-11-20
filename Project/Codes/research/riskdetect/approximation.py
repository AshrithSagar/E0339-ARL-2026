"""Approximate values: bounded noise, state aggregation, and threshold sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import override

import numpy as np

from viability.core.iteration import FixedPointIteration, SweepRule
from viability.core.mdp import FiniteMDP
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples import GridLayout
from viability.part1 import (
    DiscountedReturnModel,
    EntropicReturnOperator,
    EntropicReturnSolver,
    RiskNeutralQSolver,
)


class NoiseMode(Enum):
    WORST = "worst"  # non-viable values pushed towards 0, viable ones down
    RANDOM = "random"  # uniform on [-eps, eps]


@dataclass(frozen=True, slots=True)
class BoundedNoise:
    """Q~ = Q + e with |e| <= eps; the matching rule flags Q~ < -(eps + rounding).

    `rounding` absorbs floating-point residues (about 1e-16) on viable pairs, whose
    exact value is 0. With worst-case noise a pair is flagged iff Q < -2 eps - rounding.
    """

    eps: float
    mode: NoiseMode = NoiseMode.WORST
    seed: int = 0
    rounding: float = 1e-12

    def __post_init__(self) -> None:
        if self.eps < 0.0:
            raise ValueError("eps must be nonnegative")

    def perturb(self, values: FloatArray, nonviable: BoolArray) -> FloatArray:
        if self.mode is NoiseMode.WORST:
            return values + np.where(nonviable, self.eps, -self.eps)
        rng = np.random.default_rng(self.seed)
        return values + rng.uniform(-self.eps, self.eps, size=values.shape)

    def flag(self, values: FloatArray, nonviable: BoolArray) -> BoolArray:
        return self.perturb(values, nonviable) < -(self.eps + self.rounding)

    def predicted(self, values: FloatArray, nonviable: BoolArray) -> BoolArray:
        """Worst-case prediction: non-viable and below -2 eps - rounding."""
        return nonviable & (values < -2.0 * self.eps - self.rounding)


@dataclass(frozen=True, slots=True)
class ExactValues:
    """The two value tables the detectors threshold, under the 0/-1 margin."""

    risk_neutral: FloatArray  # Q*_P
    entropic: FloatArray  # Q*_D(lam), certified to `tol`
    lam: float

    @classmethod
    def of(
        cls, mdp: FiniteMDP, gamma: float, lam: float, tol: float = 1e-10
    ) -> ExactValues:
        model = DiscountedReturnModel.indicator(mdp, gamma)
        q_p: FloatArray = RiskNeutralQSolver(model).solve()
        q_d: FloatArray = EntropicReturnSolver(model, tol).solve(lam, q_p).q
        return cls(q_p, q_d, lam)


@dataclass(frozen=True, slots=True)
class StateAggregation:
    """Averages Q over blocks of states (per action): a nonexpansive projection."""

    block: IntArray  # (S,): block id of each state
    _sizes: FloatArray

    @classmethod
    def of(cls, block: IntArray) -> StateAggregation:
        return cls(block, np.bincount(block).astype(np.float64))

    @classmethod
    def identity(cls, n_states: int) -> StateAggregation:
        return cls.of(np.arange(n_states, dtype=np.intp))

    @classmethod
    def consecutive(cls, n_states: int, size: int) -> StateAggregation:
        return cls.of((np.arange(n_states) // size).astype(np.intp))

    @classmethod
    def tiles(cls, layout: GridLayout, n_states: int, size: int) -> StateAggregation:
        """size x size tiles of the picture; states beyond it get their own block."""
        nx, ny = layout.shape
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        tiles_y: int = -(-ny // size)
        tile: IntArray = ((i // size) * tiles_y + (j // size)).ravel()
        extra: IntArray = tile.max() + 1 + np.arange(n_states - layout.n_cells)
        return cls.of(np.concatenate([tile, extra]).astype(np.intp))

    @property
    def n_blocks(self) -> int:
        return self._sizes.size

    def project(self, q: FloatArray) -> FloatArray:
        sums: FloatArray = np.stack(
            [np.bincount(self.block, weights=row, minlength=self.n_blocks) for row in q]
        )
        return (sums / self._sizes)[:, self.block]


@dataclass(frozen=True, slots=True)
class AggregatedRiskNeutral(SweepRule):
    """Q = Pi T_P Q: projected value iteration (a gamma-contraction)."""

    model: DiscountedReturnModel
    aggregation: StateAggregation

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        backup: FloatArray = mdp.margin[
            np.newaxis
        ] + self.model.gamma * mdp.expectation(table.max(axis=0))
        return self.aggregation.project(backup)

    def solve(self, tol: float = 1e-12) -> FloatArray:
        start: FloatArray = np.zeros(
            (self.model.mdp.n_actions, self.model.mdp.n_states)
        )
        return FixedPointIteration(tol, 1_000_000).run(self, start).table


@dataclass(frozen=True, slots=True)
class AggregatedLadder:
    """Prop 7's ladder with the projection after every step: Q_k = Pi T^{gamma^-k} Q_{k-1}."""

    model: DiscountedReturnModel
    aggregation: StateAggregation
    steps: int

    def solve(self, start: FloatArray) -> FloatArray:
        operator = EntropicReturnOperator(self.model)
        q: FloatArray = start.copy()
        for k in range(1, self.steps + 1):
            q = self.aggregation.project(operator.apply(q, self.model.gamma ** (-k)))
        return q


@dataclass(frozen=True, slots=True)
class ThresholdSweep:
    """Ranks pairs by a score (lower = more suspicious) against the true labels.

    The area under the detection / false-alarm curve equals the probability that
    a random non-viable pair scores lower than a random viable one (ties count 1/2).
    """

    score: FloatArray
    nonviable: BoolArray

    def area(self) -> float:
        bad: FloatArray = self.score[self.nonviable]
        good: FloatArray = self.score[~self.nonviable]
        if bad.size == 0 or good.size == 0:
            return float("nan")
        ranks: FloatArray = AverageRanks.of(np.concatenate([bad, good]))
        u: float = float(ranks[bad.size :].sum()) - good.size * (good.size + 1) / 2.0
        return u / (bad.size * good.size)

    def curve(self) -> tuple[FloatArray, FloatArray]:
        """(false-alarm rate, detection rate) as the threshold sweeps all scores."""
        cuts: FloatArray = np.unique(self.score)
        cuts = np.concatenate([[cuts[0] - 1.0], cuts])
        bad: FloatArray = self.score[self.nonviable]
        good: FloatArray = self.score[~self.nonviable]
        detect: FloatArray = np.array([np.mean(bad <= c) for c in cuts])
        false: FloatArray = np.array([np.mean(good <= c) for c in cuts])
        return false, detect


class AverageRanks:
    """1-based ranks, ties sharing their average rank."""

    @staticmethod
    def of(values: FloatArray) -> FloatArray:
        order: IntArray = np.argsort(values, kind="mergesort")
        ranks: FloatArray = np.empty(values.size)
        ranks[order] = np.arange(1, values.size + 1, dtype=np.float64)
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        sums: FloatArray = np.bincount(inverse, weights=ranks)
        return (sums / counts)[inverse]
