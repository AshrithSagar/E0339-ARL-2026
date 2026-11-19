"""Theorems 2A / 2B: the softmin Bellman operators T^beta (on V) and T^beta_Q (on Q)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viability.core.mdp import ActionSet, FiniteMDP
from viability.core.schedules import SoftminSchedule
from viability.core.types import FloatArray, IntArray


@dataclass(frozen=True, slots=True)
class SoftminOperator:
    """(T^beta V)(x) = -(1/beta) ln min_a [ e^{-beta l(x)} + gamma E[e^{-f(beta) V(X1)}] ].

    Monotone, and a contraction of modulus f(beta)/beta (Lemma 5).
    """

    mdp: FiniteMDP
    gamma: float
    schedule: SoftminSchedule

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")

    def log_inner(
        self, next_value: FloatArray, beta: float, rows: IntArray | None = None
    ) -> FloatArray:
        """ln( e^{-beta l(x)} + gamma E[e^{-f(beta) V(X1)} | x, a] ), shape (A, S|rows)."""
        margin: FloatArray = self.mdp.margin if rows is None else self.mdp.margin[rows]
        continuation: FloatArray = np.log(self.gamma) + self.mdp.log_expectation_exp(
            -self.schedule.forward(beta) * next_value, rows
        )
        return np.logaddexp(-beta * margin[np.newaxis], continuation)

    def backup(
        self, next_value: FloatArray, beta: float, rows: IntArray | None = None
    ) -> FloatArray:
        """Q-backup, shape (A, S|rows): -(1/beta) log_inner."""
        return -self.log_inner(next_value, beta, rows) / beta

    def apply_v(self, value: FloatArray, beta: float, actions: ActionSet) -> FloatArray:
        return actions.best(self.backup(value, beta))

    def apply_q(self, q: FloatArray, beta: float, actions: ActionSet) -> FloatArray:
        return self.backup(actions.best(q), beta)
