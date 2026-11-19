"""Tiny MDPs with closed-form answers, used to check numbers exactly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from scipy.special import logsumexp

from viability.core.mdp import FiniteMDP
from viability.core.schedules import SoftminSchedule
from viability.core.types import FloatArray
from viability.examples.base import Example, ExampleInstance


@dataclass(frozen=True, slots=True)
class AbsorbingToy(Example):
    """One absorbing state with margin L.

    V*(beta) = -(1/beta) ln sum_k gamma^k exp(-f^k(beta) L) and V*_inf = L.
    """

    level: float = 2.0

    @property
    @override
    def name(self) -> str:
        return f"absorbing state (l = {self.level:g})"

    @override
    def build(self) -> ExampleInstance:
        return ExampleInstance(
            name=self.name,
            description="A single absorbing state; every value has a closed form.",
            mdp=FiniteMDP.from_dense(np.array([self.level]), np.ones((1, 1, 1))),
        )

    def softmin_value(
        self, beta: float, gamma: float, schedule: SoftminSchedule
    ) -> float:
        """The series for V*(beta), summed until its terms are below e^-60 of the total."""
        count: int = int((beta * abs(self.level) + 60.0) / -np.log(gamma)) + 10
        levels: FloatArray = schedule.levels(beta, count)
        k: FloatArray = np.arange(count, dtype=np.float64)
        return float(-logsumexp(k * np.log(gamma) - levels * self.level) / beta)


@dataclass(frozen=True, slots=True)
class RiskyShortcutToy(Example):
    """State 0 (safe, l = 0) with two actions; state 1 unsafe and absorbing (l = -1).

    Action 0 stays at 0. Action 1 stays with probability 1 - q and falls into 1 with
    probability q. Under Assumption 1 and gamma, for the pair (0, 1):
        G = 0 with prob. 1 - q (then stay safe), G = -gamma/(1-gamma) with prob. q,
        Q*_P = -q gamma / (1 - gamma),
        Q*_D(lam) = -(1/lam) ln(1 - q + q exp(lam gamma / (1 - gamma))),
        lim Q*_D(lam) = ess inf G = -gamma / (1 - gamma).
    """

    q: float = 0.1

    @property
    @override
    def name(self) -> str:
        return f"risky shortcut (q = {self.q:g})"

    @override
    def build(self) -> ExampleInstance:
        kernel: FloatArray = np.zeros((2, 2, 2))
        kernel[0, 0, 0] = 1.0
        kernel[1, 0, 0] = 1.0 - self.q
        kernel[1, 0, 1] = self.q
        kernel[:, 1, 1] = 1.0
        return ExampleInstance(
            name=self.name,
            description="A safe state with a safe action and a risky one; closed forms.",
            mdp=FiniteMDP.from_dense(np.array([0.0, -1.0]), kernel),
        )

    def risk_neutral(self, gamma: float) -> float:
        return -self.q * gamma / (1.0 - gamma)

    def entropic(self, lam: float, gamma: float) -> float:
        drop: float = gamma / (1.0 - gamma)
        return float(
            -np.logaddexp(np.log1p(-self.q), np.log(self.q) + lam * drop) / lam
        )

    def ess_inf(self, gamma: float) -> float:
        return -gamma / (1.0 - gamma)
