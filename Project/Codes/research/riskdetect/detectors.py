"""Three ways to decide which state-action pairs are non-viable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import BoolArray, FloatArray
from viability.part1 import (
    DiscountedReturnModel,
    NonViabilityDetector,
    RiskNeutralQSolver,
    RobustReturnSolver,
    SignFlagRule,
)
from viability.part2 import MinMarginValue


class Detector(ABC):
    """Flags (A, S): True where the pair is judged non-viable."""

    @abstractmethod
    def flag(self, mdp: FiniteMDP) -> BoolArray: ...

    @property
    @abstractmethod
    def key(self) -> str: ...


class SupportDetector(Detector):
    """K: the exact support recursion (V*_inf on the model's own support)."""

    @override
    def flag(self, mdp: FiniteMDP) -> BoolArray:
        return ~MinMarginValue(mdp).solve().viable_pairs()

    @property
    @override
    def key(self) -> str:
        return "K"


@dataclass(frozen=True, slots=True)
class RiskNeutralSignDetector(Detector):
    """S: flag when Q*_P < -tau, under the 0/-1 margin."""

    gamma: float = 0.95
    tau: float = 0.0

    def values(self, mdp: FiniteMDP) -> FloatArray:
        return RiskNeutralQSolver(
            DiscountedReturnModel.indicator(mdp, self.gamma)
        ).solve()

    @override
    def flag(self, mdp: FiniteMDP) -> BoolArray:
        model = DiscountedReturnModel.indicator(mdp, self.gamma)
        return NonViabilityDetector(model, 0, SignFlagRule(self.tau)).run().flagged()

    @property
    @override
    def key(self) -> str:
        return "S"


@dataclass(frozen=True, slots=True)
class CertifiedEntropicDetector(Detector):
    """E: Prop 7, run until the smallest |W| on the model can be flagged (+ slack)."""

    gamma: float = 0.95
    slack: int = 50
    cap: int = 3000

    def horizon(self, model: DiscountedReturnModel) -> int:
        robust: FloatArray = RobustReturnSolver(model).solve()
        negative: FloatArray = -robust[robust < 0.0]
        limit: int = min(model.max_lambda_exponent, self.cap)
        if negative.size == 0:
            return min(self.slack, limit)
        needed = int(
            np.ceil(np.log(model.c_gamma / negative.min()) / -np.log(model.gamma))
        )
        return min(max(needed, 0) + self.slack, limit)

    @override
    def flag(self, mdp: FiniteMDP) -> BoolArray:
        model = DiscountedReturnModel.indicator(mdp, self.gamma)
        return NonViabilityDetector(model, self.horizon(model)).run().flagged()

    @property
    @override
    def key(self) -> str:
        return "E"


@dataclass(frozen=True, slots=True)
class DetectorPanel:
    """Runs several detectors on one model and reports whether they agree."""

    detectors: tuple[Detector, ...]

    @classmethod
    def standard(cls, gamma: float = 0.95) -> DetectorPanel:
        return cls(
            (
                SupportDetector(),
                RiskNeutralSignDetector(gamma),
                CertifiedEntropicDetector(gamma),
            )
        )

    def run(self, mdp: FiniteMDP) -> dict[str, BoolArray]:
        return {d.key: d.flag(mdp) for d in self.detectors}

    @staticmethod
    def agree(flags: dict[str, BoolArray]) -> bool:
        first: BoolArray = next(iter(flags.values()))
        return all(np.array_equal(first, f) for f in flags.values())
