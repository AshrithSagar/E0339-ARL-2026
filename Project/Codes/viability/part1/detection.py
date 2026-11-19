"""Proposition 7: detecting non-viable pairs, and Approach A (masking while detecting)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np

from viability.core.mdp import ActionSet
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.part1.model import DiscountedReturnModel
from viability.part1.solvers import EntropicReturnOperator, RiskNeutralQSolver


class FlagRule(ABC):
    """Flag (x, a) at step k when Q_k(x, a) < -threshold(k)."""

    @abstractmethod
    def threshold(self, k: int, model: DiscountedReturnModel) -> float: ...

    @abstractmethod
    def label(self) -> str: ...


class CertifiedFlagRule(FlagRule):
    """The PDF's rule: threshold gamma^k c_gamma. Every flag is provably correct."""

    @override
    def threshold(self, k: int, model: DiscountedReturnModel) -> float:
        return model.gamma**k * model.c_gamma

    @override
    def label(self) -> str:
        return "certified (gamma^k c_gamma)"


@dataclass(frozen=True, slots=True)
class SignFlagRule(FlagRule):
    """Flag as soon as Q_k < -tolerance.

    In exact arithmetic Q_k = 0 on viable pairs and Q_k <= Q*_P < 0 on non-viable
    ones (see FINDINGS.md), so tolerance 0 is sound and complete already at k = 0.
    In floating point the log-sum-exp leaves residues of order 1e-16 on viable
    pairs, so tolerance 0 gives spurious flags; a tolerance well above rounding and
    below min |Q*_P| on non-viable pairs does not.
    """

    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if self.tolerance < 0.0:
            raise ValueError("tolerance must be nonnegative")

    @override
    def threshold(self, k: int, model: DiscountedReturnModel) -> float:
        return self.tolerance

    @override
    def label(self) -> str:
        if self.tolerance == 0.0:
            return "sign (Q_k < 0)"
        return f"sign (Q_k < -{self.tolerance:g})"


@dataclass(frozen=True, slots=True)
class DetectionResult:
    q: FloatArray  # (A, S): last iterate
    first_flag: IntArray  # (A, S): first k with a flag, -1 if never
    flag_counts: IntArray  # (K+1,): pairs flagged by step k
    iterations: int

    def flagged(self) -> BoolArray:
        return self.first_flag >= 0

    def action_set(self) -> ActionSet:
        """Unflagged pairs, i.e. F_inf of the PDF (used by Approach B)."""
        return ActionSet(~self.flagged())


@dataclass(frozen=True, slots=True)
class NonViabilityDetector:
    """
    Proposition 7: Q_0 = Q*_P, Q_k = T^{gamma^-k} Q_{k-1}, flag (x, a) when the rule fires.

    mask_flagged=False is the PDF's procedure. mask_flagged=True is Approach A: a
    pair, once flagged, is excluded from max_b in later steps. Prop 7 does not
    cover Approach A.
    """

    model: DiscountedReturnModel
    n_iter: int = 600
    rule: FlagRule = field(default_factory=CertifiedFlagRule)
    mask_flagged: bool = False

    def __post_init__(self) -> None:
        if self.n_iter > self.model.max_lambda_exponent:
            raise ValueError("n_iter too large: gamma^-n_iter would overflow")

    def run(self) -> DetectionResult:
        model: DiscountedReturnModel = self.model
        operator = EntropicReturnOperator(model)
        q: FloatArray = RiskNeutralQSolver(model).solve()
        first_flag: IntArray = np.where(
            q < -self.rule.threshold(0, model), 0, -1
        ).astype(np.intp)
        counts: list[int] = [int((first_flag >= 0).sum())]
        for k in range(1, self.n_iter + 1):
            actions: ActionSet | None = (
                ActionSet(first_flag < 0) if self.mask_flagged else None
            )
            q = operator.apply(q, model.gamma ** (-k), actions)
            newly: BoolArray = (first_flag < 0) & (q < -self.rule.threshold(k, model))
            first_flag[newly] = k
            counts.append(int((first_flag >= 0).sum()))
        return DetectionResult(
            q=q,
            first_flag=first_flag,
            flag_counts=np.asarray(counts, dtype=np.intp),
            iterations=self.n_iter,
        )
