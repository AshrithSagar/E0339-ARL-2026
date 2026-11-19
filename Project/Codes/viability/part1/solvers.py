"""Section 1 values: risk neutral Q*_P, robust W = sup ess inf G, entropic Q*_D(lambda)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from viability.core.iteration import FixedPointIteration, SweepRule
from viability.core.mdp import ActionSet, FiniteMDP
from viability.core.types import FloatArray
from viability.part1.model import DiscountedReturnModel


@dataclass(frozen=True, slots=True)
class EntropicReturnOperator:
    """Proposition 5: (T^lam Q)(x,a) = l(x) - (1/lam) ln E[exp(-gamma lam max_b Q(X1,b))].

    A gamma-contraction for every lam > 0, and Q*_D(lam) = T^lam Q*_D(gamma lam).
    """

    model: DiscountedReturnModel

    def apply(
        self, q: FloatArray, lam: float, actions: ActionSet | None = None
    ) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        allowed: ActionSet = actions if actions is not None else ActionSet.every(mdp)
        exponent: FloatArray = -self.model.gamma * lam * allowed.best(q)
        return mdp.margin[np.newaxis] - mdp.log_expectation_exp(exponent) / lam


@dataclass(frozen=True, slots=True)
class RiskNeutralQSolver(SweepRule):
    """Q*_P = sup_pi E[G]: fixed point of Q = l + gamma E[max_b Q(X1, b)]."""

    model: DiscountedReturnModel
    tol: float = 1e-12
    max_iter: int = 1_000_000

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        return mdp.margin[np.newaxis] + self.model.gamma * mdp.expectation(
            table.max(axis=0)
        )

    def solve(self) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        initial: FloatArray = np.tile(mdp.margin, (mdp.n_actions, 1))
        return FixedPointIteration(self.tol, self.max_iter).run(self, initial).table


@dataclass(frozen=True, slots=True)
class RobustReturnSolver(SweepRule):
    """W(x,a) = sup_pi ess inf G_{x,a}: fixed point of W = l + gamma min_supp max_b W.

    This is the limit in Proposition 3, and W < 0 iff (x, a) is non-viable
    (Proposition 4).
    """

    model: DiscountedReturnModel
    tol: float = 1e-12
    max_iter: int = 1_000_000

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        return mdp.margin[np.newaxis] + self.model.gamma * mdp.support_min(
            table.max(axis=0)
        )

    def solve(self) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        initial: FloatArray = np.tile(mdp.margin, (mdp.n_actions, 1))
        return FixedPointIteration(self.tol, self.max_iter).run(self, initial).table


@dataclass(frozen=True, slots=True)
class EntropicReturnValue:
    q: FloatArray  # (A, S): Q*_D(lam) up to error_bound
    error_bound: float  # certified sup-norm error
    depth: int  # number of stacked Bellman steps


@dataclass(frozen=True, slots=True)
class EntropicReturnSolver:
    """Q*_D(lam) with a certified error, using Propositions 5 and 6.

    Q*_D(lam) = T^lam T^{gamma lam} ... T^{gamma^{n-1} lam} Q*_D(gamma^n lam), and
    Prop 6 gives |Q*_D(gamma^n lam) - Q*_P| <= gamma^n lam c_gamma. Replacing the
    innermost value by Q*_P and applying n gamma-contractions leaves an error of at
    most gamma^{2n} lam c_gamma. Depth n is chosen to push that below tol.
    """

    model: DiscountedReturnModel
    tol: float = 1e-9

    def depth_for(self, lam: float) -> int:
        start: float = lam * self.model.c_gamma
        if start <= self.tol:
            return 0
        return int(np.ceil(np.log(self.tol / start) / (2.0 * np.log(self.model.gamma))))

    def solve(
        self, lam: float, risk_neutral: FloatArray | None = None
    ) -> EntropicReturnValue:
        operator = EntropicReturnOperator(self.model)
        q: FloatArray = (
            RiskNeutralQSolver(self.model).solve()
            if risk_neutral is None
            else risk_neutral.copy()
        )
        depth: int = self.depth_for(lam)
        g: float = self.model.gamma
        for j in reversed(range(depth)):
            q = operator.apply(q, g**j * lam)
        bound: float = g ** (2 * depth) * lam * self.model.c_gamma
        return EntropicReturnValue(q=q, error_bound=bound, depth=depth)
