"""Section 1 setting: Assumption 1 (l = 0 on the safe set) and the discount gamma."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viability.core.mdp import FiniteMDP


@dataclass(frozen=True, slots=True)
class DiscountedReturnModel:
    """G = sum_t gamma^t l(X_t) with l <= 0, so G < 0 iff the trajectory enters U."""

    mdp: FiniteMDP  # margin already satisfies Assumption 1
    gamma: float

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if np.any(self.mdp.margin > 0.0):
            raise ValueError("Assumption 1: the margin must be <= 0 everywhere")

    @classmethod
    def from_safety_margin(cls, mdp: FiniteMDP, gamma: float) -> DiscountedReturnModel:
        """Clip a general margin to Assumption 1: l_I = min(l, 0). U is unchanged."""
        return cls(mdp.with_margin(np.minimum(mdp.margin, 0.0)), gamma)

    @classmethod
    def indicator(
        cls, mdp: FiniteMDP, gamma: float, penalty: float = 1.0
    ) -> DiscountedReturnModel:
        """l_I = -penalty on U and 0 on the safe set: only the sign of l is kept.

        Scaling l by s gives Q*_D(lam; s l) = s Q*_D(s lam; l), so `penalty` acts as
        the starting risk level of Prop 7's ladder.
        """
        if penalty <= 0.0:
            raise ValueError("penalty must be positive")
        return cls(mdp.with_margin(np.where(mdp.margin < 0.0, -penalty, 0.0)), gamma)

    @property
    def span(self) -> float:
        """Delta_l = l_max - l_min."""
        return float(self.mdp.margin.max() - self.mdp.margin.min())

    @property
    def c_gamma(self) -> float:
        """Proposition 6: c_gamma = gamma^2 Delta_l^2 / (8 (1 - gamma)^2)."""
        return self.gamma**2 * self.span**2 / (8.0 * (1.0 - self.gamma) ** 2)

    @property
    def max_lambda_exponent(self) -> int:
        """Largest k with gamma^{-k} * gamma * |Q| still finite in float64."""
        return int(575.0 / -np.log(self.gamma))
