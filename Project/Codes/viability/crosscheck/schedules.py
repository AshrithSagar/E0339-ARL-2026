"""The schedule of the reference scripts, defined through g = f^{-1}."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from viability.core.schedules import SoftminSchedule


@dataclass(frozen=True, slots=True)
class InverseRationalSchedule(SoftminSchedule):
    """Defined through g = f^{-1}: g(s) = s + c s / (1 + s^2), with 0 < c < 8.

    g'(s) = 1 + c (1 - s^2)/(1 + s^2)^2 >= 1 - c/8 > 0, so g is an odd increasing
    bijection with g(s) > s for s > 0 and g(s) - s -> 0: f = g^{-1} meets the
    conditions of Section 2. Along the ladder f is never needed in closed form,
    because f(beta_{k+1}) = beta_k. Asymptotically g(s) - s ~ c/s, the same as
    f^{-1} for PowerRationalSchedule(sqrt(c), 2).
    """

    scale: float = 4.0

    def __post_init__(self) -> None:
        if not 0.0 < self.scale < 8.0:
            raise ValueError("need 0 < c < 8 so that g is strictly increasing")

    @override
    def inverse(self, beta: float) -> float:
        return beta + self.scale * beta / (1.0 + beta * beta)

    @override
    def label(self) -> str:
        return f"g(s)=s+{self.scale:g}s/(1+s^2)"
