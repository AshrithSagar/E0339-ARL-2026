"""The map f of Section 2 and the ladder beta_{k+1} = f^{-1}(beta_k) of Theorem 5A."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np

from viability.core.types import FloatArray


class SoftminSchedule(ABC):
    """f: continuous bijection with f(0) = 0, 0 < f(b)/b < 1 for b != 0, f(b) - b -> 0.

    Subclasses give `forward`; `inverse` is a generic bracketing bisection, valid
    because these conditions make f strictly increasing.
    """

    bisection_steps: int = 200

    @abstractmethod
    def forward(self, beta: float) -> float: ...

    def inverse(self, beta: float) -> float:
        if beta == 0.0:
            return 0.0
        lo, hi = (beta, abs(beta) + 1.0) if beta > 0.0 else (-abs(beta) - 1.0, beta)
        while self.forward(hi) < beta:
            hi = 2.0 * hi
        while self.forward(lo) > beta:
            lo = 2.0 * lo
        for _ in range(self.bisection_steps):
            mid: float = 0.5 * (lo + hi)
            if self.forward(mid) < beta:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15 * max(abs(hi), 1.0):
                break
        return 0.5 * (lo + hi)

    def modulus(self, beta: float) -> float:
        """Lemma 5: T^beta contracts with modulus f(beta) / beta."""
        return self.forward(beta) / beta

    def iterate(self, beta: float, k: int) -> float:
        """f^k(beta)."""
        for _ in range(k):
            beta = self.forward(beta)
        return beta

    def levels(self, beta: float, count: int) -> FloatArray:
        """beta, f(beta), ..., f^{count-1}(beta)."""
        out: FloatArray = np.empty(count)
        for k in range(count):
            out[k] = beta
            beta = self.forward(beta)
        return out


@dataclass(frozen=True, slots=True)
class PowerRationalSchedule(SoftminSchedule):
    """f(b) = b |b|^p / (|b|^p + c^p), with c > 0 and p > 1.

    f(b)/b = |b|^p / (|b|^p + c^p) is in (0, 1), and f(b) - b = -b c^p/(|b|^p + c^p)
    tends to 0 because p > 1. p = 2 is f(b) = b^3 / (b^2 + c^2). Larger c makes
    each step down the ladder bigger; larger p makes f approach the identity faster.
    """

    scale: float = 5.0
    power: float = 2.0

    def __post_init__(self) -> None:
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")
        if self.power <= 1.0:
            raise ValueError("power must exceed 1 so that f(b) - b -> 0")

    @override
    def forward(self, beta: float) -> float:
        a: float = abs(beta) ** self.power
        return beta * a / (a + self.scale**self.power)

    def label(self) -> str:
        return f"c={self.scale:g}, p={self.power:g}"


@dataclass(frozen=True, slots=True)
class BetaLadder:
    """beta_{k+1} = f^{-1}(beta_k) from beta_0 until beta_target (or max_steps)."""

    schedule: SoftminSchedule
    beta0: float = 1.0
    beta_target: float = 200.0
    max_steps: int = 1_000_000

    def __post_init__(self) -> None:
        if self.beta0 <= 0.0 or self.beta_target <= self.beta0:
            raise ValueError("need 0 < beta0 < beta_target")

    def levels(self) -> FloatArray:
        """beta_1, ..., beta_K (beta_0 excluded)."""
        betas: list[float] = []
        beta: float = self.beta0
        while beta < self.beta_target and len(betas) < self.max_steps:
            beta = self.schedule.inverse(beta)
            betas.append(beta)
        return np.asarray(betas, dtype=np.float64)
