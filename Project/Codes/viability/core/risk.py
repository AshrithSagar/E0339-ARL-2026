"""Risk measures of a discrete random variable (Proposition 1, Lemma 4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np
from scipy.special import logsumexp

from viability.core.types import FloatArray


@dataclass(frozen=True, slots=True)
class DiscreteDistribution:
    """A random variable taking `values` with `probs` (zeros allowed, ignored)."""

    values: FloatArray
    probs: FloatArray

    def __post_init__(self) -> None:
        if self.values.shape != self.probs.shape or self.values.ndim != 1:
            raise ValueError("values and probs must be matching 1-D arrays")
        if np.any(self.probs < 0.0) or not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("probs must be nonnegative and sum to one")

    @property
    def ess_inf(self) -> float:
        """sup{b : P[X < b] = 0} = smallest value with positive probability."""
        return float(self.values[self.probs > 0.0].min())

    @property
    def mass_at_ess_inf(self) -> float:
        """p = P[X = ess inf X]; Lemma 4(ii) gives E_beta in [m, m - ln(p)/beta]."""
        return float(
            self.probs[(self.probs > 0.0) & (self.values == self.ess_inf)].sum()
        )


class RiskMeasure(ABC):
    """Larger is better: maps a random payoff to a number."""

    @abstractmethod
    def of(self, dist: DiscreteDistribution) -> float: ...


@dataclass(frozen=True, slots=True)
class ExpectedValue(RiskMeasure):
    @override
    def of(self, dist: DiscreteDistribution) -> float:
        return float(np.dot(dist.probs, dist.values))


@dataclass(frozen=True, slots=True)
class EssentialInfimum(RiskMeasure):
    @override
    def of(self, dist: DiscreteDistribution) -> float:
        return dist.ess_inf


@dataclass(frozen=True, slots=True)
class EntropicRisk(RiskMeasure):
    """E_beta(X) = -(1/beta) ln E[exp(-beta X)], computed stably."""

    beta: float

    def __post_init__(self) -> None:
        if self.beta <= 0.0:
            raise ValueError("beta must be positive")

    @override
    def of(self, dist: DiscreteDistribution) -> float:
        return float(-logsumexp(-self.beta * dist.values, b=dist.probs) / self.beta)
