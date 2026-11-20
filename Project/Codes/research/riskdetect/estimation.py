"""Models estimated from sampled transitions, and the union bound for finding failures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import FloatArray, IntArray


@dataclass(frozen=True, slots=True)
class TransitionSampler:
    """Draws n successors for every (a, x) and returns the empirical model.

    The empirical support is a subset of the true one, so a pair can only lose
    failure transitions, never gain them.
    """

    n: int
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("need at least one sample per pair")

    def empirical(self, mdp: FiniteMDP) -> FiniteMDP:
        rng = np.random.default_rng(self.seed)
        flat: FloatArray = mdp.probs.reshape(-1, mdp.probs.shape[-1])
        counts: IntArray = np.stack(
            [rng.multinomial(self.n, row / row.sum()) for row in flat]
        )
        probs: FloatArray = (counts / self.n).reshape(mdp.probs.shape)
        return FiniteMDP(margin=mdp.margin, successors=mdp.successors, probs=probs)


@dataclass(frozen=True, slots=True)
class UnionBound:
    """P(every support entry seen in n samples) >= 1 - sum_e (1 - p_e)^n.

    If every entry is seen the empirical support equals the true one, so every
    non-viable pair is found; this lower-bounds that probability. The plan's form
    uses |supp| (1 - p_min)^n, which is weaker.
    """

    entries: FloatArray  # positive transition probabilities, one per support entry

    @classmethod
    def of(cls, mdp: FiniteMDP) -> UnionBound:
        return cls(mdp.probs[mdp.probs > 0.0])

    @property
    def p_min(self) -> float:
        return float(self.entries.min())

    def coarse(self, n: int) -> float:
        """The plan's bound: 1 - |supp| (1 - p_min)^n, clipped at 0."""
        return max(0.0, 1.0 - self.entries.size * (1.0 - self.p_min) ** n)

    def fine(self, n: int) -> float:
        """1 - sum_e (1 - p_e)^n, clipped at 0."""
        return max(0.0, 1.0 - float(np.sum((1.0 - self.entries) ** n)))

    def samples_for(self, eta: float) -> int:
        """Smallest n with coarse(n) >= 1 - eta."""
        return int(np.ceil(np.log(self.entries.size / eta) / -np.log1p(-self.p_min)))
