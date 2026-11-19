"""Finite MDPs with a safety margin, and sets of allowed actions."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import logsumexp

from viability.core.types import BoolArray, FloatArray, IntArray


@dataclass(frozen=True, slots=True)
class FiniteMDP:
    """Finite MDP with a margin l(x); unsafe states are {l < 0}.

    Transitions are stored sparsely: for each (a, x), `successors[a, x, :]` lists
    M candidate next states and `probs[a, x, :]` their probabilities. Each row of
    `probs` is nonnegative and sums to one; zero-probability entries are padding
    and every operation ignores them.
    """

    margin: FloatArray  # (S,)
    successors: IntArray  # (A, S, M)
    probs: FloatArray  # (A, S, M)
    _support: BoolArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.margin.ndim != 1:
            raise ValueError("margin must be 1-D")
        if self.successors.shape != self.probs.shape or self.probs.ndim != 3:
            raise ValueError("successors and probs must share shape (A, S, M)")
        if self.probs.shape[1] != self.margin.size:
            raise ValueError("axis 1 of probs must match the number of states")
        if np.any(self.probs < 0.0) or not np.allclose(self.probs.sum(axis=-1), 1.0):
            raise ValueError("each transition row must be nonnegative and sum to one")
        if self.successors.min() < 0 or self.successors.max() >= self.margin.size:
            raise ValueError("successor index out of range")
        object.__setattr__(self, "_support", self.probs > 0.0)

    @classmethod
    def from_dense(cls, margin: FloatArray, transitions: FloatArray) -> FiniteMDP:
        """Build from a dense kernel P[a, x, x'] of shape (A, S, S)."""
        if transitions.ndim != 3 or transitions.shape[1:] != (margin.size, margin.size):
            raise ValueError("transitions must have shape (A, S, S)")
        width: int = max(int((transitions > 0.0).sum(axis=-1).max()), 1)
        order: IntArray = np.argsort(~(transitions > 0.0), axis=-1, kind="stable")
        successors: IntArray = order[..., :width].astype(np.intp)
        probs: FloatArray = np.take_along_axis(transitions, successors, axis=-1)
        return cls(margin=margin.astype(np.float64), successors=successors, probs=probs)

    @property
    def n_states(self) -> int:
        return self.margin.size

    @property
    def n_actions(self) -> int:
        return self.probs.shape[0]

    @property
    def n_successors(self) -> int:
        return self.probs.shape[2]

    @property
    def margin_bound(self) -> float:
        """max_x |l(x)|, written l_max in Sections 5-8."""
        return float(np.max(np.abs(self.margin)))

    def with_margin(self, margin: FloatArray) -> FiniteMDP:
        return replace(self, margin=margin)

    def under_policy(self, policy: IntArray) -> FiniteMDP:
        """The Markov chain of a stationary deterministic policy, as a 1-action MDP."""
        states: IntArray = np.arange(self.n_states)
        return FiniteMDP(
            margin=self.margin,
            successors=self.successors[policy, states][np.newaxis],
            probs=self.probs[policy, states][np.newaxis],
        )

    def dense(self) -> FloatArray:
        """Dense kernel P[a, x, x'], shape (A, S, S). For small MDPs only."""
        out: FloatArray = np.zeros((self.n_actions, self.n_states, self.n_states))
        a_idx, x_idx, _ = np.indices(self.successors.shape)
        np.add.at(out, (a_idx, x_idx, self.successors), self.probs)
        return out

    def gather(self, table: FloatArray) -> FloatArray:
        """Shape (A, S, M): table at every successor."""
        return table[self.successors]

    def expectation(self, table: FloatArray) -> FloatArray:
        """Shape (A, S): E[table(X1) | x, a]."""
        return np.sum(self.probs * self.gather(table), axis=-1)

    def support_min(self, table: FloatArray) -> FloatArray:
        """Shape (A, S): min of table over successors with positive probability."""
        return np.where(self._support, self.gather(table), np.inf).min(axis=-1)

    def log_expectation_exp(
        self, exponent: FloatArray, rows: IntArray | None = None
    ) -> FloatArray:
        """ln E[exp(exponent(X1)) | x, a], shape (A, S), or (A, len(rows)) for a subset."""
        successors: IntArray = (
            self.successors if rows is None else self.successors[:, rows]
        )
        probs: FloatArray = self.probs if rows is None else self.probs[:, rows]
        return np.asarray(
            logsumexp(exponent[successors], b=probs, axis=-1), dtype=np.float64
        )


@dataclass(frozen=True, slots=True)
class ActionSet:
    """Allowed (action, state) pairs. A state with no allowed action may use any."""

    allowed: BoolArray  # (A, S)

    @classmethod
    def every(cls, mdp: FiniteMDP) -> ActionSet:
        return cls(np.ones((mdp.n_actions, mdp.n_states), dtype=np.bool_))

    def effective(self) -> BoolArray:
        return self.allowed | ~self.allowed.any(axis=0)[np.newaxis]

    def best(self, q: FloatArray) -> FloatArray:
        """Shape (S,): max of q over allowed actions."""
        return np.where(self.effective(), q, -np.inf).max(axis=0)

    def argbest(self, q: FloatArray) -> IntArray:
        """Shape (S,): index of the best allowed action."""
        return np.where(self.effective(), q, -np.inf).argmax(axis=0).astype(np.intp)

    def rows(self, states: IntArray) -> ActionSet:
        """The same restriction for a subset of states."""
        return ActionSet(self.allowed[:, states])
