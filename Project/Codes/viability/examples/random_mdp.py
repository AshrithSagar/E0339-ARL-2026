"""Random finite MDPs with local structure, for statistics over many instances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import FloatArray, IntArray
from viability.examples.base import Example, ExampleInstance


@dataclass(frozen=True, slots=True)
class RandomMDP(Example):
    """States on a ring with a contiguous block of unsafe states.

    For each (a, x) a random drift in {-2, ..., 2} is drawn, and the successors are
    x + drift + `branching` distinct offsets from {-1, 0, 1}, with Dirichlet(1)
    probabilities. Safe margins grow with ring distance to the unsafe block (plus
    a little noise); unsafe margins lie in [-1, -0.1].

    Fully random successors make the unsafe block reachable from everywhere, so
    almost nothing is viable; local moves keep viability a real question.
    """

    n_states: int = 40
    n_actions: int = 3
    branching: int = 2
    unsafe_block: int = 6
    seed: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.branching <= 3:
            raise ValueError(
                "branching must lie in [1, 3] (offsets come from {-1, 0, 1})"
            )
        if not 0 < self.unsafe_block < self.n_states:
            raise ValueError("unsafe_block must lie in (0, n_states)")

    @property
    @override
    def name(self) -> str:
        return f"random MDP #{self.seed}"

    def _ring_distance_to_block(self, start: int) -> FloatArray:
        states: IntArray = np.arange(self.n_states)
        block: IntArray = (start + np.arange(self.unsafe_block)) % self.n_states
        gap: IntArray = np.abs(states[:, np.newaxis] - block[np.newaxis, :])
        return np.minimum(gap, self.n_states - gap).min(axis=1).astype(np.float64)

    @override
    def build(self) -> ExampleInstance:
        rng = np.random.default_rng(self.seed)
        s, a = self.n_states, self.n_actions
        kernel: FloatArray = np.zeros((a, s, s))
        for act in range(a):
            for x in range(s):
                drift: int = int(rng.integers(-2, 3))
                offsets = rng.choice(
                    np.array([-1, 0, 1]), size=self.branching, replace=False
                )
                targets = (x + drift + offsets) % s
                kernel[act, x, targets] = rng.dirichlet(np.ones(self.branching))
        start: int = s // 2 - self.unsafe_block // 2
        distance: FloatArray = self._ring_distance_to_block(start)
        unsafe = distance == 0.0
        margin: FloatArray = distance / (s / 2) + rng.uniform(0.0, 0.05, size=s)
        margin[unsafe] = rng.uniform(-1.0, -0.1, size=int(unsafe.sum()))
        return ExampleInstance(
            name=self.name,
            description=(
                f"Ring of {s} states with {self.unsafe_block} unsafe, {a} actions, "
                f"{self.branching} successors per pair."
            ),
            mdp=FiniteMDP.from_dense(margin, kernel),
        )
