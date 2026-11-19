"""Theorems 5A / 5B (one sweep per level) and asynchronous variants (open question 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import override

import numpy as np

from viability.core.mdp import ActionSet
from viability.core.schedules import BetaLadder
from viability.core.types import FloatArray, IntArray
from viability.part2.operators import SoftminOperator


class IterationObserver(ABC):
    """Called after every level with the current value table."""

    @abstractmethod
    def on_level(self, step: int, beta: float, value: FloatArray) -> None: ...


class NullObserver(IterationObserver):
    @override
    def on_level(self, step: int, beta: float, value: FloatArray) -> None:
        return None


@dataclass(frozen=True, slots=True)
class SoftminResult:
    value: FloatArray  # (S,): V_K
    q: FloatArray  # (A, S): last Q-backup
    policy: IntArray  # (S,): greedy action of the last backup
    betas: FloatArray  # beta_1, ..., beta_K

    @property
    def iterations(self) -> int:
        return self.betas.size

    @property
    def final_beta(self) -> float:
        return float(self.betas[-1]) if self.betas.size else float("nan")


@dataclass(frozen=True, slots=True)
class SoftminIteration:
    """V_{k+1} = T^{beta_{k+1}} V_k with beta_{k+1} = f^{-1}(beta_k).

    ||V_k - V*(beta_k)|| <= (beta_0 / beta_k) ||V_0 - V*(beta_0)|| (Theorem 5A).
    The Q form (Theorem 5B) is the same loop on Q.
    """

    operator: SoftminOperator
    ladder: BetaLadder
    actions: ActionSet | None = None

    def _actions(self) -> ActionSet:
        return (
            self.actions
            if self.actions is not None
            else ActionSet.every(self.operator.mdp)
        )

    def run_v(
        self,
        value0: FloatArray | None = None,
        observer: IterationObserver | None = None,
    ) -> SoftminResult:
        actions: ActionSet = self._actions()
        watcher: IterationObserver = (
            observer if observer is not None else NullObserver()
        )
        value: FloatArray = (
            self.operator.mdp.margin.copy() if value0 is None else value0.copy()
        )
        q: FloatArray = np.tile(value, (self.operator.mdp.n_actions, 1))
        betas: FloatArray = self.ladder.levels()
        for step, beta in enumerate(betas, start=1):
            q = self.operator.backup(value, float(beta))
            value = actions.best(q)
            watcher.on_level(step, float(beta), value)
        return SoftminResult(value=value, q=q, policy=actions.argbest(q), betas=betas)

    def run_q(
        self,
        q0: FloatArray | None = None,
        observer: IterationObserver | None = None,
    ) -> SoftminResult:
        actions: ActionSet = self._actions()
        watcher: IterationObserver = (
            observer if observer is not None else NullObserver()
        )
        mdp = self.operator.mdp
        q: FloatArray = (
            np.tile(mdp.margin, (mdp.n_actions, 1)) if q0 is None else q0.copy()
        )
        betas: FloatArray = self.ladder.levels()
        for step, beta in enumerate(betas, start=1):
            q = self.operator.apply_q(q, float(beta), actions)
            watcher.on_level(step, float(beta), actions.best(q))
        return SoftminResult(
            value=actions.best(q), q=q, policy=actions.argbest(q), betas=betas
        )


class AsyncScheme(ABC):
    """Which states are updated at a level, and in what order (blocks in sequence)."""

    @abstractmethod
    def blocks(self, n_states: int, rng: np.random.Generator) -> list[IntArray]: ...

    @abstractmethod
    def label(self) -> str: ...


class SynchronousScheme(AsyncScheme):
    """All states at once (identical to SoftminIteration)."""

    @override
    def blocks(self, n_states: int, rng: np.random.Generator) -> list[IntArray]:
        return [np.arange(n_states, dtype=np.intp)]

    @override
    def label(self) -> str:
        return "synchronous"


@dataclass(frozen=True, slots=True)
class GaussSeidelScheme(AsyncScheme):
    """Random partition into blocks; each block sees the blocks updated before it."""

    n_blocks: int = 8

    @override
    def blocks(self, n_states: int, rng: np.random.Generator) -> list[IntArray]:
        order: IntArray = rng.permutation(n_states).astype(np.intp)
        return [np.sort(b) for b in np.array_split(order, self.n_blocks)]

    @override
    def label(self) -> str:
        return f"Gauss-Seidel, {self.n_blocks} blocks"


@dataclass(frozen=True, slots=True)
class RandomSubsetScheme(AsyncScheme):
    """Only a random fraction of states is updated per level; the rest keep stale values."""

    fraction: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError("fraction must lie in (0, 1]")

    @override
    def blocks(self, n_states: int, rng: np.random.Generator) -> list[IntArray]:
        size: int = max(1, round(self.fraction * n_states))
        return [np.sort(rng.choice(n_states, size=size, replace=False)).astype(np.intp)]

    @override
    def label(self) -> str:
        return f"random {self.fraction:.0%} of states per level"


@dataclass(frozen=True, slots=True)
class AsyncSoftminIteration:
    """Open question 2: V-iteration where each level updates blocks of states in place."""

    operator: SoftminOperator
    ladder: BetaLadder
    scheme: AsyncScheme = field(default_factory=SynchronousScheme)
    seed: int = 0
    actions: ActionSet | None = None

    def run(
        self,
        value0: FloatArray | None = None,
        observer: IterationObserver | None = None,
    ) -> SoftminResult:
        mdp = self.operator.mdp
        actions: ActionSet = (
            self.actions if self.actions is not None else ActionSet.every(mdp)
        )
        watcher: IterationObserver = (
            observer if observer is not None else NullObserver()
        )
        rng = np.random.default_rng(self.seed)
        value: FloatArray = mdp.margin.copy() if value0 is None else value0.copy()
        betas: FloatArray = self.ladder.levels()
        for step, beta in enumerate(betas, start=1):
            for block in self.scheme.blocks(mdp.n_states, rng):
                q_block: FloatArray = self.operator.backup(value, float(beta), block)
                value[block] = actions.rows(block).best(q_block)
            watcher.on_level(step, float(beta), value)
        q: FloatArray = self.operator.backup(value, float(betas[-1]))
        return SoftminResult(value=value, q=q, policy=actions.argbest(q), betas=betas)
