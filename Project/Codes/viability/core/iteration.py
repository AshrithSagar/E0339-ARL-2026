"""A shared fixed-point loop: a rule supplies one sweep, the loop handles stopping."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from viability.core.types import FloatArray


class SweepRule(ABC):
    """One sweep of a fixed-point iteration, possibly depending on the sweep index."""

    @abstractmethod
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        """Table after sweep k (k starts at 1)."""

    def may_stop(self, k: int) -> bool:
        """Whether convergence after sweep k may end the iteration."""
        return True


@dataclass(frozen=True, slots=True)
class IterationTrace:
    table: FloatArray
    iterations: int
    residual: float
    converged: bool


@dataclass(frozen=True, slots=True)
class FixedPointIteration:
    """Sweeps until the sup-norm change is <= tol. tol = 0 means exact equality."""

    tol: float
    max_iter: int

    def run(self, rule: SweepRule, initial: FloatArray) -> IterationTrace:
        table: FloatArray = initial
        residual: float = float("inf")
        may_stop: bool = True
        k: int = 0
        for k in range(1, self.max_iter + 1):
            new_table: FloatArray = rule.sweep(table, k)
            residual = float(np.max(np.abs(new_table - table)))
            table = new_table
            may_stop = rule.may_stop(k)
            if may_stop and residual <= self.tol:
                break
        return IterationTrace(
            table=table,
            iterations=k,
            residual=residual,
            converged=may_stop and residual <= self.tol,
        )
