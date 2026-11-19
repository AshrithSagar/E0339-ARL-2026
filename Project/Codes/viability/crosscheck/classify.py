"""Reading a value table as safe / gray / unsafe, and scoring that against the truth."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from viability.core.types import BoolArray, FloatArray, IntArray


class Verdict(IntEnum):
    UNSAFE = -1
    GRAY = 0
    SAFE = 1


@dataclass(frozen=True, slots=True)
class ThreeWayClassifier:
    """V > tol: SAFE; V < -eps: UNSAFE; otherwise GRAY (the rule in reference/softmin.py).

    A heuristic: no theorem ties a finite-beta value to a verdict. tol must stay
    below the ceiling of V*(beta) (see E08), or nothing is ever called SAFE.
    """

    tol: float = 0.25
    eps: float = 0.25

    def __post_init__(self) -> None:
        if self.tol < 0.0 or self.eps < 0.0:
            raise ValueError("tol and eps must be nonnegative")

    def labels(self, value: FloatArray) -> IntArray:
        out: IntArray = np.full(value.shape, int(Verdict.GRAY), dtype=np.intp)
        out[value > self.tol] = int(Verdict.SAFE)
        out[value < -self.eps] = int(Verdict.UNSAFE)
        return out

    def score(self, value: FloatArray, viable: BoolArray) -> ClassificationScore:
        lab: IntArray = self.labels(value)
        return ClassificationScore(
            safe=int(np.sum(lab == Verdict.SAFE)),
            gray=int(np.sum(lab == Verdict.GRAY)),
            unsafe=int(np.sum(lab == Verdict.UNSAFE)),
            safe_but_not_viable=int(np.sum((lab == Verdict.SAFE) & ~viable)),
            unsafe_but_viable=int(np.sum((lab == Verdict.UNSAFE) & viable)),
            gray_viable=int(np.sum((lab == Verdict.GRAY) & viable)),
        )

    def label(self) -> str:
        return f"tol {self.tol:g}, eps {self.eps:g}"


@dataclass(frozen=True, slots=True)
class ClassificationScore:
    safe: int
    gray: int
    unsafe: int
    safe_but_not_viable: int  # the dangerous error
    unsafe_but_viable: int  # the conservative error
    gray_viable: int

    @property
    def gray_not_viable(self) -> int:
        return self.gray - self.gray_viable

    @property
    def errors(self) -> int:
        return self.safe_but_not_viable + self.unsafe_but_viable
