"""What an example provides: a finite MDP, a description, and optional plotting/simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from viability.core.mdp import FiniteMDP
from viability.core.types import FloatArray


@dataclass(frozen=True, slots=True)
class GridLayout:
    """How the first n_x * n_y states map onto a 2-D picture (extra states, e.g. a sink, follow)."""

    x_values: FloatArray
    y_values: FloatArray
    x_label: str
    y_label: str

    @property
    def shape(self) -> tuple[int, int]:
        return (self.x_values.size, self.y_values.size)

    @property
    def n_cells(self) -> int:
        return self.x_values.size * self.y_values.size

    def image[T: np.generic](self, flat: NDArray[T]) -> NDArray[T]:
        """(S,) -> (n_y, n_x) for imshow with origin='lower'."""
        return flat[: self.n_cells].reshape(self.shape).T


@dataclass(frozen=True, slots=True)
class ExampleInstance:
    name: str
    description: str
    mdp: FiniteMDP
    layout: GridLayout | None = None


class Example(ABC):
    """A named source of finite MDPs."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def build(self) -> ExampleInstance: ...
