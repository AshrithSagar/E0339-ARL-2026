# src/rl/core.py

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Transition:
    obs: np.ndarray
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool


class Agent(ABC):
    """The only interface the Trainer depends on."""

    @abstractmethod
    def act(self, obs: np.ndarray, *, training: bool) -> np.ndarray: ...

    @abstractmethod
    def observe(self, transition: Transition) -> None: ...

    @abstractmethod
    def update(self) -> Mapping[str, float] | None:
        """Learn if a step is due. Return metrics, or None if nothing was learned."""


class TorchAgent(Agent, ABC):
    """Shared device handling for all PyTorch-backed agents."""

    def __init__(self, device: torch.device) -> None:
        self._device: torch.device = device

    def _tensor(
        self, x: np.ndarray, dtype: torch.dtype | None = torch.float32
    ) -> Tensor:
        return torch.as_tensor(x, dtype=dtype, device=self._device)


class Logger(Protocol):
    def log(self, step: int, metrics: Mapping[str, float]) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class LinearSchedule:
    start: float
    end: float
    duration: int

    def value(self, step: int) -> float:
        frac = min(step / self.duration, 1.0)
        return self.start + frac * (self.end - self.start)
