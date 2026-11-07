# src/rl/buffers.py

# pyright: reportAny = false
# pyright: reportUnknownMemberType = false

from collections.abc import Iterator
from dataclasses import dataclass
from typing import final

import numpy as np
import torch
from torch import Tensor

from rl.core import Transition


@dataclass(frozen=True)
class Batch:
    obs: Tensor
    actions: Tensor
    rewards: Tensor
    next_obs: Tensor
    terminated: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            obs=self.obs.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            next_obs=self.next_obs.to(device),
            terminated=self.terminated.to(device),
        )


@final
class ReplayBuffer:
    """Fixed-capacity ring buffer for off-policy learners."""

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        rng: np.random.Generator,
    ) -> None:
        self._capacity = capacity
        self._rng = rng
        self._obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self._next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self._actions = np.zeros((capacity, *action_shape), dtype=np.float32)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._terminated = np.zeros(capacity, dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, transition: Transition) -> None:
        i = self._ptr
        self._obs[i] = transition.obs
        self._next_obs[i] = transition.next_obs
        self._actions[i] = transition.action
        self._rewards[i] = transition.reward
        self._terminated[i] = float(transition.terminated)
        self._ptr = (i + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int) -> Batch:
        idx = self._rng.integers(0, self._size, size=batch_size)
        return Batch(
            obs=torch.from_numpy(self._obs[idx]),
            actions=torch.from_numpy(self._actions[idx]),
            rewards=torch.from_numpy(self._rewards[idx]),
            next_obs=torch.from_numpy(self._next_obs[idx]),
            terminated=torch.from_numpy(self._terminated[idx]),
        )


@dataclass(frozen=True)
class RolloutBatch:
    obs: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


class RolloutBuffer:
    """On-policy storage. Filled, finalized (GAE), consumed for several epochs, then cleared."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng: np.random.Generator = rng
        self._obs: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._log_probs: list[float] = []
        self._values: list[float] = []
        self._rewards: list[float] = []
        self._dones: list[bool] = []
        self._full: RolloutBatch | None = None

    def __len__(self) -> int:
        return len(self._rewards)

    def add(
        self,
        *,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        self._obs.append(obs)
        self._actions.append(action)
        self._log_probs.append(log_prob)
        self._values.append(value)
        self._rewards.append(reward)
        self._dones.append(done)

    def finalize(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        """Generalized Advantage Estimation, computed backwards over the rollout."""
        rewards = np.asarray(self._rewards, dtype=np.float32)
        values = np.asarray(self._values, dtype=np.float32)
        dones = np.asarray(self._dones, dtype=np.float32)

        advantages = np.zeros_like(rewards)
        gae = 0.0
        next_value = last_value
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * nonterminal - values[t]
            gae = delta + gamma * gae_lambda * nonterminal * gae
            advantages[t] = gae
            next_value = values[t]

        self._full = RolloutBatch(
            obs=np.asarray(self._obs, dtype=np.float32),
            actions=np.asarray(self._actions),
            old_log_probs=np.asarray(self._log_probs, dtype=np.float32),
            advantages=advantages,
            returns=advantages + values,
        )

    def minibatches(self, size: int) -> Iterator[RolloutBatch]:
        if self._full is None:
            raise RuntimeError("finalize() must be called before minibatches()")
        full = self._full
        order = self._rng.permutation(len(self))
        for start in range(0, len(order), size):
            idx = order[start : start + size]
            yield RolloutBatch(
                obs=full.obs[idx],
                actions=full.actions[idx],
                old_log_probs=full.old_log_probs[idx],
                advantages=full.advantages[idx],
                returns=full.returns[idx],
            )

    def clear(self) -> None:
        self._obs.clear()
        self._actions.clear()
        self._log_probs.clear()
        self._values.clear()
        self._rewards.clear()
        self._dones.clear()
        self._full = None
