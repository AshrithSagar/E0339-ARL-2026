# src/rl/dqn.py

# pyright: standard

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import final, override

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rl.buffers import ReplayBuffer
from rl.core import LinearSchedule, TorchAgent, Transition
from rl.networks import MLP, TargetNetwork


@dataclass(frozen=True)
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    target_sync_every: int = 500
    max_grad_norm: float = 10.0
    epsilon: LinearSchedule = field(
        default_factory=lambda: LinearSchedule(1.0, 0.05, 10_000)
    )
    hidden: tuple[int, ...] = (128, 128)
    seed: int = 0


@final
class DQNAgent(TorchAgent):
    """Double DQN with Huber loss, replay, and a periodically synced target network."""

    def __init__(
        self,
        *,
        q_network: nn.Module,
        n_actions: int,
        buffer: ReplayBuffer,
        config: DQNConfig,
        device: torch.device,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(device)
        self._q = q_network.to(device)
        self._target = TargetNetwork(self._q)
        self._optimizer = torch.optim.Adam(self._q.parameters(), lr=config.lr)
        self._buffer = buffer
        self._config = config
        self._n_actions = n_actions
        self._rng = rng
        self._env_steps = 0
        self._updates = 0

    @classmethod
    def from_env(
        cls, env: gym.Env, config: DQNConfig, device: torch.device
    ) -> DQNAgent:
        space = env.action_space
        if not isinstance(space, gym.spaces.Discrete):
            raise TypeError("DQN requires a Discrete action space")
        obs_dim = int(np.prod(env.observation_space.shape))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
        rng = np.random.default_rng(config.seed)
        return cls(
            q_network=MLP(obs_dim, int(space.n), config.hidden),
            n_actions=int(space.n),
            buffer=ReplayBuffer(config.buffer_size, (obs_dim,), (), rng),
            config=config,
            device=device,
            rng=rng,
        )

    @override
    def act(self, obs: np.ndarray, *, training: bool) -> np.ndarray:
        epsilon = self._config.epsilon.value(self._env_steps) if training else 0.0
        if self._rng.random() < epsilon:
            action = int(self._rng.integers(self._n_actions))
        else:
            with torch.no_grad():
                q_values = self._q(self._tensor(obs).unsqueeze(0))
            action = int(q_values.argmax(dim=1).item())
        return np.asarray(action)

    @override
    def observe(self, transition: Transition) -> None:
        self._buffer.add(transition)
        self._env_steps += 1

    @override
    def update(self) -> Mapping[str, float] | None:
        cfg = self._config
        if len(self._buffer) < cfg.learning_starts:
            return None

        batch = self._buffer.sample(cfg.batch_size).to(self._device)
        q_taken = (
            self._q(batch.obs).gather(1, batch.actions.long().unsqueeze(1)).squeeze(1)
        )

        with torch.no_grad():
            # Double DQN: the online net selects, the target net evaluates.
            best_next = self._q(batch.next_obs).argmax(dim=1, keepdim=True)
            next_q = self._target.module(batch.next_obs).gather(1, best_next).squeeze(1)
            target = batch.rewards + cfg.gamma * (1.0 - batch.terminated) * next_q

        loss = F.smooth_l1_loss(q_taken, target)
        self._optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self._q.parameters(), cfg.max_grad_norm)
        self._optimizer.step()

        self._updates += 1
        if self._updates % cfg.target_sync_every == 0:
            self._target.hard_sync()

        return {
            "loss": float(loss.item()),
            "q_mean": float(q_taken.mean().item()),
            "epsilon": cfg.epsilon.value(self._env_steps),
        }
