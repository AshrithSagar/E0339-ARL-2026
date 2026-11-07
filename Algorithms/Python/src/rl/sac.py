# src/rl/sac.py

# pyright: standard

import math
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal

from rl.buffers import ReplayBuffer
from rl.core import TorchAgent, Transition
from rl.networks import MLP, TargetNetwork


@dataclass(frozen=True)
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 1_000_000
    learning_starts: int = 5_000
    init_alpha: float = 1.0
    hidden: tuple[int, ...] = (256, 256)
    seed: int = 0


class SquashedGaussianActor(nn.Module):
    """Gaussian policy squashed by tanh and rescaled to the action bounds."""

    LOG_STD_MIN: float = -20.0
    LOG_STD_MAX: float = 2.0

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: tuple[int, ...],
        low: np.ndarray,
        high: np.ndarray,
    ) -> None:
        super().__init__()
        self.body = MLP(obs_dim, 2 * act_dim, hidden)
        self.register_buffer("scale", torch.as_tensor((high - low) / 2.0))
        self.register_buffer("bias", torch.as_tensor((high + low) / 2.0))

    def _dist(self, obs: Tensor) -> Normal:
        mean, log_std = self.body(obs).chunk(2, dim=-1)
        return Normal(mean, log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX).exp())

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        dist = self._dist(obs)
        u = dist.rsample()  # reparameterized, so gradients flow through the sample
        squashed = torch.tanh(u)
        # Change-of-variables correction for the tanh squash.
        log_prob = dist.log_prob(u).sum(-1) - torch.log(
            1.0 - squashed.pow(2) + 1e-6
        ).sum(-1)
        return squashed * self.scale + self.bias, log_prob

    def mean_action(self, obs: Tensor) -> Tensor:
        mean, _ = self.body(obs).chunk(2, dim=-1)
        return torch.tanh(mean) * self.scale + self.bias


class TwinCritic(nn.Module):
    """Two independent Q(s, a) networks. The minimum of the two curbs overestimation."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.q1 = MLP(obs_dim + act_dim, 1, hidden)
        self.q2 = MLP(obs_dim + act_dim, 1, hidden)

    def forward(self, obs: Tensor, act: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class SACAgent(TorchAgent):
    def __init__(
        self,
        *,
        actor: SquashedGaussianActor,
        critic: TwinCritic,
        buffer: ReplayBuffer,
        low: np.ndarray,
        high: np.ndarray,
        target_entropy: float,
        config: SACConfig,
        device: torch.device,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(device)
        self._actor = actor.to(device)
        self._critic = critic.to(device)
        self._target = TargetNetwork(self._critic)
        self._log_alpha = torch.tensor(
            math.log(config.init_alpha), device=device, requires_grad=True
        )
        self._target_entropy = target_entropy
        self._actor_opt = torch.optim.Adam(self._actor.parameters(), lr=config.lr)
        self._critic_opt = torch.optim.Adam(self._critic.parameters(), lr=config.lr)
        self._alpha_opt = torch.optim.Adam([self._log_alpha], lr=config.lr)
        self._buffer = buffer
        self._low = low
        self._high = high
        self._config = config
        self._rng = rng
        self._env_steps = 0

    @classmethod
    def from_env(
        cls, env: gym.Env, config: SACConfig, device: torch.device
    ) -> SACAgent:
        space = env.action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("SAC requires a continuous Box action space")
        obs_dim = int(np.prod(env.observation_space.shape))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
        act_dim = int(np.prod(space.shape))
        low = space.low.astype(np.float32)
        high = space.high.astype(np.float32)
        rng = np.random.default_rng(config.seed)
        return cls(
            actor=SquashedGaussianActor(obs_dim, act_dim, config.hidden, low, high),
            critic=TwinCritic(obs_dim, act_dim, config.hidden),
            buffer=ReplayBuffer(config.buffer_size, (obs_dim,), (act_dim,), rng),
            low=low,
            high=high,
            target_entropy=-float(act_dim),
            config=config,
            device=device,
            rng=rng,
        )

    @property
    def _alpha(self) -> Tensor:
        return self._log_alpha.exp()

    def act(self, obs: np.ndarray, *, training: bool) -> np.ndarray:
        if training and self._env_steps < self._config.learning_starts:
            # Uniform random warm-up to fill the buffer with diverse data.
            return self._rng.uniform(self._low, self._high).astype(np.float32)
        with torch.no_grad():
            obs_t = self._tensor(obs).unsqueeze(0)
            if training:
                action, _ = self._actor.sample(obs_t)
            else:
                action = self._actor.mean_action(obs_t)
        return action.squeeze(0).cpu().numpy()

    def observe(self, transition: Transition) -> None:
        self._buffer.add(transition)
        self._env_steps += 1

    def update(self) -> Mapping[str, float] | None:
        cfg = self._config
        if len(self._buffer) < cfg.learning_starts:
            return None

        batch = self._buffer.sample(cfg.batch_size).to(self._device)
        alpha = self._alpha.detach()

        # 1) Critic: soft Bellman backup with entropy bonus.
        with torch.no_grad():
            next_a, next_logp = self._actor.sample(batch.next_obs)
            tq1, tq2 = self._target.module(batch.next_obs, next_a)
            soft_value = torch.min(tq1, tq2) - alpha * next_logp
            y = batch.rewards + cfg.gamma * (1.0 - batch.terminated) * soft_value

        q1, q2 = self._critic(batch.obs, batch.actions)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self._critic_opt.zero_grad()
        critic_loss.backward()
        self._critic_opt.step()

        # 2) Actor: maximize soft Q minus alpha-weighted entropy cost.
        new_a, logp = self._actor.sample(batch.obs)
        q1_pi, q2_pi = self._critic(batch.obs, new_a)
        actor_loss = (alpha * logp - torch.min(q1_pi, q2_pi)).mean()
        self._actor_opt.zero_grad()
        actor_loss.backward()
        self._actor_opt.step()

        # 3) Temperature: drive policy entropy toward the target.
        alpha_loss = -(self._log_alpha * (logp.detach() + self._target_entropy)).mean()
        self._alpha_opt.zero_grad()
        alpha_loss.backward()
        self._alpha_opt.step()

        self._target.soft_sync(cfg.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self._alpha.item()),
            "entropy": float(-logp.mean().item()),
        }
