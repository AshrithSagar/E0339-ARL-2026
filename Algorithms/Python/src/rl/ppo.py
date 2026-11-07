# src/rl/ppo.py

# pyright: standard

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rl.buffers import RolloutBuffer
from rl.core import TorchAgent, Transition
from rl.networks import MLP, CategoricalPolicy, GaussianPolicy, Policy


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    rollout_steps: int = 2048
    minibatch_size: int = 64
    epochs: int = 10
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (64, 64)
    seed: int = 0


@dataclass(frozen=True)
class _Pending:
    """What act() produced, kept until observe() closes the step."""

    obs: np.ndarray
    action: np.ndarray  # raw sample, before env-side clipping
    log_prob: float
    value: float


class PPOAgent(TorchAgent):
    def __init__(
        self,
        *,
        actor: Policy,
        critic: nn.Module,
        action_space: gym.Space,
        config: PPOConfig,
        device: torch.device,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(device)
        self._actor = actor.to(device)
        self._critic = critic.to(device)
        self._params = [*self._actor.parameters(), *self._critic.parameters()]
        self._optimizer = torch.optim.Adam(self._params, lr=config.lr)
        self._action_space = action_space
        self._config = config
        self._buffer = RolloutBuffer(rng)
        self._pending: _Pending | None = None
        self._last_next_obs: np.ndarray | None = None

    @classmethod
    def from_env(
        cls, env: gym.Env, config: PPOConfig, device: torch.device
    ) -> PPOAgent:
        space = env.action_space
        obs_dim = int(np.prod(env.observation_space.shape))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
        actor: Policy
        if isinstance(space, gym.spaces.Discrete):
            actor = CategoricalPolicy(obs_dim, int(space.n), config.hidden)
        elif isinstance(space, gym.spaces.Box):
            actor = GaussianPolicy(obs_dim, int(np.prod(space.shape)), config.hidden)
        else:
            raise TypeError(f"Unsupported action space: {type(space).__name__}")
        return cls(
            actor=actor,
            critic=MLP(obs_dim, 1, config.hidden),
            action_space=space,
            config=config,
            device=device,
            rng=np.random.default_rng(config.seed),
        )

    def act(self, obs: np.ndarray, *, training: bool) -> np.ndarray:
        # PPO is always stochastic on-policy, so `training` has no effect here.
        obs_t = self._tensor(obs).unsqueeze(0)
        with torch.no_grad():
            dist = self._actor(obs_t)
            raw = dist.sample()
            log_prob = dist.log_prob(raw)
            value = self._critic(obs_t).squeeze(-1)

        raw_np = raw.squeeze(0).cpu().numpy()
        self._pending = _Pending(
            obs=obs,
            action=raw_np,
            log_prob=float(log_prob.item()),
            value=float(value.item()),
        )
        return self._env_action(raw_np)

    def observe(self, transition: Transition) -> None:
        if self._pending is None:
            raise RuntimeError("observe() called before act()")
        p = self._pending
        reward = transition.reward
        if transition.truncated and not transition.terminated:
            # Time-limit cutoff is not a real terminal: bootstrap the future into the reward.
            reward += self._config.gamma * self._value(transition.next_obs)

        self._buffer.add(
            obs=p.obs,
            action=p.action,
            log_prob=p.log_prob,
            value=p.value,
            reward=reward,
            done=transition.terminated or transition.truncated,
        )
        self._last_next_obs = transition.next_obs
        self._pending = None

    def update(self) -> Mapping[str, float] | None:
        cfg = self._config
        if len(self._buffer) < cfg.rollout_steps or self._last_next_obs is None:
            return None
        self._buffer.finalize(
            self._value(self._last_next_obs), cfg.gamma, cfg.gae_lambda
        )
        metrics = self._optimize()
        self._buffer.clear()
        return metrics

    def _optimize(self) -> dict[str, float]:
        cfg = self._config
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        n_batches = 0

        for _ in range(cfg.epochs):
            for mb in self._buffer.minibatches(cfg.minibatch_size):
                obs = self._tensor(mb.obs)
                actions = self._tensor(mb.actions, dtype=None)
                old_log_probs = self._tensor(mb.old_log_probs)
                returns = self._tensor(mb.returns)
                advantages = self._tensor(mb.advantages)
                advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )

                dist = self._actor(obs)
                new_log_probs = dist.log_prob(actions)
                entropy = dist.entropy().mean()
                values = self._critic(obs).squeeze(-1)

                ratio = (new_log_probs - old_log_probs).exp()
                unclipped = ratio * advantages
                clipped = (
                    ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
                )
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = F.mse_loss(values, returns)
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                self._optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self._params, cfg.max_grad_norm)
                self._optimizer.step()

                totals["policy_loss"] += float(policy_loss.item())
                totals["value_loss"] += float(value_loss.item())
                totals["entropy"] += float(entropy.item())
                n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    def _value(self, obs: np.ndarray) -> float:
        with torch.no_grad():
            return float(self._critic(self._tensor(obs).unsqueeze(0)).item())

    def _env_action(self, action: np.ndarray) -> np.ndarray:
        if isinstance(self._action_space, gym.spaces.Box):
            return np.clip(action, self._action_space.low, self._action_space.high)
        return action
