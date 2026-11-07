# src/rl/trainer.py

# pyright: reportAny = false

from collections.abc import Mapping
from typing import final

import gymnasium as gym

from rl.core import Agent, Logger, Transition


class PrintLogger:
    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        formatted = "  ".join(f"{k}={v:.3f}" for k, v in metrics.items())
        print(f"step {step:>7d}  {formatted}")


@final
class Trainer:
    """Runs the environment loop. Knows only the Agent interface (Dependency Inversion)."""

    def __init__(
        self,
        env: gym.Env,
        agent: Agent,
        *,
        total_steps: int,
        seed: int = 0,
        logger: Logger | None = None,
    ) -> None:
        self._env = env
        self._agent = agent
        self._total_steps = total_steps
        self._seed = seed
        self._logger: Logger = logger or PrintLogger()

    def run(self) -> None:
        obs, _ = self._env.reset(seed=self._seed)
        episode_return = 0.0
        for step in range(self._total_steps):
            action = self._agent.act(obs, training=True)
            next_obs, reward, terminated, truncated, _ = self._env.step(action)
            self._agent.observe(
                Transition(
                    obs=obs,
                    action=action,
                    reward=float(reward),
                    next_obs=next_obs,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )
            )
            metrics = self._agent.update()
            if metrics is not None:
                self._logger.log(step, metrics)

            episode_return += float(reward)
            if terminated or truncated:
                self._logger.log(step, {"episode_return": episode_return})
                obs, _ = self._env.reset()
                episode_return = 0.0
            else:
                obs = next_obs
