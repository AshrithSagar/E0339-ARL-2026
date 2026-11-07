# src/rl/algorithms.py

# pyright: reportAny = false
# pyright: reportExplicitAny = false

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import torch

from rl.core import Agent
from rl.dqn import DQNAgent, DQNConfig
from rl.ppo import PPOAgent, PPOConfig
from rl.registry import Registry
from rl.sac import SACAgent, SACConfig


@dataclass(frozen=True)
class AlgorithmSpec:
    """Everything needed to construct an algorithm from a name and a dict of overrides."""

    name: str
    config_type: type[Any]
    builder: Callable[[gym.Env, Any, torch.device], Agent]

    def build(
        self, env: gym.Env, overrides: Mapping[str, Any], device: torch.device
    ) -> Agent:
        # dataclasses.replace raises TypeError on unknown field names, so typos fail loudly.
        config = dataclasses.replace(self.config_type(), **overrides)
        return self.builder(env, config, device)


class AlgorithmCatalog:
    def __init__(self) -> None:
        self._registry: Registry[AlgorithmSpec] = Registry("algorithm")

    @classmethod
    def default(cls) -> AlgorithmCatalog:
        catalog = cls()
        catalog.register(AlgorithmSpec("dqn", DQNConfig, DQNAgent.from_env))
        catalog.register(AlgorithmSpec("ppo", PPOConfig, PPOAgent.from_env))
        catalog.register(AlgorithmSpec("sac", SACConfig, SACAgent.from_env))
        return catalog

    def register(self, spec: AlgorithmSpec) -> None:
        self._registry.register(spec.name, spec)

    def get(self, name: str) -> AlgorithmSpec:
        return self._registry.get(name)

    def names(self) -> list[str]:
        return self._registry.names()
