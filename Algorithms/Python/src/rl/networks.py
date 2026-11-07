# src/rl/networks.py

# pyright: reportAny = false

import copy
from abc import ABC, abstractmethod
from typing import override

import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Distribution, Independent, Normal


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width_in = in_dim
        for width in hidden:
            layers += [nn.Linear(width_in, width), nn.ReLU()]
            width_in = width
        layers.append(nn.Linear(width_in, out_dim))
        self.net: nn.Module = nn.Sequential(*layers)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TargetNetwork:
    """A frozen copy of a module that trails an online network."""

    def __init__(self, online: nn.Module) -> None:
        self._online: nn.Module = online
        self.module: nn.Module = copy.deepcopy(online)
        _ = self.module.requires_grad_(False)

    def hard_sync(self) -> None:
        _ = self.module.load_state_dict(self._online.state_dict())

    def soft_sync(self, tau: float) -> None:
        with torch.no_grad():
            for target_p, online_p in zip(
                self.module.parameters(), self._online.parameters()
            ):
                _ = target_p.lerp_(online_p, tau)


class Policy(nn.Module, ABC):
    """Strategy: observation -> action distribution."""

    @override
    @abstractmethod
    def forward(self, obs: Tensor) -> Distribution: ...


class CategoricalPolicy(Policy):
    def __init__(self, obs_dim: int, n_actions: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.logits: MLP = MLP(obs_dim, n_actions, hidden)

    @override
    def forward(self, obs: Tensor) -> Distribution:
        return Categorical(logits=self.logits(obs))


class GaussianPolicy(Policy):
    """Diagonal Gaussian with a state-independent log-std."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.mean: MLP = MLP(obs_dim, act_dim, hidden)
        self.log_std: nn.Parameter = nn.Parameter(torch.zeros(act_dim))

    @override
    def forward(self, obs: Tensor) -> Distribution:
        mean = self.mean(obs)
        std = self.log_std.exp().expand_as(mean)
        return Independent(Normal(mean, std), 1)
