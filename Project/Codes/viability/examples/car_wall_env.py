"""Gymnasium wrapper of the car-wall system (the only module that needs gymnasium)."""

from __future__ import annotations

from typing import Any, override

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from viability.core.types import FloatArray
from viability.examples.car_wall import CarWallSystem
from viability.examples.grid_system import FiniteDisturbance

type StepInfo = dict[str, float | bool]


class CarWallEnv(gym.Env[FloatArray, FloatArray]):
    """Observation (d, v); action a in [a_min, a_max]; w drawn from the TRUE law.

    Terminates when the car crashes (d <= 0) or stops (v = 0).
    """

    def __init__(
        self,
        system: CarWallSystem | None = None,
        disturbance: FiniteDisturbance | None = None,
        a_bounds: tuple[float, float] = (-4.0, 3.0),
        init_distance: tuple[float, float] = (30.0, 70.0),
        init_speed: tuple[float, float] = (5.0, 20.0),
        max_steps: int = 400,
    ) -> None:
        self.system: CarWallSystem = system if system is not None else CarWallSystem()
        self.disturbance: FiniteDisturbance = (
            disturbance
            if disturbance is not None
            else FiniteDisturbance(
                np.array([-1.0, 0.0, 1.5]), np.array([0.3, 0.4, 0.3])
            )
        )
        self.a_bounds: tuple[float, float] = a_bounds
        self.init_distance: tuple[float, float] = init_distance
        self.init_speed: tuple[float, float] = init_speed
        self.max_steps: int = max_steps
        self._rng: np.random.Generator = np.random.default_rng()
        self._state: FloatArray = np.zeros(2)
        self._steps: int = 0
        self.action_space = spaces.Box(low=a_bounds[0], high=a_bounds[1], shape=(1,))
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, 0.0]), high=np.array([np.inf, self.system.v_max])
        )
        self.metadata: dict[str, Any] = {"render_modes": []}

    @override
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, StepInfo]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = np.array(
            [
                self._rng.uniform(*self.init_distance),
                self._rng.uniform(*self.init_speed),
            ]
        )
        self._steps = 0
        return self._state.copy(), self._info(0.0)

    @override
    def step(
        self, action: FloatArray | float
    ) -> tuple[FloatArray, float, bool, bool, StepInfo]:
        accel: float = float(np.clip(np.asarray(action).reshape(-1)[0], *self.a_bounds))
        w: float = self.disturbance.sample(self._rng)
        self._state = self.system.step(self._state, accel, w)
        self._steps += 1
        crashed: bool = bool(self._state[0] <= 0.0)
        terminated: bool = crashed or bool(self._state[1] <= 0.0)
        truncated: bool = not terminated and self._steps >= self.max_steps
        reward: float = -100.0 if crashed else float(self._state[1]) * self.system.dt
        return self._state.copy(), reward, terminated, truncated, self._info(w)

    def _info(self, w: float) -> StepInfo:
        margin: float = float(self.system.margin(self._state))
        return {
            "margin": margin,
            "unsafe": margin < 0.0,
            "crashed": bool(self._state[0] <= 0.0),
            "disturbance": w,
        }
