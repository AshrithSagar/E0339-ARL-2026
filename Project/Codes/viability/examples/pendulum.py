"""Inverted pendulum kept near upright with limited torque: state (theta, omega)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

import numpy as np

from viability.core.types import FloatArray
from viability.examples.base import ExampleInstance
from viability.examples.grid_system import (
    ContinuousSystem,
    FiniteDisturbance,
    GridExample,
    GridMDPBuilder,
    LinearLookup,
    Lookup,
    OutOfBounds,
    StateGrid,
)


@dataclass(frozen=True, slots=True)
class PendulumSystem(ContinuousSystem):
    """omega' = omega + (g/l sin(theta) + u + w) dt, theta' = theta + omega' dt.

    Torque is in units of angular acceleration. Margin l = theta_max - |theta|:
    the pendulum must stay within theta_max of upright.
    """

    dt: float = 0.05
    gravity: float = 9.81  # g / l
    theta_max: float = 0.5

    @override
    def step(self, states: FloatArray, action: float, disturbance: float) -> FloatArray:
        theta: FloatArray = states[..., 0]
        omega: FloatArray = states[..., 1]
        omega_next: FloatArray = (
            omega + (self.gravity * np.sin(theta) + action + disturbance) * self.dt
        )
        return np.stack([theta + omega_next * self.dt, omega_next], axis=-1)

    @override
    def margin(self, states: FloatArray) -> FloatArray:
        return self.theta_max - np.abs(states[..., 0])


@dataclass(frozen=True, slots=True)
class PendulumExample(GridExample):
    """|u| <= 4 can hold the pendulum statically only for |theta| <= asin(4/9.81) ~ 0.42,
    inside the safe band |theta| <= 0.5, so viability depends on theta and omega together.

    Successors outside the grid (|omega| > omega_bound) go to an absorbing unsafe sink.
    """

    system: PendulumSystem = field(default_factory=PendulumSystem)
    n_theta: int = 101
    n_omega: int = 101
    theta_bound: float = 0.7
    omega_bound: float = 3.0
    torque: float = 4.0
    n_actions: int = 9
    lookup: Lookup = field(default_factory=LinearLookup)
    disturbance: FiniteDisturbance = field(
        default_factory=lambda: FiniteDisturbance(
            np.array([-1.0, 0.0, 1.0]), np.array([0.25, 0.5, 0.25])
        )
    )

    @property
    @override
    def name(self) -> str:
        return f"pendulum ({self.lookup.label()}, {self.n_theta}x{self.n_omega})"

    @override
    def builder(self) -> GridMDPBuilder:
        return GridMDPBuilder(
            system=self.system,
            grid=StateGrid.uniform(
                (-self.theta_bound, self.theta_bound),
                self.n_theta,
                (-self.omega_bound, self.omega_bound),
                self.n_omega,
            ),
            actions=np.linspace(-self.torque, self.torque, self.n_actions),
            disturbance=self.disturbance,
            lookup=self.lookup,
            out_of_bounds=OutOfBounds.SINK,
            sink_margin=-1.0,
        )

    @property
    @override
    def design_law(self) -> FiniteDisturbance:
        return self.disturbance

    @override
    def build(self) -> ExampleInstance:
        builder: GridMDPBuilder = self.builder()
        return ExampleInstance(
            name=self.name,
            description=(
                f"Inverted pendulum, |u| <= {self.torque}, safe while |theta| <= "
                f"{self.system.theta_max}; leaving |omega| <= {self.omega_bound} is unsafe."
            ),
            mdp=builder.build(),
            layout=builder.layout(
                "angle theta [rad]", "angular velocity omega [rad/s]"
            ),
        )
