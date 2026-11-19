"""Point car braking towards a wall: state (d, v), control a, additive disturbance w."""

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
    Lookup,
    NearestLookup,
    StateGrid,
)


@dataclass(frozen=True, slots=True)
class CarWallSystem(ContinuousSystem):
    """d' = d - v dt,  v' = clip(v + (a + w) dt, 0, v_max),  l = d - v^2 / (2 a_brake)."""

    dt: float = 0.1
    v_max: float = 30.0
    a_brake: float = 4.0

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.v_max <= 0.0 or self.a_brake <= 0.0:
            raise ValueError("dt, v_max and a_brake must be positive")

    @override
    def step(self, states: FloatArray, action: float, disturbance: float) -> FloatArray:
        d: FloatArray = states[..., 0]
        v: FloatArray = states[..., 1]
        v_next: FloatArray = np.clip(
            v + (action + disturbance) * self.dt, 0.0, self.v_max
        )
        return np.stack([d - v * self.dt, v_next], axis=-1)

    @override
    def margin(self, states: FloatArray) -> FloatArray:
        return states[..., 0] - states[..., 1] ** 2 / (2.0 * self.a_brake)


@dataclass(frozen=True, slots=True)
class CarWallExample(GridExample):
    """Defaults: braking limited to a_min = -4 against a worst-case push of +1.5.

    The speed grid must resolve one step of braking (0.25 m/s here): with 0.75 m/s
    spacing a braking step snaps back to the same node and no moving car is viable.
    """

    system: CarWallSystem = field(default_factory=CarWallSystem)
    n_distance: int = 121
    n_speed: int = 121
    distance_bounds: tuple[float, float] = (-2.0, 80.0)
    a_min: float = -4.0
    a_max: float = 3.0
    n_actions: int = 15
    lookup: Lookup = field(default_factory=NearestLookup)
    disturbance: FiniteDisturbance = field(
        default_factory=lambda: FiniteDisturbance(
            np.array([-1.0, 0.0, 1.5]), np.array([0.2, 0.6, 0.2])
        )
    )

    @property
    @override
    def name(self) -> str:
        return f"car wall ({self.lookup.label()}, {self.n_distance}x{self.n_speed})"

    @override
    def builder(self) -> GridMDPBuilder:
        return GridMDPBuilder(
            system=self.system,
            grid=StateGrid.uniform(
                self.distance_bounds,
                self.n_distance,
                (0.0, self.system.v_max),
                self.n_speed,
            ),
            actions=np.linspace(self.a_min, self.a_max, self.n_actions),
            disturbance=self.disturbance,
            lookup=self.lookup,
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
                "Point car approaching a wall; margin = distance left after braking at "
                f"{self.system.a_brake} m/s^2; actions in [{self.a_min}, {self.a_max}]."
            ),
            mdp=builder.build(),
            layout=builder.layout("distance d [m]", "speed v [m/s]"),
        )
