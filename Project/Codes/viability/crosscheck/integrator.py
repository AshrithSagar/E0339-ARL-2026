"""Double integrator on an integer grid, as in the reference scripts.

State (p, v) with p in {0..30} and v in {-10..10}; integer accelerations a in
{-3..3}; unsafe set {p = p_max}. A continuous successor is split onto the grid by
the 1-D barycentric weights of each coordinate (LinearLookup), so with dt = 1 the
dynamics are deterministic and with dt = 0.5 they are not.
"""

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
    StateGrid,
)


@dataclass(frozen=True, slots=True)
class DoubleIntegratorSystem(ContinuousSystem):
    """v' = clip(v + a_eff dt), p' = clip(p + v dt) (or v' dt if semi_implicit).

    a_eff = clip(a + w, -a_bound, a_bound): w is an action slip. The margin is
    scale * (offset - p) on the safe set and `unsafe_margin` (< 0) at p >= p_max.
    """

    dt: float = 0.5
    p_max: float = 30.0
    v_bound: float = 10.0
    a_bound: float = 3.0
    semi_implicit: bool = False
    margin_offset: float = 29.5
    margin_scale: float = 1.0
    unsafe_margin: float = -20.0

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.margin_scale <= 0.0:
            raise ValueError("dt and margin_scale must be positive")
        if self.unsafe_margin >= 0.0:
            raise ValueError("unsafe_margin must be negative")
        if self.margin_scale * (self.margin_offset - (self.p_max - 1.0)) < 0.0:
            raise ValueError("the margin must be >= 0 on every safe grid row")

    @override
    def step(self, states: FloatArray, action: float, disturbance: float) -> FloatArray:
        p: FloatArray = states[..., 0]
        v: FloatArray = states[..., 1]
        accel: float = float(np.clip(action + disturbance, -self.a_bound, self.a_bound))
        v_next: FloatArray = np.clip(v + accel * self.dt, -self.v_bound, self.v_bound)
        drift: FloatArray = v_next if self.semi_implicit else v
        p_next: FloatArray = np.clip(p + drift * self.dt, 0.0, self.p_max)
        return np.stack([p_next, v_next], axis=-1)

    @override
    def margin(self, states: FloatArray) -> FloatArray:
        p: FloatArray = states[..., 0]
        safe: FloatArray = self.margin_scale * (self.margin_offset - p)
        return np.where(p >= self.p_max, self.unsafe_margin, safe)


@dataclass(frozen=True, slots=True)
class IntegerIntegratorExample(GridExample):
    """The reference scripts' model: integer nodes, barycentric splitting, slip q.

    Slip: with probability q the acceleration is a - 1 or a + 1 (q/2 each), clipped.
    """

    system: DoubleIntegratorSystem = field(default_factory=DoubleIntegratorSystem)
    slip: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.slip < 1.0:
            raise ValueError("slip must lie in [0, 1)")

    @property
    @override
    def name(self) -> str:
        return f"integer integrator (dt {self.system.dt:g}, slip {self.slip:g})"

    @property
    @override
    def design_law(self) -> FiniteDisturbance:
        if self.slip == 0.0:
            return FiniteDisturbance(np.array([0.0]), np.array([1.0]), name="no slip")
        q: float = self.slip
        return FiniteDisturbance(
            np.array([-1.0, 0.0, 1.0]),
            np.array([q / 2.0, 1.0 - q, q / 2.0]),
            name=f"slip {q:g}",
        )

    @override
    def builder(self) -> GridMDPBuilder:
        s: DoubleIntegratorSystem = self.system
        bound: int = int(s.a_bound)
        return GridMDPBuilder(
            system=s,
            grid=StateGrid(
                np.arange(0.0, s.p_max + 1.0),
                np.arange(-s.v_bound, s.v_bound + 1.0),
            ),
            actions=np.arange(-bound, bound + 1, dtype=np.float64),
            disturbance=self.design_law,
            lookup=LinearLookup(),
        )

    @override
    def build(self) -> ExampleInstance:
        builder: GridMDPBuilder = self.builder()
        return ExampleInstance(
            name=self.name,
            description=(
                "Double integrator on integer nodes (reference scripts); margin = "
                f"{self.system.margin_offset:g} - p, {self.system.unsafe_margin:g} at "
                "the wall."
            ),
            mdp=builder.build(),
            layout=builder.layout("position p", "velocity v"),
        )
