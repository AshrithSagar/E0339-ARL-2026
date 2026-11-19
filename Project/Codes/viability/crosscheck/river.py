"""A boat on a river with a rock and a waterfall (rebuilt from a figure).

Cells (x, y), x in {0..length} downstream, y in {-half_width..half_width}. The
waterfall is the column x = length, the rock is a disc of cells; both are unsafe
and absorbing. The current carries the boat `current` cells downstream per step in
the middle of the river and not at all within `calm_band` cells of either bank.
The boat steers across: y' = y + a with a in {-1, 0, 1}; with probability `slip`
the steering fails (a = 0). Only the destination cell is checked, and y is
clamped at the banks.

The figure's code is not in reference/. These dynamics reproduce its picture: a
non-viable fan in front of the waterfall with slope current : 1, and a narrow
non-viable shadow upstream of the rock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples.base import Example, ExampleInstance, GridLayout


@dataclass(frozen=True, slots=True)
class RiverCrossing(Example):
    length: int = 40
    half_width: int = 15
    current: int = 2
    calm_band: int = 5
    rock_center: tuple[float, float] = (20.0, 0.0)
    rock_radius: float = 4.5
    slip: float = 0.0
    unsafe_margin: float = -1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.slip < 1.0:
            raise ValueError("slip must lie in [0, 1)")
        if self.current < 1 or not 0 < self.calm_band <= self.half_width:
            raise ValueError("need current >= 1 and 0 < calm_band <= half_width")
        if self.unsafe_margin >= 0.0:
            raise ValueError("unsafe_margin must be negative")

    @property
    @override
    def name(self) -> str:
        return f"river crossing (slip {self.slip:g})"

    @property
    def xs(self) -> IntArray:
        return np.arange(self.length + 1, dtype=np.intp)

    @property
    def ys(self) -> IntArray:
        return np.arange(-self.half_width, self.half_width + 1, dtype=np.intp)

    def cell_coordinates(self) -> tuple[IntArray, IntArray]:
        """x and y of every state, flattened x major (the GridLayout order)."""
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
        return gx.ravel(), gy.ravel()

    def index(self, x: IntArray, y: IntArray) -> IntArray:
        return (x * self.ys.size + (y + self.half_width)).astype(np.intp)

    def unsafe(self) -> BoolArray:
        x, y = self.cell_coordinates()
        cx, cy = self.rock_center
        rock: BoolArray = (x - cx) ** 2 + (y - cy) ** 2 <= self.rock_radius**2
        return rock | (x >= self.length)

    def flow(self, y: IntArray) -> IntArray:
        calm: BoolArray = np.abs(y) > self.half_width - self.calm_band
        return np.where(calm, 0, self.current).astype(np.intp)

    def margin(self) -> FloatArray:
        """Euclidean distance to the nearest unsafe cell minus 1/2; unsafe_margin on U."""
        x, y = self.cell_coordinates()
        bad: BoolArray = self.unsafe()
        fx: FloatArray = x.astype(np.float64)
        fy: FloatArray = y.astype(np.float64)
        dx: FloatArray = fx[:, np.newaxis] - fx[bad][np.newaxis]
        dy: FloatArray = fy[:, np.newaxis] - fy[bad][np.newaxis]
        distance: FloatArray = np.sqrt(dx**2 + dy**2).min(axis=1) - 0.5
        return np.where(bad, self.unsafe_margin, distance)

    def _successor(self, steer: int) -> IntArray:
        x, y = self.cell_coordinates()
        x_next: IntArray = np.minimum(x + self.flow(y), self.length)
        y_next: IntArray = np.clip(y + steer, -self.half_width, self.half_width)
        nxt: IntArray = self.index(x_next, y_next)
        return np.where(self.unsafe(), np.arange(x.size), nxt).astype(np.intp)

    @override
    def build(self) -> ExampleInstance:
        steers: tuple[int, ...] = (-1, 0, 1)
        stay: IntArray = self._successor(0)
        successors: IntArray = np.stack(
            [np.stack([self._successor(a), stay], axis=-1) for a in steers]
        )
        probs: FloatArray = np.zeros(successors.shape)
        probs[..., 0] = 1.0 - self.slip
        probs[..., 1] = self.slip
        mdp = FiniteMDP(margin=self.margin(), successors=successors, probs=probs)
        return ExampleInstance(
            name=self.name,
            description=(
                f"Boat on a river: current {self.current} cells/step except within "
                f"{self.calm_band} cells of the banks, steering +-1 cell (fails with "
                f"probability {self.slip:g}), a rock and a waterfall at x = {self.length}."
            ),
            mdp=mdp,
            layout=GridLayout(
                self.xs.astype(np.float64),
                self.ys.astype(np.float64),
                "x (downstream, waterfall at right)",
                "y (across the river)",
            ),
        )
