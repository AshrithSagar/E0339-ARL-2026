"""Slippery gridworld with lava: a small discrete example where viability is nontrivial."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np

from viability.core.mdp import FiniteMDP
from viability.core.types import FloatArray, IntArray
from viability.examples.base import Example, ExampleInstance


@dataclass(frozen=True, slots=True)
class SlipperyGridworld(Example):
    """Cells: '.' free, '#' wall, 'L' lava (unsafe, absorbing).

    Actions N, E, S, W, stay. A move goes as intended with probability 1 - slip and
    sideways (each perpendicular direction) with slip / 2. 'Stay' drifts to each
    neighbour with slip / 4. Blocked moves stay put. The margin of a free cell is
    its walking distance to the nearest lava; lava has margin -1.

    The default layout has two open areas joined by a 2-row corridor (rows 4-5)
    and two 1-wide gaps through lava (column 6 of rows 3 and 6). In a 1-wide gap
    every action can slip into lava, so those cells are safe but not viable; in
    the 2-row corridor a car can step between the rows, so it stays viable.
    """

    DEFAULT_LAYOUT: ClassVar[tuple[str, ...]] = (
        "#############",
        "#...........#",
        "#...........#",
        "#..LLL.LLL..#",
        "#...........#",
        "#...........#",
        "#LLLLL.LLLLL#",
        "#...........#",
        "#...........#",
        "#############",
    )
    MOVES: ClassVar[tuple[tuple[int, int], ...]] = ((-1, 0), (0, 1), (1, 0), (0, -1))

    layout_rows: tuple[str, ...] = DEFAULT_LAYOUT
    slip: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 < self.slip < 1.0:
            raise ValueError("slip must lie in (0, 1)")
        if len({len(r) for r in self.layout_rows}) != 1:
            raise ValueError("layout rows must have equal length")

    @property
    @override
    def name(self) -> str:
        return f"slippery gridworld (slip {self.slip:g})"

    def _cells(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r, row in enumerate(self.layout_rows)
            for c, ch in enumerate(row)
            if ch != "#"
        ]

    def _is_open(self, r: int, c: int) -> bool:
        rows: tuple[str, ...] = self.layout_rows
        return 0 <= r < len(rows) and 0 <= c < len(rows[0]) and rows[r][c] != "#"

    def _distances_to_lava(
        self, cells: list[tuple[int, int]]
    ) -> dict[tuple[int, int], int]:
        dist: dict[tuple[int, int], int] = {}
        queue: deque[tuple[int, int]] = deque()
        for cell in cells:
            if self.layout_rows[cell[0]][cell[1]] == "L":
                dist[cell] = 0
                queue.append(cell)
        while queue:
            r, c = queue.popleft()
            for dr, dc in self.MOVES:
                nxt = (r + dr, c + dc)
                if self._is_open(*nxt) and nxt not in dist:
                    dist[nxt] = dist[(r, c)] + 1
                    queue.append(nxt)
        return dist

    def _move(self, cell: tuple[int, int], direction: int) -> tuple[int, int]:
        dr, dc = self.MOVES[direction]
        nxt = (cell[0] + dr, cell[1] + dc)
        return nxt if self._is_open(*nxt) else cell

    @override
    def build(self) -> ExampleInstance:
        cells: list[tuple[int, int]] = self._cells()
        index: dict[tuple[int, int], int] = {cell: i for i, cell in enumerate(cells)}
        dist = self._distances_to_lava(cells)
        n: int = len(cells)
        margin: FloatArray = np.array(
            [
                -1.0 if self.layout_rows[r][c] == "L" else float(dist.get((r, c), n))
                for r, c in cells
            ]
        )
        kernel: FloatArray = np.zeros((5, n, n))
        for cell, i in index.items():
            if self.layout_rows[cell[0]][cell[1]] == "L":
                kernel[:, i, i] = 1.0
                continue
            for a in range(4):
                kernel[a, i, index[self._move(cell, a)]] += 1.0 - self.slip
                for side in ((a + 1) % 4, (a + 3) % 4):
                    kernel[a, i, index[self._move(cell, side)]] += self.slip / 2.0
            kernel[4, i, i] += 1.0 - self.slip
            for d in range(4):
                kernel[4, i, index[self._move(cell, d)]] += self.slip / 4.0
        return ExampleInstance(
            name=self.name,
            description=f"{len(self.layout_rows)}x{len(self.layout_rows[0])} gridworld, "
            f"{n} cells, slip probability {self.slip}.",
            mdp=FiniteMDP.from_dense(margin, kernel),
        )

    def cell_coordinates(self) -> IntArray:
        """(row, col) of each state, in state order."""
        return np.array(self._cells(), dtype=np.intp)

    def picture(self, flat: FloatArray) -> FloatArray:
        """Per-state values on the full layout, NaN on walls (for imshow)."""
        rows, cols = len(self.layout_rows), len(self.layout_rows[0])
        out: FloatArray = np.full((rows, cols), np.nan)
        coords: IntArray = self.cell_coordinates()
        out[coords[:, 0], coords[:, 1]] = flat
        return out
