"""One figure style for every experiment (validated categorical palette, recessive axes)."""

from __future__ import annotations

from typing import ClassVar

import matplotlib
from cycler import cycler

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from viability.core.types import FloatArray


class FigureStyle:
    """Palette slots in fixed order; 2 px lines; one y-axis per chart; no top/right spines."""

    SERIES: ClassVar[tuple[str, ...]] = (
        "#2a78d6",
        "#eb6834",
        "#1baf7a",
        "#eda100",
        "#e87ba4",
        "#008300",
        "#6250d6",
        "#e34948",
    )
    SURFACE: ClassVar[str] = "#fcfcfb"
    INK: ClassVar[str] = "#0b0b0b"
    INK_SECONDARY: ClassVar[str] = "#52514e"
    MUTED: ClassVar[str] = "#898781"
    GRIDLINE: ClassVar[str] = "#e1e0d9"
    BASELINE: ClassVar[str] = "#c3c2b7"
    NEUTRAL: ClassVar[str] = "#f0efec"
    _applied: ClassVar[bool] = False

    @classmethod
    def apply(cls) -> None:
        if cls._applied:
            return
        plt.rcParams.update(
            {
                "figure.facecolor": cls.SURFACE,
                "axes.facecolor": cls.SURFACE,
                "savefig.facecolor": cls.SURFACE,
                "axes.edgecolor": cls.BASELINE,
                "axes.labelcolor": cls.INK_SECONDARY,
                "axes.titlecolor": cls.INK,
                "axes.titlesize": 10,
                "axes.titleweight": "bold",
                "axes.labelsize": 9,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "axes.prop_cycle": cycler(color=list(cls.SERIES)),
                "grid.color": cls.GRIDLINE,
                "grid.linewidth": 0.6,
                "xtick.color": cls.MUTED,
                "ytick.color": cls.MUTED,
                "xtick.labelsize": 8,
                "ytick.labelsize": 8,
                "lines.linewidth": 2.0,
                "lines.markersize": 5.0,
                "legend.frameon": False,
                "legend.fontsize": 8,
                "font.size": 9,
            }
        )
        cls._applied = True

    @classmethod
    def panels(
        cls, n: int = 1, width: float = 6.4, height: float = 3.4
    ) -> tuple[Figure, list[Axes]]:
        cls.apply()
        fig, axes = plt.subplots(
            1, n, figsize=(width * (1 if n == 1 else 0.62 * n), height), squeeze=False
        )
        return fig, list(axes[0])

    @classmethod
    def close(cls, fig: Figure) -> None:
        plt.close(fig)

    @classmethod
    def diverging(cls) -> LinearSegmentedColormap:
        """Red (negative) to neutral gray (0) to blue (positive)."""
        return LinearSegmentedColormap.from_list(
            "signed", ["#e34948", cls.NEUTRAL, "#2a78d6"]
        )

    @classmethod
    def signed_norm(cls, values: FloatArray) -> TwoSlopeNorm:
        bound: float = float(max(abs(values.min()), abs(values.max()), 1e-9))
        return TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)

    @classmethod
    def partition(cls) -> tuple[ListedColormap, list[Patch]]:
        """0 unsafe (neutral), 1 safe but not viable (orange), 2 viable (blue)."""
        colors: list[str] = [cls.BASELINE, cls.SERIES[1], cls.SERIES[0]]
        handles: list[Patch] = [
            Patch(color=colors[2], label="viable"),
            Patch(color=colors[1], label="safe, not viable"),
            Patch(color=colors[0], label="unsafe"),
        ]
        return ListedColormap(colors), handles
