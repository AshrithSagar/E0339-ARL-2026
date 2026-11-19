"""One figure style for every experiment (validated categorical palette, recessive axes)."""

from __future__ import annotations

from typing import ClassVar

import matplotlib
from cycler import cycler

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples.base import GridLayout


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
    def grid(
        cls, rows: int, cols: int, width: float = 4.6, height: float = 3.4
    ) -> tuple[Figure, list[Axes]]:
        cls.apply()
        fig, axes = plt.subplots(
            rows, cols, figsize=(width * cols, height * rows), squeeze=False
        )
        return fig, [ax for row in axes for ax in row]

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

    @classmethod
    def flags(cls) -> tuple[ListedColormap, list[Patch]]:
        """Part I on states, same colours as `partition`: 0 unsafe, 1 all flagged, 2 not."""
        cmap, handles = cls.partition()
        labels: tuple[str, ...] = (
            "some action unflagged",
            "every action flagged",
            "unsafe",
        )
        return cmap, [
            Patch(color=h.get_facecolor(), label=t)
            for h, t in zip(handles, labels, strict=True)
        ]

    @classmethod
    def verdicts(cls) -> tuple[ListedColormap, list[Patch]]:
        """-1 unsafe (red), 0 gray zone (neutral), 1 safe (blue)."""
        colors: list[str] = [cls.SERIES[7], cls.BASELINE, cls.SERIES[0]]
        handles: list[Patch] = [
            Patch(color=colors[2], label="called safe"),
            Patch(color=colors[1], label="gray zone"),
            Patch(color=colors[0], label="called unsafe"),
        ]
        return ListedColormap(colors), handles


class MapPainter:
    """Draws per-state data of a 2-D example as an image, with the true boundary."""

    @staticmethod
    def extent(layout: GridLayout) -> tuple[float, float, float, float]:
        dx: float = 0.5 * float(layout.x_values[1] - layout.x_values[0])
        dy: float = 0.5 * float(layout.y_values[1] - layout.y_values[0])
        return (
            float(layout.x_values[0]) - dx,
            float(layout.x_values[-1]) + dx,
            float(layout.y_values[0]) - dy,
            float(layout.y_values[-1]) + dy,
        )

    @classmethod
    def boundary(cls, ax: Axes, layout: GridLayout, viable: BoolArray) -> None:
        """The 0.5 level of the viable indicator: the exact kernel boundary."""
        ax.contour(
            layout.x_values,
            layout.y_values,
            layout.image(viable.astype(np.float64)),
            levels=[0.5],
            colors=FigureStyle.INK,
            linewidths=0.8,
        )

    @classmethod
    def _finish(cls, ax: Axes, layout: GridLayout, title: str) -> None:
        ax.set(xlabel=layout.x_label, ylabel=layout.y_label, title=title)
        ax.grid(False)

    @classmethod
    def values(
        cls,
        fig: Figure,
        ax: Axes,
        layout: GridLayout,
        data: FloatArray,
        title: str,
        clip: float | None = None,
    ) -> None:
        """Signed values on the diverging map (optionally clipped to +-clip)."""
        shown: FloatArray = data if clip is None else np.clip(data, -clip, clip)
        norm: TwoSlopeNorm = (
            FigureStyle.signed_norm(shown)
            if clip is None
            else TwoSlopeNorm(vmin=-clip, vcenter=0.0, vmax=clip)
        )
        image = ax.imshow(
            layout.image(shown),
            origin="lower",
            aspect="auto",
            cmap=FigureStyle.diverging(),
            norm=norm,
            extent=cls.extent(layout),
            interpolation="nearest",
        )
        fig.colorbar(image, ax=ax, shrink=0.85)
        cls._finish(ax, layout, title)

    @classmethod
    def categories(
        cls,
        ax: Axes,
        layout: GridLayout,
        codes: IntArray,
        palette: tuple[ListedColormap, list[Patch]],
        title: str,
        low: int,
    ) -> None:
        """Integer codes low, low + 1, ... drawn with the palette's colours."""
        cmap, handles = palette
        ax.imshow(
            layout.image(codes),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=low - 0.5,
            vmax=low + cmap.N - 0.5,
            extent=cls.extent(layout),
            interpolation="nearest",
        )
        cls._finish(ax, layout, title)
        cls.legend_below(ax, handles)

    @staticmethod
    def legend_below(ax: Axes, handles: list[Patch] | None = None) -> None:
        """Legend under the x label, so it never covers data."""
        anchor: tuple[float, float] = (0.5, -0.2)
        if handles is None:
            ax.legend(loc="upper center", bbox_to_anchor=anchor, ncol=3)
        else:
            ax.legend(
                handles=handles, loc="upper center", bbox_to_anchor=anchor, ncol=3
            )
