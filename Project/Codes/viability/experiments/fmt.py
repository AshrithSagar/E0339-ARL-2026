"""Number formatting for report tables."""

from __future__ import annotations

import math


class Fmt:
    @staticmethod
    def num(x: float, digits: int = 3) -> str:
        if math.isnan(x):
            return "-"
        if x == 0.0:
            return "0"
        if abs(x) >= 1e4 or abs(x) < 1e-3:
            return f"{x:.{max(digits - 1, 1)}e}"
        return f"{x:.{digits}g}" if abs(x) >= 1 else f"{x:.{digits}f}"

    @staticmethod
    def pct(x: float) -> str:
        if math.isnan(x):
            return "-"
        return f"{100.0 * x:.1f}%"

    @staticmethod
    def count(n: int, total: int) -> str:
        return f"{n}/{total}"
