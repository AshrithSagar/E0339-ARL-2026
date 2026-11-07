# src/rl/loggers.py

import csv
from _csv import Writer
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from rl.core import Logger


class PrintLogger:
    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        formatted = "  ".join(f"{k}={v:.3f}" for k, v in metrics.items())
        print(f"step {step:>7d}  {formatted}")

    def close(self) -> None:
        pass


class CSVLogger:
    """Long format (step, metric, value), so metrics that appear sometimes need no schema."""

    def __init__(self, path: Path) -> None:
        self._file: TextIO = path.open("w", newline="")
        self._writer: Writer = csv.writer(self._file)
        self._writer.writerow(["step", "metric", "value"])

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        for name, value in metrics.items():
            self._writer.writerow([step, name, value])
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class CompositeLogger:
    """Fans out to several loggers. Composition over inheritance."""

    def __init__(self, *loggers: Logger) -> None:
        self._loggers: tuple[Logger, ...] = loggers

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        for logger in self._loggers:
            logger.log(step, metrics)

    def close(self) -> None:
        for logger in self._loggers:
            logger.close()
