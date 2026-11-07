# src/rl/experiment.py

# pyright: reportAny = false
# pyright: reportExplicitAny = false

import dataclasses
import json
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from rl.algorithms import AlgorithmCatalog
from rl.loggers import CompositeLogger, CSVLogger, PrintLogger
from rl.trainer import Trainer


@dataclass(frozen=True)
class ExperimentSpec:
    algorithm: str
    env_id: str
    total_steps: int
    seed: int = 0
    device: str = "cpu"
    results_root: Path = Path("runs")
    algo_overrides: dict[str, Any] = field(default_factory=dict)


class RunDirectory:
    """Owns the on-disk layout of one run. Nothing else builds these paths."""

    def __init__(self, root: Path, name: str) -> None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path: Path = root / f"{name}-{stamp}"
        self.path.mkdir(parents=True, exist_ok=False)

    @property
    def metrics_csv(self) -> Path:
        return self.path / "metrics.csv"

    def save_json(self, filename: str, payload: object) -> None:
        _ = (self.path / filename).write_text(
            json.dumps(payload, indent=2, default=str)
        )


class Experiment:
    """Wires one run together. Takes its catalog by injection, so tests can swap it."""

    def __init__(self, spec: ExperimentSpec, catalog: AlgorithmCatalog) -> None:
        self._spec: ExperimentSpec = spec
        self._catalog: AlgorithmCatalog = catalog

    def run(self) -> RunDirectory:
        spec = self._spec
        algorithm = self._catalog.get(spec.algorithm)
        self._seed_everything(spec.seed)

        run_dir = RunDirectory(
            spec.results_root, f"{spec.algorithm}-{spec.env_id}-s{spec.seed}"
        )
        run_dir.save_json("experiment.json", dataclasses.asdict(spec))

        env = gym.make(spec.env_id)
        agent = algorithm.build(
            env,
            {**spec.algo_overrides, "seed": spec.seed},
            torch.device(spec.device),
        )
        logger = CompositeLogger(PrintLogger(), CSVLogger(run_dir.metrics_csv))
        try:
            Trainer(
                env, agent, total_steps=spec.total_steps, seed=spec.seed, logger=logger
            ).run()
        finally:
            logger.close()
            env.close()
        return run_dir

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        _ = torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
