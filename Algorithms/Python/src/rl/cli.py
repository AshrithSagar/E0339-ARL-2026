# src/rl/cli.py

# pyright: reportAny = false
# pyright: reportExplicitAny = false
# pyright: reportUnusedCallResult = false

import argparse
import ast
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rl.algorithms import AlgorithmCatalog
from rl.experiment import Experiment, ExperimentSpec


class TrainCLI:
    def __init__(self, catalog: AlgorithmCatalog | None = None) -> None:
        self._catalog: AlgorithmCatalog = catalog or AlgorithmCatalog.default()

    def main(self, argv: Sequence[str] | None = None) -> None:
        args = self._parser().parse_args(argv)
        spec = ExperimentSpec(
            algorithm=args.algo,
            env_id=args.env,
            total_steps=args.steps,
            seed=args.seed,
            device=args.device,
            results_root=Path(args.results),
            algo_overrides=self._parse_overrides(args.set),
        )
        run_dir = Experiment(spec, self._catalog).run()
        print(f"Results written to {run_dir.path}")

    def _parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Train an RL agent.")
        parser.add_argument("--algo", required=True, choices=self._catalog.names())
        parser.add_argument(
            "--env", required=True, help="Gymnasium env id, e.g. CartPole-v1"
        )
        parser.add_argument("--steps", type=int, default=50_000)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--results", default="runs")
        parser.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="Override an algorithm config field, e.g. --set lr=1e-4 --set hidden=(128,128)",
        )
        return parser

    def _parse_overrides(self, pairs: list[str]) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        for pair in pairs:
            key, sep, raw = pair.partition("=")
            if not sep:
                raise SystemExit(f"--set expects KEY=VALUE, got '{pair}'")
            try:
                overrides[key] = ast.literal_eval(raw)
            except ValueError, SyntaxError:
                overrides[key] = raw  # fall back to a plain string
        return overrides
