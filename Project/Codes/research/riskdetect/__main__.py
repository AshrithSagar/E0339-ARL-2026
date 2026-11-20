"""python -m research.riskdetect [--quick] [--only R1 R2] [--out research/results]"""

from __future__ import annotations

import argparse
from pathlib import Path

from research.riskdetect.experiments import ResearchCatalog
from viability.experiments.runner import ExperimentRunner


class Cli:
    @staticmethod
    def parse() -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Run the risk-detection study.")
        parser.add_argument(
            "--quick", action="store_true", help="fewer seeds and sizes"
        )
        parser.add_argument("--only", nargs="*", default=[], help="keys, e.g. R1 R3a")
        parser.add_argument(
            "--out", type=Path, default=Path("research/results"), help="output folder"
        )
        return parser.parse_args()

    @classmethod
    def main(cls) -> None:
        args = cls.parse()
        ExperimentRunner(
            out_dir=args.out,
            quick=args.quick,
            only=tuple(args.only),
            catalog=ResearchCatalog.ALL,
            title="When does risk sensitivity help detect unsafe actions?",
            command="python -m research.riskdetect",
        ).run()


if __name__ == "__main__":
    Cli.main()
