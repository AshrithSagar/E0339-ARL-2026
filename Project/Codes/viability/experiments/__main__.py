"""python -m viability.experiments [--quick] [--only E01 E05] [--out results]"""

from __future__ import annotations

import argparse
from pathlib import Path

from viability.experiments.runner import ExperimentRunner


class Cli:
    @staticmethod
    def parse() -> argparse.Namespace:
        parser = argparse.ArgumentParser(
            description="Run the viability_softmin experiments."
        )
        parser.add_argument(
            "--quick", action="store_true", help="small sizes (about a minute)"
        )
        parser.add_argument(
            "--only", nargs="*", default=[], help="experiment keys, e.g. E01 E05"
        )
        parser.add_argument(
            "--out", type=Path, default=Path("results"), help="output folder"
        )
        return parser.parse_args()

    @classmethod
    def main(cls) -> None:
        args = cls.parse()
        ExperimentRunner(
            out_dir=args.out, quick=args.quick, only=tuple(args.only)
        ).run()


if __name__ == "__main__":
    Cli.main()
