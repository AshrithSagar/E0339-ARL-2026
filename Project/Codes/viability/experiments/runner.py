"""The ordered list of experiments, and the runner that writes the report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from viability.crosscheck.experiments import E14CrossCheck, E15ZeroSet, E16River
from viability.experiments.framework import Experiment, ExperimentResult, RunContext
from viability.experiments.part1_claims import (
    E01EntropicLimit,
    E02Interchange,
    E03BellmanPartOne,
    E04RiskNeutralGap,
    E05Detection,
)
from viability.experiments.part2_claims import (
    E06FixedPolicyLimit,
    E07BellmanPartTwo,
    E08OptimalLimit,
    E09Contraction,
    E10IterationRate,
)
from viability.experiments.practice import (
    E11GridRefinement,
    E12Asynchronous,
    E13Controllers,
)
from viability.experiments.report import ReportWriter


class ExperimentRegistry:
    ALL: ClassVar[tuple[type[Experiment], ...]] = (
        E01EntropicLimit,
        E02Interchange,
        E03BellmanPartOne,
        E04RiskNeutralGap,
        E05Detection,
        E06FixedPolicyLimit,
        E07BellmanPartTwo,
        E08OptimalLimit,
        E09Contraction,
        E10IterationRate,
        E11GridRefinement,
        E12Asynchronous,
        E13Controllers,
        E14CrossCheck,
        E15ZeroSet,
        E16River,
    )

    @classmethod
    def select(
        cls,
        keys: tuple[str, ...],
        catalog: tuple[type[Experiment], ...] | None = None,
    ) -> tuple[Experiment, ...]:
        wanted: set[str] = {k.upper() for k in keys}
        pool: tuple[type[Experiment], ...] = cls.ALL if catalog is None else catalog
        return tuple(e() for e in pool if not wanted or e.key.upper() in wanted)


@dataclass(frozen=True, slots=True)
class ExperimentRunner:
    out_dir: Path
    quick: bool = False
    only: tuple[str, ...] = field(default_factory=tuple)
    catalog: tuple[type[Experiment], ...] | None = None
    title: str = "viability_softmin.pdf: experiments"
    command: str = "python -m viability.experiments"

    def run(self) -> tuple[ExperimentResult, ...]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ctx = RunContext(out_dir=self.out_dir, quick=self.quick)
        results: list[ExperimentResult] = []
        for experiment in ExperimentRegistry.select(self.only, self.catalog):
            print(f"[{experiment.key}] {experiment.title} ...", flush=True)
            result: ExperimentResult = experiment.execute(ctx)
            results.append(result)
            print(
                f"[{experiment.key}] {result.passed}/{len(result.checks)} checks passed "
                f"in {result.seconds:.1f} s",
                flush=True,
            )
        report: Path = ReportWriter(
            tuple(results), self.quick, self.title, self.command
        ).write(self.out_dir)
        print(f"report: {report}")
        return tuple(results)
