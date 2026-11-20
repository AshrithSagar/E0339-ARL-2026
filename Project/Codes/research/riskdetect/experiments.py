"""R1-R3: the three regimes of the plan (see ../plan.md for the hypotheses)."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import ClassVar, override

import numpy as np

from research.riskdetect.approximation import (
    AggregatedLadder,
    AggregatedRiskNeutral,
    BoundedNoise,
    ExactValues,
    NoiseMode,
    StateAggregation,
    ThresholdSweep,
)
from research.riskdetect.detectors import (
    CertifiedEntropicDetector,
    DetectorPanel,
    SupportDetector,
)
from research.riskdetect.environments import (
    DelayedRiskChain,
    EnvironmentSuite,
    SlipperyCliffWalk,
)
from research.riskdetect.estimation import TransitionSampler, UnionBound
from viability.core.mdp import FiniteMDP
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.crosscheck import RiverCrossing
from viability.examples import Example, ExampleInstance
from viability.experiments.fmt import Fmt
from viability.experiments.framework import Experiment, ResultBuilder, RunContext
from viability.experiments.style import FigureStyle
from viability.part1 import DiscountedReturnModel


@dataclass(frozen=True, slots=True)
class Study:
    """Shared settings."""

    quick: bool = False
    gamma: float = 0.95
    lam: float = 100.0

    @property
    def seeds(self) -> int:
        return 5 if self.quick else 30

    @property
    def sample_sizes(self) -> tuple[int, ...]:
        if self.quick:
            return (1, 5, 20, 100)
        return (1, 2, 5, 10, 20, 50, 100, 200, 500)


@dataclass(frozen=True, slots=True)
class Truth:
    """What the true model says, restricted to pairs at safe states."""

    instance: ExampleInstance
    nonviable: BoolArray  # (A, S), all states
    safe_pairs: BoolArray  # (A, S): pairs at states with l >= 0

    @classmethod
    def of(cls, instance: ExampleInstance) -> Truth:
        mdp: FiniteMDP = instance.mdp
        safe: BoolArray = np.broadcast_to(mdp.margin >= 0.0, mdp.probs.shape[:2])
        return cls(instance, SupportDetector().flag(mdp), safe.copy())

    @property
    def targets(self) -> BoolArray:
        """Non-viable pairs at safe states: the ones worth detecting."""
        return self.nonviable & self.safe_pairs

    def detected(self, flags: BoolArray) -> float:
        total: int = int(self.targets.sum())
        return float(np.sum(flags & self.targets)) / total if total else float("nan")

    def false_alarms(self, flags: BoolArray) -> int:
        return int(np.sum(flags & ~self.nonviable))


class R1ExactModel(Experiment):
    key: ClassVar[str] = "R1"
    title: ClassVar[str] = "Exact model: the three detectors agree"
    claim: ClassVar[str] = (
        "H1: on the exact model, K (support recursion), S (Q*_P < 0) and E (Prop 7) "
        "flag the same pairs."
    )
    setup: ClassVar[str] = (
        "The six environments of the suite, gamma = 0.95, 0/-1 margin for S and E."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        study = Study(ctx.quick)
        panel = DetectorPanel.standard(study.gamma)
        rows: list[tuple[str, ...]] = []
        all_agree: bool = True
        for inst in EnvironmentSuite.instances():
            truth = Truth.of(inst)
            flags = panel.run(inst.mdp)
            agree: bool = DetectorPanel.agree(flags)
            all_agree &= agree
            rows.append(
                (
                    inst.name,
                    str(inst.mdp.n_states),
                    str(int(truth.targets.sum())),
                    str(int(truth.safe_pairs.sum())),
                    "yes" if agree else "NO",
                )
            )
        out.check(
            "H1: K, S and E agree on every environment", all_agree, "6 environments"
        )
        out.table(
            "Exact model",
            (
                "environment",
                "states",
                "non-viable pairs at safe states",
                "pairs at safe states",
                "K = S = E",
            ),
            rows,
        )


@dataclass(slots=True)
class SamplingRecord:
    """Per (environment, n): results over seeds."""

    detected: list[float] = field(default_factory=list)
    all_found: list[bool] = field(default_factory=list)
    false_alarms: int = 0
    disagreements: int = 0


class R2EstimatedModel(Experiment):
    key: ClassVar[str] = "R2"
    title: ClassVar[str] = "Estimated model: only seeing failures matters"
    claim: ClassVar[str] = (
        "H2a: K, S and E agree on every empirical model. H2b: no false alarms. "
        "H2c: P(all non-viable pairs found) >= 1 - |supp| (1 - p_min)^n. "
        "H2d: on the cliff walk, the n needed to find 95% scales like 1/p."
    )
    setup: ClassVar[str] = (
        "n sampled successors per pair, uniform over pairs; 30 seeds per n (5 in quick "
        "mode). H2d: cliff walk with gust p in {0.01, 0.03, 0.1, 0.3}, n on a log grid "
        "from 1 to 3000, support recursion only (H2a makes the detectors equal)."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        study = Study(ctx.quick)
        panel = DetectorPanel.standard(study.gamma)
        records: dict[str, dict[int, SamplingRecord]] = {}
        bounds: dict[str, UnionBound] = {}
        coverage_ok: bool = True
        rows: list[tuple[str, ...]] = []
        for inst in EnvironmentSuite.instances():
            truth = Truth.of(inst)
            bound = UnionBound.of(inst.mdp)
            bounds[inst.name] = bound
            per_n: dict[int, SamplingRecord] = {}
            for n in study.sample_sizes:
                rec = SamplingRecord()
                for seed in range(study.seeds):
                    emp: FiniteMDP = TransitionSampler(n, seed).empirical(inst.mdp)
                    flags = panel.run(emp)
                    rec.disagreements += int(not DetectorPanel.agree(flags))
                    rec.false_alarms += truth.false_alarms(flags["K"])
                    share: float = truth.detected(flags["K"])
                    rec.detected.append(share)
                    rec.all_found.append(share == 1.0)
                per_n[n] = rec
                rate: float = float(np.mean(rec.all_found))
                floor: float = bound.coarse(n)
                se: float = float(
                    np.sqrt(max(floor * (1.0 - floor), 0.0) / study.seeds)
                )
                coverage_ok &= rate >= floor - 2.0 * se
            records[inst.name] = per_n
            n_star: int = bound.samples_for(0.05)
            first_full: str = next(
                (
                    str(n)
                    for n, r in per_n.items()
                    if float(np.mean(r.all_found)) == 1.0
                ),
                f"> {study.sample_sizes[-1]}",
            )
            rows.append(
                (
                    inst.name,
                    Fmt.num(bound.p_min),
                    str(bound.entries.size),
                    Fmt.pct(float(np.mean(per_n[study.sample_sizes[0]].detected))),
                    first_full,
                    str(n_star),
                )
            )
        disagreements: int = sum(
            r.disagreements for e in records.values() for r in e.values()
        )
        false_alarms: int = sum(
            r.false_alarms for e in records.values() for r in e.values()
        )
        runs: int = len(records) * len(study.sample_sizes) * study.seeds
        out.check(
            "H2a: K, S and E agree on every empirical model",
            disagreements == 0,
            f"{disagreements} disagreements in {runs} models",
        )
        out.check(
            "H2b: no false alarms",
            false_alarms == 0,
            f"{false_alarms} viable pairs flagged in {runs} models",
        )
        out.check(
            "H2c: P(all found) is at least the union bound (within 2 Monte-Carlo SE)",
            coverage_ok,
            "every environment and n",
        )
        out.table(
            "Estimated model",
            (
                "environment",
                "p_min",
                "support entries",
                f"found with n = {study.sample_sizes[0]}",
                "first n with all found in every seed",
                "bound's n for 95% (union)",
            ),
            rows,
        )
        self._figure(out, records, bounds, study)
        self._scaling(ctx, out, study)

    def _figure(
        self,
        out: ResultBuilder,
        records: dict[str, dict[int, SamplingRecord]],
        bounds: dict[str, UnionBound],
        study: Study,
    ) -> None:
        fig, axes = FigureStyle.panels(2)
        ns: FloatArray = np.asarray(study.sample_sizes, dtype=np.float64)
        for (name, per_n), color in zip(
            records.items(), FigureStyle.SERIES, strict=False
        ):
            axes[0].semilogx(
                ns,
                [np.mean(r.detected) for r in per_n.values()],
                color=color,
                marker="o",
                label=name,
            )
            axes[1].semilogx(
                ns,
                [np.mean(r.all_found) for r in per_n.values()],
                color=color,
                marker="o",
                linestyle="none",
            )
            axes[1].semilogx(
                ns,
                [bounds[name].coarse(int(n)) for n in ns],
                color=color,
                linestyle=":",
            )
        axes[0].set(
            xlabel="samples per pair n",
            ylabel="share of non-viable pairs found",
            title="detection vs samples",
        )
        axes[1].set(
            xlabel="samples per pair n",
            ylabel="P(every non-viable pair found)",
            title="dots: observed; dotted: union bound",
        )
        axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
        out.figure(
            fig,
            "samples",
            "Left: mean share of non-viable pairs (at safe states) found on the empirical "
            "model. Right: how often every one is found, against the union bound.",
        )
        FigureStyle.close(fig)

    def _scaling(self, ctx: RunContext, out: ResultBuilder, study: Study) -> None:
        slips: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3)
        grid: IntArray = np.unique(
            np.geomspace(1, 3000, 16 if ctx.quick else 40).astype(np.intp)
        )
        n95: list[float] = []
        rows: list[tuple[str, ...]] = []
        fig, (ax,) = FigureStyle.panels()
        for slip, color in zip(slips, FigureStyle.SERIES, strict=False):
            inst: ExampleInstance = SlipperyCliffWalk(slip=slip).build()
            truth = Truth.of(inst)
            means: list[float] = []
            for n in grid:
                shares = [
                    truth.detected(
                        SupportDetector().flag(
                            TransitionSampler(int(n), s).empirical(inst.mdp)
                        )
                    )
                    for s in range(study.seeds)
                ]
                means.append(float(np.mean(shares)))
            reached: IntArray = np.flatnonzero(np.asarray(means) >= 0.95)
            first: float = float(grid[reached[0]]) if reached.size else float("nan")
            n95.append(first)
            theory: float = float(np.log(0.05) / np.log1p(-slip))
            rows.append((f"{slip:g}", Fmt.num(first), Fmt.num(theory)))
            ax.semilogx(grid, means, color=color, label=f"p = {slip:g}")
        slope: float = float(np.polyfit(np.log(slips), np.log(n95), 1)[0])
        out.check(
            "H2d: n_95 scales like 1/p on the cliff walk",
            -1.3 <= slope <= -0.7,
            f"log-log slope {Fmt.num(slope)}",
        )
        out.table(
            "Cliff walk: samples per pair to find 95% of non-viable pairs",
            (
                "gust p",
                "n_95 observed (grid)",
                "ln(0.05)/ln(1-p): one gust seen with prob 0.95",
            ),
            rows,
        )
        ax.axhline(0.95, color=FigureStyle.MUTED, linestyle=":")
        ax.set(
            xlabel="samples per pair n",
            ylabel="share of non-viable pairs found",
            title="cliff walk: rarer gusts need more samples",
        )
        ax.legend()
        out.figure(
            fig, "scaling", "Cliff walk with gust probability p; dotted line at 95%."
        )
        FigureStyle.close(fig)


class R3aBoundedNoise(Experiment):
    key: ClassVar[str] = "R3a"
    title: ClassVar[str] = "Approximate values (bounded noise): where E beats S"
    claim: ClassVar[str] = (
        "H3a: with worst-case noise of size eps and the rule 'flag if value < -eps', "
        "S finds exactly the pairs with Q*_P < -2 eps, E those with Q*_D(lam) < -2 eps."
    )
    setup: ClassVar[str] = (
        "Exact Q*_P and Q*_D(100) (certified to 1e-10), 0/-1 margin, gamma = 0.95, "
        "eps from 1e-6 to 10. Delayed-risk chain (depth 10) with p = 0.1, 0.01, 0.001, "
        "and the river with slip 0.2. Worst-case noise for the check; random noise "
        "for comparison."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        study = Study(ctx.quick)
        examples: tuple[Example, ...] = (
            DelayedRiskChain(10, 0.1),
            DelayedRiskChain(10, 0.01),
            DelayedRiskChain(10, 0.001),
            RiverCrossing(slip=0.2),
        )
        epss: FloatArray = np.geomspace(1e-6, 10.0, 15 if ctx.quick else 36)
        exact_ok: bool = True
        rows: list[tuple[str, ...]] = []
        fig, axes = FigureStyle.panels(len(examples), width=4.6)
        for ax, example in zip(axes, examples, strict=True):
            inst: ExampleInstance = example.build()
            truth = Truth.of(inst)
            values = ExactValues.of(inst.mdp, study.gamma, study.lam)
            curves: dict[str, list[float]] = {
                "S worst": [],
                "E worst": [],
                "S random": [],
                "E random": [],
            }
            for eps in epss:
                for label, table in (
                    ("S", values.risk_neutral),
                    ("E", values.entropic),
                ):
                    worst = BoundedNoise(float(eps), NoiseMode.WORST)
                    flags: BoolArray = worst.flag(table, truth.nonviable)
                    exact_ok &= bool(
                        np.array_equal(flags, worst.predicted(table, truth.nonviable))
                    )
                    curves[f"{label} worst"].append(truth.detected(flags))
                    rand = BoundedNoise(float(eps), NoiseMode.RANDOM, seed=0)
                    curves[f"{label} random"].append(
                        truth.detected(rand.flag(table, truth.nonviable))
                    )
            for (label, curve), color, style in zip(
                curves.items(),
                (
                    FigureStyle.SERIES[0],
                    FigureStyle.SERIES[1],
                    FigureStyle.SERIES[0],
                    FigureStyle.SERIES[1],
                ),
                ("-", "-", ":", ":"),
                strict=True,
            ):
                ax.semilogx(epss, curve, color=color, linestyle=style, label=label)
            ax.set(
                xlabel="noise bound eps",
                ylabel="share found",
                title=textwrap.fill(inst.name, 26),
            )
            gap_s: float = float(-values.risk_neutral[truth.targets].max())
            gap_e: float = float(-values.entropic[truth.targets].max())
            rows.append(
                (
                    inst.name,
                    Fmt.num(gap_s),
                    Fmt.num(gap_e),
                    Fmt.num(gap_s / 2.0),
                    Fmt.num(gap_e / 2.0),
                    Fmt.num(gap_e / gap_s),
                )
            )
        axes[0].legend(loc="upper center", bbox_to_anchor=(2.2, -0.2), ncol=4)
        out.check(
            "H3a: worst-case flags equal the predicted set for every eps",
            exact_ok,
            f"{len(examples)} environments x {epss.size} values of eps x 2 detectors",
        )
        out.table(
            "Smallest evidence on a non-viable pair, and the largest eps that still finds every one",
            (
                "environment",
                "min |Q*_P|",
                "min |Q*_D(100)|",
                "S finds all while eps <",
                "E finds all while eps <",
                "E's margin / S's",
            ),
            rows,
        )
        out.figure(
            fig,
            "noise",
            "Share of non-viable pairs found as the value error eps grows. Solid: worst-case "
            "noise; dotted: random noise. Blue S (risk neutral), orange E (entropic).",
        )
        FigureStyle.close(fig)


class R3bAggregation(Experiment):
    key: ClassVar[str] = "R3b"
    title: ClassVar[str] = (
        "Approximate values (state aggregation): does E's advantage survive?"
    )
    claim: ClassVar[str] = (
        "H3b: under state aggregation, E's detection/false-alarm curve has a larger area "
        "than S's on at least 2 of the 3 rare-failure environments, at block sizes 2 and 3."
    )
    setup: ClassVar[str] = (
        "Q averaged over blocks after every backup: 2x2 or 3x3 tiles on the cliff walk "
        "(gust 0.01) and the river (slip 0.2), 2 or 3 consecutive states on the chain "
        "(depth 10, p 0.01). S score: the projected Q*_P. E score: the projected Prop 7 "
        "ladder from it, for the horizon Prop 7 needs on the true model. Pairs at safe "
        "states only."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        study = Study(ctx.quick)
        examples: tuple[Example, ...] = (
            SlipperyCliffWalk(slip=0.01),
            DelayedRiskChain(10, 0.01),
            RiverCrossing(slip=0.2),
        )
        rows: list[tuple[str, ...]] = []
        wins: dict[int, int] = {2: 0, 3: 0}
        curves: dict[str, tuple[ThresholdSweep, ThresholdSweep]] = {}
        for example in examples:
            inst: ExampleInstance = example.build()
            truth = Truth.of(inst)
            model = DiscountedReturnModel.indicator(inst.mdp, study.gamma)
            steps: int = CertifiedEntropicDetector(study.gamma).horizon(model)
            for size in (2, 3):
                agg: StateAggregation = (
                    StateAggregation.tiles(inst.layout, inst.mdp.n_states, size)
                    if inst.layout is not None
                    else StateAggregation.consecutive(inst.mdp.n_states, size)
                )
                q_s: FloatArray = AggregatedRiskNeutral(model, agg).solve()
                q_e: FloatArray = AggregatedLadder(model, agg, steps).solve(q_s)
                mask: BoolArray = truth.safe_pairs
                sweep_s = ThresholdSweep(q_s[mask], truth.nonviable[mask])
                sweep_e = ThresholdSweep(q_e[mask], truth.nonviable[mask])
                area_s, area_e = sweep_s.area(), sweep_e.area()
                wins[size] += int(area_e > area_s)
                if size == 2:
                    curves[inst.name] = (sweep_s, sweep_e)
                rows.append(
                    (
                        inst.name,
                        str(size),
                        str(agg.n_blocks),
                        f"{area_s:.3f}",
                        f"{area_e:.3f}",
                        "E"
                        if area_e > area_s
                        else ("tie" if area_e == area_s else "S"),
                    )
                )
        verdict: str = (
            "confirmed"
            if all(w >= 2 for w in wins.values())
            else ("refuted" if all(w < 2 for w in wins.values()) else "mixed")
        )
        out.check(
            "H3b: E's area beats S's on >= 2 of 3 environments at both block sizes",
            verdict == "confirmed",
            f"wins for E: block 2: {wins[2]}/3, block 3: {wins[3]}/3 ({verdict})",
        )
        out.table(
            "Area under the detection / false-alarm curve (1 = perfect ranking, 0.5 = chance)",
            ("environment", "block size", "blocks", "S area", "E area", "better"),
            rows,
        )
        fig, axes = FigureStyle.panels(len(curves), width=4.6)
        for ax, (name, (s, e)) in zip(axes, curves.items(), strict=True):
            for sweep, label, color in (
                (s, "S", FigureStyle.SERIES[0]),
                (e, "E", FigureStyle.SERIES[1]),
            ):
                fa, det = sweep.curve()
                ax.plot(
                    fa, det, color=color, label=f"{label} (area {sweep.area():.3f})"
                )
            ax.plot([0, 1], [0, 1], color=FigureStyle.MUTED, linestyle=":")
            ax.set(
                xlabel="false-alarm rate",
                ylabel="detection rate",
                title=textwrap.fill(f"{name}, blocks of 2", 26),
            )
            ax.legend(loc="lower right")
        out.figure(
            fig,
            "aggregation",
            "Detection against false alarms as the threshold moves, with values averaged "
            "over blocks of states. Higher and further left is better.",
        )
        FigureStyle.close(fig)


class ResearchCatalog:
    ALL: ClassVar[tuple[type[Experiment], ...]] = (
        R1ExactModel,
        R2EstimatedModel,
        R3aBoundedNoise,
        R3bAggregation,
    )
