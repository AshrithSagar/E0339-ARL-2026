"""E14-E16: the reference scripts against the package, Part I's zero set, the river."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, override

import numpy as np

from viability.core.schedules import BetaLadder
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.crosscheck.classify import ClassificationScore, ThreeWayClassifier
from viability.crosscheck.integrator import (
    DoubleIntegratorSystem,
    IntegerIntegratorExample,
)
from viability.crosscheck.river import RiverCrossing
from viability.crosscheck.schedules import InverseRationalSchedule
from viability.examples import ExampleInstance, GridLayout, RiskyShortcutToy
from viability.experiments.fmt import Fmt
from viability.experiments.framework import Experiment, ResultBuilder, RunContext
from viability.experiments.part1_claims import PartOneCase
from viability.experiments.style import FigureStyle, MapPainter
from viability.experiments.workloads import Reference, Workloads
from viability.part1 import (
    CertifiedFlagRule,
    DetectionResult,
    DiscountedReturnModel,
    NonViabilityDetector,
    SignFlagRule,
)
from viability.part2 import (
    ExactSoftminValue,
    IterationObserver,
    SoftminIteration,
    SoftminOperator,
    SoftminResult,
    SoftminValue,
)


class Scenarios:
    """The instances the reference scripts use."""

    @staticmethod
    def integrator(dt: float = 0.5, slip: float = 0.0) -> IntegerIntegratorExample:
        return IntegerIntegratorExample(DoubleIntegratorSystem(dt=dt), slip)

    @staticmethod
    def river(slip: float = 0.0) -> RiverCrossing:
        return RiverCrossing(slip=slip)


@dataclass(frozen=True, slots=True)
class ReferenceSetup:
    """The settings of reference/entropic_viability_test.py and reference/softmin.py."""

    gamma: float = 0.9
    schedule: InverseRationalSchedule = field(
        default_factory=lambda: InverseRationalSchedule(4.0)
    )
    beta0: float = 1.0
    beta_target: float = 200.0
    classifier: ThreeWayClassifier = field(default_factory=ThreeWayClassifier)

    def ladder(self) -> BetaLadder:
        return BetaLadder(self.schedule, self.beta0, self.beta_target)

    def iterate(
        self, instance: ExampleInstance, observer: IterationObserver | None = None
    ) -> SoftminResult:
        operator = SoftminOperator(instance.mdp, self.gamma, self.schedule)
        return SoftminIteration(operator, self.ladder()).run_v(observer=observer)

    def ceiling(self, beta: float) -> float:
        """Heuristic top of V*(beta): g(s) - s ~ c/s, so c plays the role of c^2 in E08."""
        return (
            beta * np.log(1.0 / self.gamma) / (2.0 * self.schedule.scale)
            - np.log(1.0 / (1.0 - self.gamma)) / beta
        )


@dataclass(frozen=True, slots=True)
class PartOneRun:
    """One run of entropic_viability_test.py and what it printed."""

    dt: float
    slip: float
    iters: int
    viable_states: int
    nonviable_pairs: int
    last_flag: int
    flagged_at: tuple[tuple[int, int], ...]  # (k, pairs flagged by step k)


class ReferenceOutputs:
    """Printed by the scripts in reference/, run unchanged on 2026-11-19.

    entropic_viability_test.py with default flags, with --slip 0.2 --iters 300, and
    with --dt 1.0; softmin.py with default flags (gamma 0.9, dt 0.5, c 4, tol 0.25).
    """

    PART_ONE: ClassVar[tuple[PartOneRun, ...]] = (
        PartOneRun(
            0.5,
            0.0,
            150,
            505,
            1248,
            31,
            ((0, 0), (5, 19), (10, 447), (20, 1048), (30, 1246), (50, 1248)),
        ),
        PartOneRun(
            0.5,
            0.2,
            300,
            505,
            1324,
            31,
            ((0, 0), (5, 19), (10, 476), (20, 1111), (30, 1321), (50, 1324)),
        ),
        PartOneRun(
            1.0,
            0.0,
            150,
            536,
            1191,
            27,
            ((0, 0), (5, 0), (10, 165), (20, 1058), (30, 1191), (50, 1191)),
        ),
    )
    ITERATIONS: ClassVar[int] = 4999
    SCORE: ClassVar[ClassificationScore] = ClassificationScore(
        safe=505,
        gray=0,
        unsafe=146,
        safe_but_not_viable=0,
        unsafe_but_viable=0,
        gray_viable=0,
    )
    MAX_ERROR: ClassVar[float] = 26.719  # printed with 3 decimals
    MAX_ERROR_NEAR: ClassVar[float] = 0.046  # states with |V*_inf| <= 2
    WORST_STATE: ClassVar[tuple[float, float]] = (0.0, -10.0)  # (p, v)
    WORST_VALUE: ClassVar[float] = 2.781


class ErrorTrace(IterationObserver):
    """Every `every` levels: max |V_k - V*_inf| over all states and near the boundary."""

    def __init__(self, limit: FloatArray, near: BoolArray, every: int = 10) -> None:
        self.limit: FloatArray = limit
        self.near: BoolArray = near
        self.every: int = every
        self.betas: list[float] = []
        self.all_states: list[float] = []
        self.near_boundary: list[float] = []

    @override
    def on_level(self, step: int, beta: float, value: FloatArray) -> None:
        if step % self.every:
            return
        err: FloatArray = np.abs(value - self.limit)
        self.betas.append(beta)
        self.all_states.append(float(err.max()))
        self.near_boundary.append(float(err[self.near].max()))


class CheckpointKeeper(IterationObserver):
    """Keeps V_k at chosen steps."""

    def __init__(self, steps: set[int]) -> None:
        self.steps: set[int] = steps
        self.kept: dict[int, tuple[float, FloatArray]] = {}

    @override
    def on_level(self, step: int, beta: float, value: FloatArray) -> None:
        if step in self.steps:
            self.kept[step] = (beta, value.copy())


class ObserverPair(IterationObserver):
    def __init__(self, first: IterationObserver, second: IterationObserver) -> None:
        self.first: IterationObserver = first
        self.second: IterationObserver = second

    @override
    def on_level(self, step: int, beta: float, value: FloatArray) -> None:
        self.first.on_level(step, beta, value)
        self.second.on_level(step, beta, value)


class StateCodes:
    """Integer codes for the map palettes."""

    @staticmethod
    def truth(mdp_margin: FloatArray, viable: BoolArray) -> IntArray:
        """0 unsafe, 1 safe but not viable, 2 viable (FigureStyle.partition)."""
        return np.where(mdp_margin < 0.0, 0, np.where(viable, 2, 1)).astype(np.intp)

    @staticmethod
    def detection(mdp_margin: FloatArray, found: DetectionResult) -> IntArray:
        """0 unsafe, 1 every action flagged, 2 some action unflagged."""
        all_flagged: BoolArray = found.flagged().all(axis=0)
        return np.where(mdp_margin < 0.0, 0, np.where(all_flagged, 1, 2)).astype(
            np.intp
        )


class E14CrossCheck(Experiment):
    key: ClassVar[str] = "E14"
    title: ClassVar[str] = "Cross-check against the reference scripts"
    claim: ClassVar[str] = (
        "Two independent implementations of Prop 7 and Theorem 5A agree on the same "
        "model; and the large error in softmin.py's convergence plot is relaxation bias "
        "(V*(beta) far from V*_inf), not iteration error (V_k far from V*(beta))."
    )
    setup: ClassVar[str] = (
        "The double integrator of the reference scripts: integer grid p in 0..30, v in -10..10, a in "
        "-3..3, barycentric splitting, unsafe p = 30. Part I with the 0/-1 margin and "
        "gamma = 0.9; Part II with margin 29.5 - p (-20 at the wall), gamma = 0.9, "
        "g(s) = s + 4s/(1+s^2), beta from 1 to 200, V_0 = l, tol = eps = 0.25. The scripts' "
        "printed numbers are the expected values."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        cfg = ReferenceSetup()
        self._part_one(out, cfg)
        self._part_two(out, cfg)

    def _part_one(self, out: ResultBuilder, cfg: ReferenceSetup) -> None:
        rows: list[tuple[str, ...]] = []
        agree: bool = True
        for run in ReferenceOutputs.PART_ONE:
            inst: ExampleInstance = Scenarios.integrator(run.dt, run.slip).build()
            reference = Reference.of(inst)
            nonviable: BoolArray = ~reference.result.viable_pairs()
            model = DiscountedReturnModel.indicator(inst.mdp, cfg.gamma)
            found: DetectionResult = NonViabilityDetector(model, run.iters).run()
            flagged: BoolArray = found.flagged()
            ours_counts: tuple[tuple[int, int], ...] = tuple(
                (k, int(found.flag_counts[k])) for k, _ in run.flagged_at
            )
            ours: tuple[int, int, int] = (
                int(reference.viable.sum()),
                int(nonviable.sum()),
                int(found.first_flag[flagged].max()),
            )
            exact: bool = bool(np.array_equal(flagged, nonviable))
            same: bool = (
                ours == (run.viable_states, run.nonviable_pairs, run.last_flag)
                and ours_counts == run.flagged_at
                and exact
            )
            agree &= same
            rows.append(
                (
                    f"dt {run.dt:g}, slip {run.slip:g}",
                    f"{run.viable_states} / {ours[0]}",
                    f"{run.nonviable_pairs} / {ours[1]}",
                    f"{run.last_flag} / {ours[2]}",
                    " ".join(str(c) for _, c in run.flagged_at)
                    + " / "
                    + " ".join(str(c) for _, c in ours_counts),
                    "yes" if same else "NO",
                )
            )
        out.check(
            "Part I: every number printed by entropic_viability_test.py is reproduced",
            agree,
            "viable states, non-viable pairs, last flag step and the flag counts at "
            "k = 0, 5, 10, 20, 30, 50, in three settings; flags equal the exact non-viable pairs",
        )
        out.table(
            "Part I: reference script / package (gamma 0.9, margin 0 / -1, c_gamma = 10.125)",
            (
                "setting",
                "viable states",
                "non-viable pairs",
                "last flag k",
                "flagged by k = 0, 5, 10, 20, 30, 50",
                "same",
            ),
            rows,
        )

    def _part_two(self, out: ResultBuilder, cfg: ReferenceSetup) -> None:
        inst: ExampleInstance = Scenarios.integrator().build()
        layout: GridLayout | None = inst.layout
        assert layout is not None
        reference = Reference.of(inst)
        limit: FloatArray = reference.result.value
        near: BoolArray = np.abs(limit) <= 2.0
        n_levels: int = cfg.ladder().levels().size
        steps: set[int] = {
            int(s) for s in np.unique(np.geomspace(1, n_levels, 6).astype(int))
        }
        trace = ErrorTrace(limit, near)
        keeper = CheckpointKeeper(steps)
        result: SoftminResult = cfg.iterate(inst, ObserverPair(trace, keeper))
        value: FloatArray = result.value
        err: FloatArray = np.abs(value - limit)
        worst: int = int(np.argmax(err))
        worst_state: tuple[float, float] = (
            float(layout.x_values[worst // layout.y_values.size]),
            float(layout.y_values[worst % layout.y_values.size]),
        )
        score: ClassificationScore = cfg.classifier.score(value, reference.viable)
        reproduced: bool = (
            result.iterations == ReferenceOutputs.ITERATIONS
            and score == ReferenceOutputs.SCORE
            and round(float(err.max()), 3) == ReferenceOutputs.MAX_ERROR
            and round(float(err[near].max()), 3) == ReferenceOutputs.MAX_ERROR_NEAR
            and worst_state == ReferenceOutputs.WORST_STATE
            and round(float(value[worst]), 3) == ReferenceOutputs.WORST_VALUE
        )
        out.check(
            "Part II: softmin.py's classification and errors are reproduced",
            reproduced,
            f"{result.iterations} levels; safe/gray/unsafe {score.safe}/{score.gray}/"
            f"{score.unsafe}; max error {Fmt.num(float(err.max()), 5)} (near the boundary "
            f"{Fmt.num(float(err[near].max()))}); worst state (p, v) = {worst_state}, "
            f"V_K = {Fmt.num(float(value[worst]), 4)}",
        )
        solver = ExactSoftminValue(inst.mdp, cfg.gamma, cfg.schedule)
        start_err: float = float(
            np.max(np.abs(inst.mdp.margin - solver.solve(cfg.beta0).value))
        )
        rows: list[tuple[str, ...]] = []
        bound_ok: bool = True
        marks: list[tuple[float, float, float]] = []
        last: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        for step in sorted(keeper.kept):
            beta, v_k = keeper.kept[step]
            exact: SoftminValue = solver.solve(beta)
            iteration: float = float(np.max(np.abs(v_k - exact.value)))
            bias: float = float(np.max(np.abs(exact.value - limit)))
            bound: float = cfg.beta0 * start_err / beta
            bound_ok &= iteration <= bound + float(np.max(exact.width)) + 1e-9
            marks.append((beta, iteration, bound))
            top: float = float(exact.value.max())
            last = (beta, iteration, bias, top)
            rows.append(
                (
                    str(step),
                    Fmt.num(beta),
                    Fmt.num(iteration),
                    Fmt.num(bound),
                    Fmt.num(bias),
                    Fmt.num(float(np.max(np.abs(v_k - limit)))),
                    Fmt.num(top),
                )
            )
        out.check(
            "Theorem 5A holds with g(s) = s + 4s/(1+s^2)",
            bound_ok,
            "||V_k - V*(beta_k)|| <= (beta_0/beta_k) ||V_0 - V*(beta_0)|| at every checkpoint",
        )
        beta_end, iteration_end, bias_end, top_end = last
        out.check(
            "The error at beta = 200 is relaxation bias, not iteration error",
            iteration_end < 0.01 * bias_end,
            f"||V_K - V*(beta_K)|| = {Fmt.num(iteration_end)} vs "
            f"||V*(beta_K) - V*_inf|| = {Fmt.num(bias_end)}",
        )
        ceiling: float = cfg.ceiling(beta_end)
        out.check(
            "The ceiling heuristic predicts max V*(beta) for this schedule too",
            abs(top_end - ceiling) <= 0.05 * ceiling,
            f"max V*({Fmt.num(beta_end)}) = {Fmt.num(top_end, 4)}, heuristic "
            f"beta ln(1/gamma)/(2c) - ln(1/(1-gamma))/beta = {Fmt.num(ceiling, 4)}",
        )
        out.table(
            "Splitting the error: iteration (Theorem 5A) vs relaxation bias (Theorem 3A)",
            (
                "k",
                "beta_k",
                "||V_k - V*(beta_k)||",
                "5A bound",
                "||V*(beta_k) - V*_inf||",
                "||V_k - V*_inf||",
                "max V*(beta_k)",
            ),
            rows,
        )
        out.note(
            f"softmin.py's 'all states' error stays near 27 because V*(beta) itself "
            f"cannot exceed about {Fmt.num(ceiling)} at beta = {Fmt.num(beta_end)} (E08's "
            "ceiling); the iterate tracks V*(beta_k) as Theorem 5A says. Near the boundary "
            "the bias is small, which is why the classification is right."
        )
        self._figure(out, inst, layout, reference, value, result, trace, marks, cfg)

    def _figure(
        self,
        out: ResultBuilder,
        inst: ExampleInstance,
        layout: GridLayout,
        reference: Reference,
        value: FloatArray,
        result: SoftminResult,
        trace: ErrorTrace,
        marks: list[tuple[float, float, float]],
        cfg: ReferenceSetup,
    ) -> None:
        limit: FloatArray = reference.result.value
        viable: BoolArray = reference.viable
        fig, axes = FigureStyle.grid(1, 4, width=4.4)
        MapPainter.values(fig, axes[0], layout, limit, "V*_inf (clipped to +-3)", 3.0)
        MapPainter.values(
            fig,
            axes[1],
            layout,
            value,
            f"V_K, K = {result.iterations}, beta = {Fmt.num(result.final_beta)}",
            3.0,
        )
        MapPainter.categories(
            axes[2],
            layout,
            cfg.classifier.labels(value),
            FigureStyle.verdicts(),
            f"classification ({cfg.classifier.label()})",
            -1,
        )
        for ax in axes[:3]:
            MapPainter.boundary(ax, layout, viable)
        ax = axes[3]
        ax.loglog(trace.betas, trace.all_states, label="|V_k - V*_inf|, all states")
        ax.loglog(
            trace.betas, trace.near_boundary, label="|V_k - V*_inf|, |V*_inf| <= 2"
        )
        mark: FloatArray = np.asarray(marks)
        ax.loglog(
            mark[:, 0],
            mark[:, 1],
            marker="o",
            linestyle="none",
            label="|V_k - V*(beta_k)| (exact)",
        )
        ax.loglog(
            mark[:, 0],
            mark[:, 2],
            color=FigureStyle.MUTED,
            linestyle=":",
            label="Theorem 5A bound",
        )
        ax.set(xlabel="beta_k", ylabel="max error", title="where the error comes from")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        out.figure(
            fig,
            "crosscheck",
            f"{inst.name}, the reference settings. Black line: exact viability boundary. "
            "Right: the error against V*_inf stays large on far-safe states while the "
            "iterate is close to V*(beta_k) throughout.",
        )
        FigureStyle.close(fig)


class E15ZeroSet(Experiment):
    key: ClassVar[str] = "E15"
    title: ClassVar[str] = "What the entropic ladder adds to Part I"
    claim: ClassVar[str] = (
        "Derived here, not in the PDF: under Assumption 1, Q*_P(x,a) = 0 on viable pairs "
        "and Q*_P(x,a) <= -delta (gamma p)^(N+1) < 0 on non-viable ones (from the proof of "
        "Prop 4), while |W| >= delta gamma^(N+1). So the sign of Q*_P already decides "
        "viability; the ladder removes the factor p^(N+1), i.e. the dependence on how "
        "likely failure is. Also: Q*_D(lam; s l) = s Q*_D(s lam; l), so the margin's scale "
        "acts as the ladder's starting level."
    )
    setup: ClassVar[str] = (
        "(a) Q*_P's zero set against the exact viable pairs; the sign rule Q_k < -tau with "
        "tau = 0 and tau = 1e-12. (b) The risky-shortcut toy with failure probability q "
        "from 0.1 to 1e-12. (c) Prop 7 on the integrator and the car wall with margins "
        "0/-s for s = 1, 20, 400, and min(l, 0). gamma = 0.95 unless stated."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        self._zero_set(ctx, out, loads)
        self._rare_failures(out, loads)
        self._margin_scale(ctx, out, loads)

    def _zero_set(self, ctx: RunContext, out: ResultBuilder, loads: Workloads) -> None:
        instances: list[ExampleInstance] = [
            loads.gridworld().build(),
            *[r.build() for r in loads.random_mdps()[:5]],
            loads.car_wall(n=41 if ctx.quick else 61).build(),
            Scenarios.integrator(slip=0.2).build(),
            Scenarios.river(slip=0.2).build(),
        ]
        rows: list[tuple[str, ...]] = []
        tau: float = 1e-12
        zero_ok = rounding_ok = no_false_ok = misses_explained = certified_ok = True
        spurious_total: int = 0
        for inst in instances:
            case: PartOneCase = PartOneCase.of(inst, loads.gamma)
            nonviable: BoolArray = case.nonviable
            viable: BoolArray = ~nonviable
            q_p: FloatArray = case.risk_neutral
            zero_ok &= bool(np.array_equal(q_p < 0.0, nonviable))
            naive: DetectionResult = NonViabilityDetector(
                case.model, 60, SignFlagRule()
            ).run()
            spurious: int = int(np.sum(naive.flagged() & viable))
            spurious_total += spurious
            residue: float = (
                float(np.max(np.abs(naive.q[viable]))) if viable.any() else 0.0
            )
            rounding_ok &= residue <= 1e-14
            tolerant: DetectionResult = NonViabilityDetector(
                case.model, 0, SignFlagRule(tau)
            ).run()
            false_flags: int = int(np.sum(tolerant.flagged() & viable))
            missed: int = int(np.sum(nonviable & ~tolerant.flagged()))
            no_false_ok &= false_flags == 0
            gap_p: float = (
                float(-q_p[nonviable].max()) if nonviable.any() else float("nan")
            )
            misses_explained &= (missed > 0) == (nonviable.any() and gap_p <= tau)
            certified: DetectionResult = NonViabilityDetector(
                case.model, case.horizon(3000)
            ).run()
            exact: bool = bool(np.array_equal(certified.flagged(), nonviable))
            certified_ok &= exact
            gap_w: float = (
                float(-case.robust[nonviable].max())
                if nonviable.any()
                else float("nan")
            )
            rows.append(
                (
                    case.name,
                    Fmt.num(
                        float(np.max(np.abs(q_p[viable]))) if viable.any() else 0.0
                    ),
                    Fmt.num(gap_p),
                    Fmt.num(gap_w),
                    str(spurious),
                    Fmt.num(residue),
                    str(false_flags),
                    str(missed),
                    "yes" if exact else "NO",
                )
            )
        out.check(
            "Q*_P < 0 exactly on the non-viable pairs (and = 0 on viable ones)",
            zero_ok,
            f"{len(instances)} instances, including stochastic and grid-based ones",
        )
        out.check(
            "The sign rule's false flags are floating-point rounding",
            rounding_ok and spurious_total > 0,
            f"{spurious_total} spurious flags with tau = 0, while |Q_60| <= 1e-14 on every "
            "viable pair",
        )
        out.check(
            f"With tau = {tau:g} the sign rule at k = 0 makes no false flags",
            no_false_ok,
            "every instance",
        )
        out.check(
            f"It misses pairs exactly on the instances where min |Q*_P| <= tau = {tau:g}",
            misses_explained,
            "rare-failure pairs: their risk-neutral value is below the tolerance",
        )
        out.check(
            "Prop 7's certified rule is exact on every instance, including those",
            certified_ok,
            "run until the smallest |W| could be flagged (as in E05)",
        )
        out.table(
            "Part I's zero set (gamma = 0.95)",
            (
                "instance",
                "max |Q*_P| on viable pairs",
                "min |Q*_P| on non-viable",
                "min |W| on non-viable",
                "tau = 0: spurious flags",
                "max |Q_60| on viable pairs",
                "tau = 1e-12 at k = 0: false",
                "missed",
                "Prop 7 exact",
            ),
            rows,
        )

    def _rare_failures(self, out: ResultBuilder, loads: Workloads) -> None:
        gamma: float = loads.gamma
        qs: FloatArray = np.array([1e-1, 1e-3, 1e-6, 1e-9, 1e-12])
        rows: list[tuple[str, ...]] = []
        closed_ok = flags_ok = True
        gaps_p: list[float] = []
        gaps_w: list[float] = []
        for q in qs:
            toy = RiskyShortcutToy(float(q))
            case: PartOneCase = PartOneCase.of(toy.build(), gamma)
            q_p: float = float(case.risk_neutral[1, 0])
            w: float = float(case.robust[1, 0])
            closed_ok &= bool(
                np.isclose(q_p, toy.risk_neutral(gamma), rtol=1e-9, atol=0.0)
                and np.isclose(w, toy.ess_inf(gamma), rtol=1e-9)
            )
            found: DetectionResult = NonViabilityDetector(case.model, 400).run()
            k: int = int(found.first_flag[1, 0])
            flags_ok &= k >= 0 and int(found.first_flag[0, 0]) < 0
            gaps_p.append(-q_p)
            gaps_w.append(-w)
            rows.append(
                (
                    f"{q:g}",
                    Fmt.num(q_p),
                    Fmt.num(w),
                    str(k),
                    "yes" if -q_p > 1e-9 else "no",
                )
            )
        out.check(
            "Rare failures: |Q*_P| = q gamma/(1-gamma) shrinks with q, W = -gamma/(1-gamma) does not",
            closed_ok,
            "solver values against the closed forms, q from 0.1 to 1e-12",
        )
        out.check(
            "Prop 7 flags the risky action for every q, and never the safe one",
            flags_ok,
            "certified rule, 400 steps",
        )
        out.table(
            "Risky shortcut: how much evidence each value carries (pair (0, risky))",
            (
                "q",
                "Q*_P",
                "W = lim Q*_D",
                "certified flag at k",
                "|Q*_P| > 1e-9 (survives a value error of 1e-9)",
            ),
            rows,
        )
        fig, (ax,) = FigureStyle.panels()
        ax.loglog(qs, gaps_p, marker="o", label="|Q*_P| (risk neutral)")
        ax.loglog(qs, gaps_w, marker="o", label="|W| (limit of the entropic value)")
        ax.set(
            xlabel="failure probability q of the risky action",
            ylabel="distance from 0 (evidence of non-viability)",
            title="Risky shortcut: the ladder removes the dependence on q",
        )
        ax.legend()
        out.figure(
            fig,
            "evidence",
            "Both values are negative exactly on the non-viable pair, but |Q*_P| is "
            "proportional to the failure probability while |W| is not. With values known "
            "only up to an error, only the entropic side keeps its sign.",
        )
        FigureStyle.close(fig)

    def _margin_scale(
        self, ctx: RunContext, out: ResultBuilder, loads: Workloads
    ) -> None:
        cases: tuple[tuple[ExampleInstance, float], ...] = (
            (Scenarios.integrator().build(), 0.9),
            (loads.car_wall(n=41 if ctx.quick else 61).build(), loads.gamma),
        )
        rows: list[tuple[str, ...]] = []
        exact_ok = order_ok = True
        for inst, gamma in cases:
            nonviable: BoolArray = ~Reference.of(inst).result.viable_pairs()
            models: dict[str, DiscountedReturnModel] = {
                f"0 / -{s:g}": DiscountedReturnModel.indicator(inst.mdp, gamma, s)
                for s in (1.0, 20.0, 400.0)
            }
            models["min(l, 0)"] = DiscountedReturnModel.from_safety_margin(
                inst.mdp, gamma
            )
            finished: list[int] = []
            for label, model in models.items():
                found: DetectionResult = NonViabilityDetector(
                    model, min(model.max_lambda_exponent, 3000), CertifiedFlagRule()
                ).run()
                exact: bool = bool(np.array_equal(found.flagged(), nonviable))
                exact_ok &= exact
                done: int = int(found.first_flag[nonviable].max())
                if label != "min(l, 0)":
                    finished.append(done)
                rows.append(
                    (
                        inst.name,
                        f"{gamma:g}",
                        label,
                        Fmt.num(model.c_gamma),
                        str(done),
                        Fmt.num(np.log(model.span) / -np.log(gamma)),
                        "yes" if exact else "NO",
                    )
                )
            order_ok &= finished == sorted(finished)
        out.check(
            "Prop 7 is exact for every margin scale; a larger scale only delays it",
            exact_ok and order_ok,
            "flags equal the non-viable pairs in every row; completion step increases with s",
        )
        out.table(
            "Margin scale = starting risk level",
            (
                "instance",
                "gamma",
                "margin on U",
                "c_gamma",
                "last flag k",
                "ln(span)/ln(1/gamma)",
                "exact",
            ),
            rows,
        )
        out.note(
            "Scaling the margin by s delays the last flag by about ln(s)/ln(1/gamma) steps "
            "(compare the last two columns within an instance). The earlier car-wall runs "
            "used min(l, 0), whose span is the most negative margin; the 0/-1 margin of "
            "entropic_viability_test.py is the cheapest choice and loses nothing, because Part I only "
            "uses the sign of l."
        )


class E16River(Experiment):
    key: ClassVar[str] = "E16"
    title: ClassVar[str] = "River crossing: both parts on one picture"
    claim: ClassVar[str] = (
        "Viability is almost-sure, so it depends on which outcomes are possible and not "
        "on their probabilities. Part I recovers the kernel exactly, and Part II's "
        "classification at beta = 200 should match it."
    )
    setup: ClassVar[str] = (
        "RiverCrossing (rebuilt from a figure whose code is not in reference/): "
        "current 2 cells/step except near the banks, steering +-1, rock and waterfall. "
        "Reference settings: gamma 0.9, g(s) = s + 4s/(1+s^2), beta 1 to 200, tol = "
        "eps = 0.25. Part I uses the 0/-1 margin, 300 steps."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        cfg = ReferenceSetup()
        slips: tuple[float, ...] = (0.0, 0.01, 0.2, 0.5)
        kernels: dict[float, BoolArray] = {}
        rows: list[tuple[str, ...]] = []
        part_one_ok: bool = True
        pictures: (
            tuple[ExampleInstance, Reference, DetectionResult, FloatArray] | None
        ) = None
        dangerous: int = 0
        for slip in slips:
            inst: ExampleInstance = Scenarios.river(slip).build()
            reference = Reference.of(inst)
            kernels[slip] = reference.viable
            if slip not in (0.0, 0.2):
                rows.append(
                    (f"{slip:g}", str(int(reference.viable.sum())), "", "", "", "", "")
                )
                continue
            model = DiscountedReturnModel.indicator(inst.mdp, cfg.gamma)
            found: DetectionResult = NonViabilityDetector(model, 300).run()
            nonviable: BoolArray = ~reference.result.viable_pairs()
            exact: bool = bool(np.array_equal(found.flagged(), nonviable))
            part_one_ok &= exact
            value: FloatArray = cfg.iterate(inst).value
            score: ClassificationScore = cfg.classifier.score(value, reference.viable)
            dangerous += score.safe_but_not_viable
            sign_errors: int = int(np.sum((value >= 0.0) != reference.viable))
            rows.append(
                (
                    f"{slip:g}",
                    str(int(reference.viable.sum())),
                    (
                        f"{'exact' if exact else 'WRONG'}, last flag k = "
                        f"{int(found.first_flag[nonviable].max())}"
                    ),
                    f"{score.safe}/{score.gray}/{score.unsafe}",
                    f"{score.safe_but_not_viable} / {score.unsafe_but_viable}",
                    f"{score.gray_viable} / {score.gray_not_viable}",
                    str(sign_errors),
                )
            )
            if slip == 0.0:
                pictures = (inst, reference, found, value)
        positive: list[BoolArray] = [kernels[s] for s in slips if s > 0.0]
        out.check(
            "Every positive slip gives the same kernel, different from slip 0",
            all(np.array_equal(positive[0], k) for k in positive)
            and not np.array_equal(positive[0], kernels[0.0]),
            "slips 0.01, 0.2, 0.5: "
            + ", ".join(str(int(k.sum())) for k in positive)
            + f" viable states; slip 0: {int(kernels[0.0].sum())}",
        )
        out.check(
            "Part I (Prop 7) flags exactly the non-viable pairs",
            part_one_ok,
            "slip 0 and slip 0.2",
        )
        out.check(
            "Part II at beta = 200 calls no non-viable state safe",
            dangerous == 0,
            f"{dangerous} states called safe that are not viable",
        )
        out.table(
            "River crossing",
            (
                "slip",
                "viable states",
                "Part I",
                "Part II safe/gray/unsafe",
                "safe but not viable / unsafe but viable",
                "gray: viable / not",
                "sign errors of V_K",
            ),
            rows,
        )
        out.note(
            "With any slip the current can win every step with positive probability, so "
            "almost-sure viability treats slip 0.01 like slip 0.5: only the calm bands stay "
            "viable. A 'mostly safe' notion would need a different relaxation."
        )
        if pictures is not None:
            self._figure(out, cfg, *pictures)

    def _figure(
        self,
        out: ResultBuilder,
        cfg: ReferenceSetup,
        inst: ExampleInstance,
        reference: Reference,
        found: DetectionResult,
        value: FloatArray,
    ) -> None:
        layout: GridLayout | None = inst.layout
        assert layout is not None
        margin: FloatArray = inst.mdp.margin
        viable: BoolArray = reference.viable
        fig, axes = FigureStyle.grid(2, 2, width=5.6, height=3.6)
        MapPainter.categories(
            axes[0],
            layout,
            StateCodes.truth(margin, viable),
            FigureStyle.partition(),
            "ground truth",
            0,
        )
        MapPainter.categories(
            axes[1],
            layout,
            StateCodes.detection(margin, found),
            FigureStyle.flags(),
            f"Part I: flags after k = {found.iterations}",
            0,
        )
        MapPainter.values(
            fig,
            axes[2],
            layout,
            value,
            "Part II: V_K at beta = 200 (clipped to +-3)",
            3.0,
        )
        MapPainter.categories(
            axes[3],
            layout,
            cfg.classifier.labels(value),
            FigureStyle.verdicts(),
            f"Part II: {cfg.classifier.label()}",
            -1,
        )
        for ax in axes[1:]:
            MapPainter.boundary(ax, layout, viable)
        fig.tight_layout()
        out.figure(
            fig,
            "river",
            f"{inst.name}. Black line: exact viability boundary. Part I and Part II both "
            "match the truth; V_K is small only in a band along the boundary.",
        )
        FigureStyle.close(fig)
