"""Experiments on the open questions (Section 9) and on using the results to control."""

from __future__ import annotations

from typing import ClassVar, override

import numpy as np

from viability.core.schedules import BetaLadder
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples import GridExample, LinearLookup, NearestLookup
from viability.experiments.fmt import Fmt
from viability.experiments.framework import Experiment, ResultBuilder, RunContext
from viability.experiments.style import FigureStyle
from viability.experiments.workloads import (
    ContinuousCase,
    Reference,
    SignTracker,
    Workloads,
)
from viability.part1 import (
    DiscountedReturnModel,
    NonViabilityDetector,
    RiskNeutralQSolver,
    RobustReturnSolver,
)
from viability.part2 import (
    AsyncScheme,
    AsyncSoftminIteration,
    GaussSeidelScheme,
    RandomSubsetScheme,
    SoftminIteration,
    SoftminOperator,
    SynchronousScheme,
)


class E11GridRefinement(Experiment):
    key: ClassVar[str] = "E11"
    title: ClassVar[str] = "Refining the grid (open question 1)"
    claim: ClassVar[str] = (
        "Open question 1: in continuous state spaces, does V_k -> V*_inf uniformly? A precondition "
        "for any such result is that the grid answers converge and that grid viability holds in "
        "the continuous system."
    )
    setup: ClassVar[str] = (
        "Car wall and pendulum on finer and finer grids, both lookups. For each grid: the exact "
        "viable fraction, and rollouts of the exact robust policy (greedy for Q*_inf) in the "
        "continuous system from grid-viable starts, under the true law and a greedy adversary."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sizes: dict[str, tuple[int, ...]] = {
            "car wall": (21, 41) if ctx.quick else (31, 61, 121, 241),
            "pendulum": (21, 41) if ctx.quick else (31, 61, 101, 151),
        }
        starts_n: int = 15 if ctx.quick else 60
        rows: list[tuple[str, ...]] = []
        fig, axes = FigureStyle.panels(2)
        finest_failures: list[str] = []
        for ax, (system_name, ns) in zip(axes, sizes.items(), strict=True):
            for lookup, color in zip(
                (NearestLookup(), LinearLookup()), FigureStyle.SERIES, strict=False
            ):
                fractions: list[float] = []
                for n in ns:
                    example: GridExample = (
                        loads.car_wall(lookup, n)
                        if system_name == "car wall"
                        else loads.pendulum(lookup, n)
                    )
                    case = ContinuousCase.of(example)
                    viable: BoolArray = case.reference.viable
                    n_nodes: int = case.builder.grid.n_nodes
                    fraction: float = float(viable[:n_nodes].mean())
                    fractions.append(fraction)
                    policy = case.policy(
                        case.reference.result.q.argmax(axis=0).astype(np.intp)
                    )
                    starts: FloatArray = case.starts(
                        viable,
                        starts_n,
                        ctx.seed,
                        min_speed=5.0 if system_name == "car wall" else 0.0,
                    )
                    rates: list[float] = [
                        case.simulator(law).failure_rate(policy, starts)
                        for law in case.laws().values()
                    ]
                    rows.append(
                        (
                            system_name,
                            lookup.label(),
                            f"{n}x{n}",
                            Fmt.pct(fraction),
                            str(starts.shape[0]),
                            *[Fmt.pct(r) for r in rates],
                        )
                    )
                    if n == ns[-1]:
                        finest_failures.append(
                            f"{system_name} ({lookup.label()}): "
                            + ", ".join(Fmt.pct(r) for r in rates)
                        )
                ax.plot(ns, fractions, color=color, marker="o", label=lookup.label())
            ax.set(
                xlabel="nodes per axis",
                ylabel="viable fraction of the grid",
                title=system_name,
            )
        axes[0].legend()
        out.figure(
            fig,
            "refinement",
            "Exact viable fraction against grid resolution, for both lookups.",
        )
        FigureStyle.close(fig)
        out.table(
            "Grid refinement and continuous rollouts of the robust policy",
            (
                "system",
                "lookup",
                "grid",
                "viable fraction",
                "rollouts",
                "failures (true law)",
                "failures (greedy adversary)",
            ),
            rows,
        )
        out.note(
            "Failures from grid-viable starts on the finest grids (true law, adversary): "
            + "; ".join(finest_failures)
            + ". Grid viability is a statement about the grid "
            "MDP; failures here measure the discretisation gap, not a flaw in the theorems."
        )


class E12Asynchronous(Experiment):
    key: ClassVar[str] = "E12"
    title: ClassVar[str] = "Asynchronous updates (open question 2)"
    claim: ClassVar[str] = (
        "Open question 2: can an asynchronous dynamic programming algorithm converge? "
        "Theorem 5A assumes every state is updated once per level."
    )
    setup: ClassVar[str] = (
        "The same beta ladder, but each level updates states in 8 Gauss-Seidel blocks (each block "
        "sees the fresher values), or only a random 50% or 10% of states. Sign agreement with "
        "V*_inf and the error where V*_inf < 0 are tracked per level."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched = loads.schedule
        schemes: tuple[AsyncScheme, ...] = (
            SynchronousScheme(),
            GaussSeidelScheme(8),
            RandomSubsetScheme(0.5),
            RandomSubsetScheme(0.1),
        )
        rows: list[tuple[str, ...]] = []
        same_signs: bool = True
        fig, (ax,) = FigureStyle.panels()
        for idx, inst in enumerate(
            (
                loads.car_wall(n=41 if ctx.quick else 81).build(),
                loads.gridworld().build(),
            )
        ):
            reference = Reference.of(inst)
            operator = SoftminOperator(inst.mdp, loads.gamma, sched)
            ladder = BetaLadder(sched, 1.0, loads.beta_target)
            sync_value: FloatArray | None = None
            for scheme, color in zip(schemes, FigureStyle.SERIES, strict=False):
                tracker = SignTracker(reference)
                result = AsyncSoftminIteration(
                    operator, ladder, scheme, seed=ctx.seed
                ).run(observer=tracker)
                if sync_value is None:
                    sync_value = result.value
                diff: float = float(np.max(np.abs(result.value - sync_value)))
                if isinstance(scheme, GaussSeidelScheme):
                    same_signs &= bool(
                        np.array_equal(result.value >= 0.0, sync_value >= 0.0)
                    )
                rows.append(
                    (
                        inst.name,
                        scheme.label(),
                        str(tracker.false_viable[-1]),
                        str(tracker.missed_viable[-1]),
                        Fmt.num(tracker.unsafe_error[-1]),
                        Fmt.num(diff),
                    )
                )
                if idx == 0:
                    ax.semilogx(
                        tracker.steps,
                        np.maximum(np.asarray(tracker.disagreements), 0.5),
                        color=color,
                        label=scheme.label(),
                    )
        ax.set_yscale("log")
        ax.set(
            xlabel="level",
            ylabel="states with the wrong sign (0 drawn at 0.5)",
            title="Car wall: asynchronous schemes",
        )
        ax.legend()
        out.figure(
            fig, "async", "Sign errors per level for each update scheme (car wall)."
        )
        FigureStyle.close(fig)
        out.check(
            "Gauss-Seidel ends with the same signs as the synchronous iteration",
            same_signs,
            "car wall and gridworld",
        )
        out.table(
            "Asynchronous schemes at the final level",
            (
                "instance",
                "scheme",
                "false viable",
                "missed viable",
                "max error where V*_inf < 0",
                "max |V - V_sync|",
            ),
            rows,
        )


class E13Controllers(Experiment):
    key: ClassVar[str] = "E13"
    title: ClassVar[str] = (
        "Using the values to control (Approach B and the softmin policy)"
    )
    claim: ClassVar[str] = (
        "Approach B: compute F_inf first (Part I flags), then iterate T_hat = 1(F_inf) T. "
        "Does the resulting policy, or the plain softmin policy, keep the continuous system safe?"
    )
    setup: ClassVar[str] = (
        "Car wall (snap) and pendulum (linear). Policies: robust (greedy for the exact Q*_inf), "
        "softmin (greedy at beta = 200), Approach B (softmin restricted to pairs Part I does not "
        "flag), and risk-neutral (greedy for Q*_P with the Assumption 1 margin). Rollouts in the "
        "continuous system from grid-viable and from safe-but-non-viable starts."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched = loads.schedule
        starts_n: int = 15 if ctx.quick else 80
        rows: list[tuple[str, ...]] = []
        robust_ok: bool = True
        adversary: dict[str, list[str]] = {}
        detection_rows: list[tuple[str, ...]] = []
        examples: tuple[tuple[GridExample, float], ...] = (
            (loads.car_wall(n=41 if ctx.quick else 121), 5.0),
            (loads.pendulum(n=41 if ctx.quick else 101), 0.0),
        )
        for example, min_speed in examples:
            case = ContinuousCase.of(example)
            mdp = case.reference.mdp
            model = DiscountedReturnModel.from_safety_margin(mdp, loads.gamma)
            robust_w: FloatArray = RobustReturnSolver(model).solve()
            nonviable: BoolArray = ~case.reference.result.viable_pairs()
            horizon: int = 400 if ctx.quick else 3000
            if nonviable.any():
                needed = int(
                    np.ceil(
                        np.log(model.c_gamma / (-robust_w[nonviable]).min())
                        / -np.log(loads.gamma)
                    )
                )
                horizon = min(horizon, needed + 50, model.max_lambda_exponent)
            flags = NonViabilityDetector(model, horizon).run()
            missed: int = int(np.sum(nonviable & ~flags.flagged()))
            detection_rows.append(
                (
                    case.name,
                    str(horizon),
                    str(int(flags.flagged().sum())),
                    str(int(nonviable.sum())),
                    str(missed),
                )
            )
            operator = SoftminOperator(mdp, loads.gamma, sched)
            ladder = BetaLadder(sched, 1.0, loads.beta_target)
            policies: dict[str, IntArray] = {
                "robust (V*_inf, first maximiser)": case.reference.result.q.argmax(
                    axis=0
                ).astype(np.intp),
                "softmin": SoftminIteration(operator, ladder).run_q().policy,
                "Approach B": SoftminIteration(operator, ladder, flags.action_set())
                .run_q()
                .policy,
                "risk-neutral": RiskNeutralQSolver(model)
                .solve()
                .argmax(axis=0)
                .astype(np.intp),
            }
            safe: BoolArray = mdp.margin >= 0.0
            groups: dict[str, FloatArray] = {
                "viable": case.starts(
                    case.reference.viable, starts_n, ctx.seed, min_speed
                ),
                "safe, not viable": case.starts(
                    safe & ~case.reference.viable, starts_n, ctx.seed, min_speed
                ),
            }
            for label, table in policies.items():
                policy = case.policy(table)
                for law_name, law in case.laws().items():
                    sim = case.simulator(law)
                    rates: list[float] = [
                        sim.failure_rate(policy, s) for s in groups.values()
                    ]
                    if label == "robust (V*_inf, first maximiser)":
                        robust_ok &= rates[0] == 0.0
                    if law_name == "greedy adversary":
                        adversary.setdefault(case.name, []).append(
                            f"{label} {Fmt.pct(rates[0])}"
                        )
                    rows.append(
                        (
                            case.name,
                            label,
                            law_name,
                            *[
                                f"{Fmt.pct(r)} of {g.shape[0]}"
                                for r, g in zip(rates, groups.values(), strict=True)
                            ],
                        )
                    )
        out.table(
            "Part I flags used by Approach B",
            ("instance", "steps", "flagged", "non-viable", "missed"),
            detection_rows,
        )
        out.table(
            "Failure rates in the continuous system",
            (
                "system",
                "policy",
                "disturbance",
                "from viable starts",
                "from safe, non-viable starts",
            ),
            rows,
        )
        out.check(
            "The exact robust policy never fails from grid-viable starts",
            robust_ok,
            "both systems, both disturbance laws",
        )
        for name, entries in adversary.items():
            out.note(
                f"{name}, greedy adversary, failures from viable starts: "
                + "; ".join(entries)
                + "."
            )
        out.note(
            "The robust policy takes the first action that attains max Q*_inf; many actions "
            "tie at that value, so the choice among them is arbitrary. Approach B and the "
            "softmin policy break ties by the softmin value instead."
        )
