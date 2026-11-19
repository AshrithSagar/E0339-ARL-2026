"""Experiments for Sections 2-8 (Lemmas 1 and 5, Theorems 1, 2A/2B, 3A, 5A/5B, Corollary 1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np

from viability.core.mdp import ActionSet, FiniteMDP
from viability.core.schedules import BetaLadder, PowerRationalSchedule, SoftminSchedule
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples import AbsorbingToy, ExampleInstance
from viability.experiments.fmt import Fmt
from viability.experiments.framework import Experiment, ResultBuilder, RunContext
from viability.experiments.style import FigureStyle
from viability.experiments.workloads import Reference, SignTracker, Workloads
from viability.part2 import (
    ExactSoftminValue,
    LadderSum,
    MinMarginValue,
    SoftminIteration,
    SoftminOperator,
    SoftminValue,
)


@dataclass(frozen=True, slots=True)
class SignedError:
    """Max |V - V_inf| split by the sign of V_inf (the softmin errs very differently on each side)."""

    unsafe_side: float
    safe_side: float
    agreement: float

    @classmethod
    def of(cls, value: FloatArray, limit: FloatArray) -> SignedError:
        neg: BoolArray = limit < 0.0
        pos: BoolArray = limit > 0.0
        err: FloatArray = np.abs(value - limit)
        return cls(
            unsafe_side=float(err[neg].max()) if neg.any() else 0.0,
            safe_side=float(err[pos].max()) if pos.any() else 0.0,
            agreement=float(np.mean((value >= 0.0) == (limit >= 0.0))),
        )


class E06FixedPolicyLimit(Experiment):
    key: ClassVar[str] = "E06"
    title: ClassVar[str] = "Fixed-policy limit"
    claim: ClassVar[str] = (
        "Lemma 1: -(1/beta) ln sum_k gamma^k exp((beta - f^k(beta)) a) -> 0. "
        "Theorem 1: for every policy, V^pi(beta) -> V^pi(inf) = ess inf min_k l(X_k)."
    )
    setup: ClassVar[str] = (
        "Lemma 1 summed directly. Theorem 1 on the gridworld and the car wall, for the robust "
        "policy (greedy for Q*_inf) and a random stationary policy; V^pi(beta) computed exactly "
        "on the policy's Markov chain, V^pi(inf) by the min-margin recursion on the same chain."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched: SoftminSchedule = loads.schedule
        ladder = LadderSum(loads.gamma, sched)
        betas_l: FloatArray = np.logspace(0, 3, 4 if ctx.quick else 7)
        rows_l: list[tuple[str, ...]] = []
        lemma_ok: bool = True
        for a in (-2.0, -0.5, 0.5, 2.0):
            vals: FloatArray = np.array([ladder.value(float(b), a) for b in betas_l])
            lemma_ok &= abs(float(vals[-1])) < abs(float(vals[0])) + 1e-12
            rows_l.append((Fmt.num(a), *[Fmt.num(float(v)) for v in vals]))
        out.table(
            "Lemma 1 sum",
            ("a", *[f"beta={Fmt.num(float(b))}" for b in betas_l]),
            rows_l,
        )
        out.check(
            "Lemma 1: the sum shrinks towards 0 as beta grows",
            lemma_ok,
            "for a in {-2, -0.5, 0.5, 2}",
        )

        betas: FloatArray = np.array(
            [1.0, 3.0, 10.0, 30.0, 100.0] + ([] if ctx.quick else [300.0])
        )
        instances: list[ExampleInstance] = [
            loads.gridworld().build(),
            loads.car_wall(n=31 if ctx.quick else 61).build(),
        ]
        rng = np.random.default_rng(ctx.seed)
        rows: list[tuple[str, ...]] = []
        fig, axes = FigureStyle.panels(len(instances))
        unsafe_ok: bool = True
        safe_trend: list[str] = []
        for ax, inst in zip(axes, instances, strict=True):
            reference = Reference.of(inst)
            policies: dict[str, IntArray] = {
                "robust": reference.result.q.argmax(axis=0).astype(np.intp),
                "random": rng.integers(0, inst.mdp.n_actions, inst.mdp.n_states).astype(
                    np.intp
                ),
            }
            for (label, policy), color in zip(
                policies.items(), FigureStyle.SERIES, strict=False
            ):
                chain: FiniteMDP = inst.mdp.under_policy(policy)
                limit: FloatArray = MinMarginValue(chain).solve().value
                errs: list[SignedError] = [
                    SignedError.of(
                        ExactSoftminValue(chain, loads.gamma, sched)
                        .solve(float(b))
                        .value,
                        limit,
                    )
                    for b in betas
                ]
                unsafe = np.array([e.unsafe_side for e in errs])
                safe = np.array([e.safe_side for e in errs])
                unsafe_ok &= bool(unsafe[-1] < unsafe[0])
                safe_trend.append(
                    f"{inst.name}, {label}: {Fmt.num(float(safe[0]))} -> {Fmt.num(float(safe[-1]))}"
                )
                rows.append(
                    (
                        inst.name,
                        label,
                        *[
                            f"{Fmt.num(e.unsafe_side)} / {Fmt.num(e.safe_side)}"
                            for e in errs
                        ],
                    )
                )
                if unsafe.max() > 0.0:
                    ax.loglog(
                        betas,
                        unsafe,
                        color=color,
                        marker="o",
                        label=f"{label}: V^pi(inf) < 0",
                    )
                if safe.max() > 0.0:
                    ax.loglog(
                        betas,
                        safe,
                        color=color,
                        linestyle="--",
                        marker="s",
                        label=f"{label}: V^pi(inf) > 0",
                    )
            ax.set(
                xlabel="beta", ylabel="max |V^pi(beta) - V^pi(inf)|", title=inst.name
            )
            ax.legend()
        out.figure(
            fig,
            "fixed_policy",
            "Error of the fixed-policy softmin value, split by the sign of the limit; on the "
            "car wall the two dashed lines coincide "
            "(a series is omitted when the policy has no states on that side).",
        )
        FigureStyle.close(fig)
        out.table(
            "Theorem 1: max error where V^pi(inf) < 0 / where V^pi(inf) > 0",
            ("instance", "policy", *[f"beta={Fmt.num(float(b))}" for b in betas]),
            rows,
        )
        out.check(
            "Theorem 1: the error on states with V^pi(inf) < 0 falls as beta grows",
            unsafe_ok,
            "largest beta vs smallest beta, every instance and policy",
        )
        out.note(
            f"Max error where V^pi(inf) > 0, from beta={Fmt.num(float(betas[0]))} to "
            f"beta={Fmt.num(float(betas[-1]))}: " + "; ".join(safe_trend) + "."
        )


class E07BellmanPartTwo(Experiment):
    key: ClassVar[str] = "E07"
    title: ClassVar[str] = "Bellman equations across levels, and Markov policies"
    claim: ClassVar[str] = (
        "Theorems 2A/2B: V*(beta) = T^beta V*(f(beta)) and Q*(beta) = T^beta_Q Q*(f(beta)). "
        "Corollary 1: a deterministic Markov (possibly nonstationary) policy is optimal."
    )
    setup: ClassVar[str] = (
        "Both sides from the exact solver with certified bounds. For Corollary 1 we test the "
        "simplest candidate, the stationary policy that is greedy at the first level, by "
        "evaluating it exactly on its Markov chain."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched: SoftminSchedule = loads.schedule
        instances: list[ExampleInstance] = [
            loads.gridworld().build(),
            loads.car_wall(n=31 if ctx.quick else 61).build(),
            *[r.build() for r in loads.random_mdps()[:3]],
        ]
        rows: list[tuple[str, ...]] = []
        bellman_ok = q_ok = True
        stationary_gaps: list[float] = []
        for inst in instances:
            mdp: FiniteMDP = inst.mdp
            every: ActionSet = ActionSet.every(mdp)
            operator = SoftminOperator(mdp, loads.gamma, sched)
            solver = ExactSoftminValue(mdp, loads.gamma, sched)
            for beta in (2.0, 20.0, 100.0):
                here: SoftminValue = solver.solve(beta)
                there: SoftminValue = solver.solve(sched.forward(beta))
                residual: float = float(
                    np.max(
                        np.abs(here.value - operator.apply_v(there.value, beta, every))
                    )
                )
                allowed: float = here.width + sched.modulus(beta) * there.width + 1e-9
                bellman_ok &= residual <= allowed
                q_res: float = float(
                    np.max(np.abs(here.q - operator.apply_q(there.q, beta, every)))
                )
                q_ok &= (
                    q_res
                    <= float(np.max(here.q_upper - here.q_lower))
                    + sched.modulus(beta) * float(np.max(there.q_upper - there.q_lower))
                    + 1e-9
                )
                chain_value: FloatArray = (
                    ExactSoftminValue(mdp.under_policy(here.policy), loads.gamma, sched)
                    .solve(beta)
                    .value
                )
                gap: float = float(np.max(here.value - chain_value))
                stationary_gaps.append(gap)
                rows.append(
                    (
                        inst.name,
                        Fmt.num(beta),
                        str(here.levels),
                        Fmt.num(residual),
                        Fmt.num(allowed),
                        Fmt.num(q_res),
                        Fmt.num(gap),
                    )
                )
        out.check(
            "Theorem 2A residual within the certified bounds",
            bellman_ok,
            "every instance and beta",
        )
        out.check(
            "Theorem 2B residual within the certified bounds",
            q_ok,
            "every instance and beta",
        )
        out.table(
            "Bellman residuals and the stationary-policy gap",
            (
                "instance",
                "beta",
                "levels T",
                "V residual",
                "allowed",
                "Q residual",
                "V*(beta) - V^{stationary}(beta)",
            ),
            rows,
        )
        worst: float = max(stationary_gaps)
        out.note(
            f"The stationary first-level greedy policy loses at most {Fmt.num(worst)} against "
            "V*(beta) here. Corollary 1 only promises a nonstationary Markov policy (a different "
            "decision rule per level f^k(beta)); in these examples the stationary one is "
            f"{'optimal to numerical precision' if worst < 1e-6 else 'not always optimal'}."
        )


class E08OptimalLimit(Experiment):
    key: ClassVar[str] = "E08"
    title: ClassVar[str] = "Optimal limit V*(beta) -> V*_inf, and the squash near 0"
    claim: ClassVar[str] = (
        "Theorem 3A and Corollary 2: V*(beta) -> V*_inf and Q*(beta) -> Q*_inf pointwise. "
        "Open question 4 asks whether 0 must be an attractor of f."
    )
    setup: ClassVar[str] = (
        "Exact V*(beta) for beta from 1 to 300 on the gridworld, the car wall and the pendulum, "
        "against the exact V*_inf; errors split by the sign of V*_inf. The absorbing toy "
        "(margin 40) isolates the effect of f^k(beta) -> 0 for three scales c."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched: SoftminSchedule = loads.schedule
        betas: FloatArray = np.array(
            [1.0, 3.0, 10.0, 30.0, 100.0] + ([] if ctx.quick else [300.0])
        )
        instances: list[ExampleInstance] = [
            loads.gridworld().build(),
            loads.car_wall(n=31 if ctx.quick else 81).build(),
            loads.pendulum(n=31 if ctx.quick else 61).build(),
        ]
        rows: list[tuple[str, ...]] = []
        fig, axes = FigureStyle.panels(len(instances))
        unsafe_ok = ceiling_ok = True
        squash: list[str] = []
        maps: tuple[ExampleInstance, FloatArray, FloatArray] | None = None
        for ax, inst in zip(axes, instances, strict=True):
            reference = Reference.of(inst)
            limit: FloatArray = reference.result.value
            solver = ExactSoftminValue(inst.mdp, loads.gamma, sched)
            solved: list[SoftminValue] = [solver.solve(float(b)) for b in betas]
            values: list[FloatArray] = [s.value for s in solved]
            errs: list[SignedError] = [SignedError.of(v, limit) for v in values]
            unsafe = np.array([e.unsafe_side for e in errs])
            safe = np.array([e.safe_side for e in errs])
            unsafe_ok &= bool(unsafe[-1] < unsafe[0])
            top_margin: float = float(inst.mdp.margin.max())
            for b, s in zip(betas, solved, strict=True):
                ceiling: float = AbsorbingToy(top_margin).softmin_value(
                    float(b), loads.gamma, sched
                )
                ceiling_ok &= bool(float(s.lower.max()) <= ceiling + 1e-9)
            pos: BoolArray = limit > 0.0
            top: float = float(values[-1][pos].max()) if pos.any() else float("nan")
            squash.append(
                f"{inst.name}: at beta={Fmt.num(float(betas[-1]))} the largest V*(beta) on "
                f"viable states is {Fmt.num(top)} while max V*_inf is "
                f"{Fmt.num(float(limit[pos].max()) if pos.any() else float('nan'))}; the "
                f"ceiling (absorbing state with margin max l = {Fmt.num(top_margin)}) is "
                f"{Fmt.num(AbsorbingToy(top_margin).softmin_value(float(betas[-1]), loads.gamma, sched))}"
            )
            for b, e in zip(betas, errs, strict=True):
                rows.append(
                    (
                        inst.name,
                        Fmt.num(float(b)),
                        Fmt.num(e.unsafe_side),
                        Fmt.num(e.safe_side),
                        Fmt.pct(e.agreement),
                    )
                )
            ax.loglog(
                betas,
                np.maximum(unsafe, 1e-12),
                color=FigureStyle.SERIES[0],
                marker="o",
                label="V*_inf < 0",
            )
            ax.loglog(
                betas,
                np.maximum(safe, 1e-12),
                color=FigureStyle.SERIES[1],
                marker="s",
                label="V*_inf > 0",
            )
            ax.set(xlabel="beta", ylabel="max |V*(beta) - V*_inf|", title=inst.name)
            if inst.layout is not None and maps is None:
                maps = (inst, limit, values[-1])
        axes[0].legend()
        out.figure(
            fig,
            "limit",
            "Error of the optimal softmin value, split by the sign of V*_inf.",
        )
        FigureStyle.close(fig)
        out.table(
            "Theorem 3A: error by side and sign agreement",
            (
                "instance",
                "beta",
                "max err, V*_inf < 0",
                "max err, V*_inf > 0",
                "sign agreement",
            ),
            rows,
        )
        out.check(
            "Theorem 3A: error on V*_inf < 0 states falls as beta grows",
            unsafe_ok,
            "largest vs smallest beta on every instance",
        )
        out.check(
            "Ceiling: V*(beta) <= value of an absorbing state with margin max l, at every state",
            ceiling_ok,
            "Z*(beta) >= sum_k gamma^k exp(-f^k(beta) max l), every instance and beta",
        )
        for line in squash:
            out.note(line)
        if isinstance(sched, PowerRationalSchedule) and sched.power == 2.0:
            b_last: float = float(betas[-1])
            heuristic: float = (
                b_last * np.log(1 / loads.gamma) / (2 * sched.scale**2)
                - np.log(1 / (1 - loads.gamma)) / b_last
            )
            out.note(
                "Why a ceiling: f^k(beta) shrinks by about c^2/f^k per step and then collapses "
                "once below c, so after about beta^2/(2c^2) steps every term contributes "
                "about gamma^k whatever the margin. That gives V*(beta) <~ beta ln(1/gamma)/(2c^2) "
                f"- ln(1/(1-gamma))/beta = {Fmt.num(heuristic)} at beta={Fmt.num(b_last)}."
            )
        if maps is not None:
            inst, limit, value = maps
            assert inst.layout is not None
            fig, axes = FigureStyle.panels(2)
            for ax, data, title in (
                (axes[0], limit, "V*_inf (exact)"),
                (axes[1], value, f"V*(beta = {Fmt.num(float(betas[-1]))})"),
            ):
                image = ax.imshow(
                    inst.layout.image(data),
                    origin="lower",
                    aspect="auto",
                    cmap=FigureStyle.diverging(),
                    norm=FigureStyle.signed_norm(data),
                    extent=(
                        inst.layout.x_values[0],
                        inst.layout.x_values[-1],
                        inst.layout.y_values[0],
                        inst.layout.y_values[-1],
                    ),
                )
                ax.contour(
                    inst.layout.x_values,
                    inst.layout.y_values,
                    inst.layout.image(data),
                    levels=[0.0],
                    colors=FigureStyle.INK,
                    linewidths=0.8,
                )
                ax.set(
                    xlabel=inst.layout.x_label, ylabel=inst.layout.y_label, title=title
                )
                ax.grid(False)
                fig.colorbar(image, ax=ax, shrink=0.85)
            out.figure(
                fig,
                "maps",
                f"{inst.name}: the limit and the softmin value; black line is the 0 level. "
                "Same sign pattern, very different magnitudes on the safe side.",
            )
            FigureStyle.close(fig)
        self._squash_toy(ctx, out, loads.gamma)

    def _squash_toy(self, ctx: RunContext, out: ResultBuilder, gamma: float) -> None:
        toy = AbsorbingToy(40.0)
        betas: FloatArray = np.logspace(
            0, 3 if ctx.quick else 4, 9 if ctx.quick else 13
        )
        fig, (ax,) = FigureStyle.panels()
        rows: list[tuple[str, ...]] = []
        for c, color in zip((1.0, 5.0, 20.0), FigureStyle.SERIES, strict=False):
            sched = PowerRationalSchedule(scale=c, power=2.0)
            vals: FloatArray = np.array(
                [toy.softmin_value(float(b), gamma, sched) for b in betas]
            )
            ax.semilogx(betas, vals, color=color, marker="o", label=f"c = {c:g}")
            rows.append(
                (
                    f"c = {c:g}",
                    *[Fmt.num(float(v)) for v in vals[:: max(1, len(vals) // 5)]],
                )
            )
        ax.axhline(toy.level, color=FigureStyle.MUTED, linestyle="--", linewidth=1.2)
        ax.annotate(
            "V*_inf = 40",
            (betas[0], toy.level),
            textcoords="offset points",
            xytext=(4, -12),
            color=FigureStyle.INK_SECONDARY,
            fontsize=8,
        )
        ax.set(
            xlabel="beta",
            ylabel="V*(beta)",
            title="Absorbing state with margin 40: the squash",
        )
        ax.legend()
        out.figure(
            fig,
            "squash",
            "V*(beta) for a state that is safe forever with margin 40. Larger c "
            "drives f^k(beta) to 0 faster and holds V*(beta) near 0 for longer.",
        )
        FigureStyle.close(fig)
        picked: FloatArray = betas[:: max(1, len(betas) // 5)]
        out.table(
            "Absorbing state, margin 40: V*(beta)",
            ("schedule", *[f"beta={Fmt.num(float(b))}" for b in picked]),
            rows,
        )


class E09Contraction(Experiment):
    key: ClassVar[str] = "E09"
    title: ClassVar[str] = "Contraction modulus of T^beta"
    claim: ClassVar[str] = (
        "Lemma 5: ||T^beta V2 - T^beta V1|| <= f(beta)/beta * kappa * ||V2 - V1|| with "
        "kappa = 1 / (1 + gamma^-1 exp(f(beta) m - beta l_max)) <= 1, m = min(V1, V2)."
    )
    setup: ClassVar[str] = (
        "40 random pairs per beta on the gridworld and the car wall; beta from 0.1 to 300."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched: SoftminSchedule = loads.schedule
        rng = np.random.default_rng(ctx.seed)
        betas: FloatArray = np.logspace(-1, 2.5, 6 if ctx.quick else 10)
        instances: list[ExampleInstance] = [
            loads.gridworld().build(),
            loads.car_wall(n=31 if ctx.quick else 61).build(),
        ]
        rows: list[tuple[str, ...]] = []
        tightness: list[float] = []
        crude_ok = refined_ok = True
        fig, (ax,) = FigureStyle.panels()
        for inst, color in zip(instances, FigureStyle.SERIES, strict=False):
            mdp: FiniteMDP = inst.mdp
            operator = SoftminOperator(mdp, loads.gamma, sched)
            every = ActionSet.every(mdp)
            observed: list[float] = []
            for beta in betas:
                worst: float = 0.0
                for _ in range(40):
                    v1: FloatArray = mdp.margin + rng.normal(0.0, 5.0, mdp.n_states)
                    v2: FloatArray = v1 + rng.normal(0.0, 2.0, mdp.n_states)
                    ratio: float = float(
                        np.max(
                            np.abs(
                                operator.apply_v(v2, beta, every)
                                - operator.apply_v(v1, beta, every)
                            )
                        )
                    ) / float(np.max(np.abs(v2 - v1)))
                    m: float = float(min(v1.min(), v2.min()))
                    f: float = sched.forward(float(beta))
                    kappa: float = 1.0 / (
                        1.0 + np.exp(f * m - beta * mdp.margin_bound) / loads.gamma
                    )
                    refined_ok &= ratio <= sched.modulus(float(beta)) * kappa * (
                        1 + 1e-9
                    )
                    worst = max(worst, ratio)
                crude_ok &= worst <= sched.modulus(float(beta)) * (1 + 1e-9)
                tightness.append(worst / sched.modulus(float(beta)))
                observed.append(worst)
                rows.append(
                    (
                        inst.name,
                        Fmt.num(float(beta)),
                        f"{sched.modulus(float(beta)):.4f}",
                        f"{worst:.4f}",
                    )
                )
            moduli: FloatArray = np.array([sched.modulus(float(b)) for b in betas])
            ax.semilogx(
                betas,
                np.asarray(observed) / moduli,
                color=color,
                marker="o",
                label=inst.name,
            )
        ax.axhline(1.0, color=FigureStyle.MUTED, linestyle="--", linewidth=1.2)
        ax.annotate(
            "Lemma 5 bound",
            (betas[0], 1.0),
            textcoords="offset points",
            xytext=(4, 4),
            color=FigureStyle.INK_SECONDARY,
            fontsize=8,
        )
        ax.set(
            xlabel="beta",
            ylabel="observed ratio / (f(beta)/beta)",
            title="How close the contraction gets to f(beta)/beta",
        )
        ax.legend()
        out.figure(
            fig,
            "modulus",
            "Largest observed ratio over 40 random pairs, divided by the bound f(beta)/beta. "
            "Values at 1 mean the bound is attained.",
        )
        FigureStyle.close(fig)
        out.check("Observed ratio <= f(beta)/beta", crude_ok, "every instance and beta")
        out.check(
            "Observed ratio <= the refined bound with kappa", refined_ok, "every pair"
        )
        out.table(
            "Contraction", ("instance", "beta", "f(beta)/beta", "max observed"), rows
        )
        out.note(
            f"Observed / bound ranges from {min(tightness):.4f} to {max(tightness):.4f} across "
            "instances and beta. A value near 1 means the modulus f(beta)/beta is attained, so the "
            "rate beta_0/beta_k of Theorem 5A cannot be improved in general."
        )


class E10IterationRate(Experiment):
    key: ClassVar[str] = "E10"
    title: ClassVar[str] = "Iterating across levels, and the choice of f"
    claim: ClassVar[str] = (
        "Theorems 5A/5B: with beta_{k+1} = f^{-1}(beta_k), V_{k+1} = T^{beta_{k+1}} V_k "
        "satisfies ||V_k - V*(beta_k)|| <= (beta_0/beta_k) ||V_0 - V*(beta_0)||."
    )
    setup: ClassVar[str] = (
        "Rate: exact V*(beta_k) at checkpoints on the gridworld and a small car wall, starting from "
        "V_0 = l. Schedules: f(b) = b|b|^p/(|b|^p + c^p) for four (c, p), run to beta = 200 on the "
        "car wall, tracking sign disagreement with V*_inf at every level."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        sched: SoftminSchedule = loads.schedule
        rows: list[tuple[str, ...]] = []
        rate_ok: bool = True
        for inst in (
            loads.gridworld().build(),
            loads.car_wall(n=31 if ctx.quick else 61).build(),
        ):
            mdp: FiniteMDP = inst.mdp
            solver = ExactSoftminValue(mdp, loads.gamma, sched)
            start_err: float = float(
                np.max(np.abs(mdp.margin - solver.solve(1.0).value))
            )
            betas: FloatArray = BetaLadder(sched, 1.0, loads.beta_target).levels()
            checkpoints: set[int] = {
                int(i) for i in np.unique(np.geomspace(1, betas.size, 6).astype(int))
            }
            value: FloatArray = mdp.margin.copy()
            operator = SoftminOperator(mdp, loads.gamma, sched)
            every = ActionSet.every(mdp)
            for k, beta in enumerate(betas, start=1):
                value = operator.apply_v(value, float(beta), every)
                if k in checkpoints:
                    exact: SoftminValue = solver.solve(float(beta))
                    err: float = (
                        float(np.max(np.abs(value - exact.value))) - exact.width
                    )
                    bound: float = start_err / float(beta)
                    rate_ok &= err <= bound + 1e-9
                    rows.append(
                        (
                            inst.name,
                            str(k),
                            Fmt.num(float(beta)),
                            Fmt.num(max(err, 0.0)),
                            Fmt.num(bound),
                            f"{max(err, 0.0) / bound:.3f}",
                        )
                    )
        out.check(
            "Theorem 5A: ||V_k - V*(beta_k)|| <= (beta_0/beta_k) ||V_0 - V*(beta_0)||",
            rate_ok,
            "every checkpoint, after subtracting the exact solver's certified width",
        )
        out.table(
            "Theorem 5A checkpoints (beta_0 = 1, V_0 = l)",
            ("instance", "k", "beta_k", "||V_k - V*(beta_k)||", "bound", "ratio"),
            rows,
        )
        self._schedules(ctx, out, loads)

    def _schedules(self, ctx: RunContext, out: ResultBuilder, loads: Workloads) -> None:
        inst: ExampleInstance = loads.car_wall(n=41 if ctx.quick else 121).build()
        reference = Reference.of(inst)
        candidates: tuple[PowerRationalSchedule, ...] = (
            PowerRationalSchedule(2.0, 2.0),
            PowerRationalSchedule(5.0, 2.0),
            PowerRationalSchedule(20.0, 2.0),
            PowerRationalSchedule(5.0, 1.5),
        )
        rows: list[tuple[str, ...]] = []
        fig, (ax,) = FigureStyle.panels()
        for sched, color in zip(candidates, FigureStyle.SERIES, strict=False):
            tracker = SignTracker(reference)
            start: float = time.perf_counter()
            result = SoftminIteration(
                SoftminOperator(inst.mdp, loads.gamma, sched),
                BetaLadder(sched, 1.0, loads.beta_target),
            ).run_q(observer=tracker)
            seconds: float = time.perf_counter() - start
            dis: list[int] = tracker.disagreements
            first_zero: str = next(
                (str(s) for s, d in zip(tracker.steps, dis, strict=True) if d == 0),
                "never",
            )
            rows.append(
                (
                    sched.label(),
                    str(result.iterations),
                    first_zero,
                    str(tracker.false_viable[-1]),
                    str(tracker.missed_viable[-1]),
                    Fmt.num(tracker.unsafe_error[-1]),
                    f"{seconds:.1f}",
                )
            )
            ax.semilogx(
                tracker.steps,
                np.maximum(np.asarray(dis), 0.5),
                color=color,
                label=sched.label(),
            )
        ax.set_yscale("log")
        ax.set(
            xlabel="sweeps (levels)",
            ylabel="states with the wrong sign (log; 0 drawn at 0.5)",
            title=f"{inst.name}: sign errors vs sweeps",
        )
        ax.legend()
        out.figure(
            fig,
            "schedules",
            "States whose sign disagrees with V*_inf after each sweep, per schedule f.",
        )
        FigureStyle.close(fig)
        out.table(
            f"Schedules on {inst.name}, beta_0 = 1 to beta = {Fmt.num(loads.beta_target)}",
            (
                "f",
                "sweeps",
                "first sweep with all signs right",
                "false viable at end",
                "missed viable at end",
                "max error where V*_inf < 0",
                "seconds",
            ),
            rows,
        )
        sweeps: dict[str, str] = {r[0]: r[1] for r in rows}
        finals: dict[str, int] = {r[0]: int(r[3]) + int(r[4]) for r in rows}
        out.note(
            "Sweeps to reach the target: "
            + ", ".join(f"{k}: {v}" for k, v in sweeps.items())
            + ". Wrong signs at the end: "
            + ", ".join(f"{k}: {v}" for k, v in finals.items())
            + "."
        )
