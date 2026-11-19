"""Experiments for Section 1 (Propositions 1 and 3-7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, override

import numpy as np

from viability.core.risk import DiscreteDistribution, EntropicRisk, ExpectedValue
from viability.core.types import BoolArray, FloatArray, IntArray
from viability.examples import ExampleInstance, RiskyShortcutToy
from viability.experiments.fmt import Fmt
from viability.experiments.framework import Experiment, ResultBuilder, RunContext
from viability.experiments.style import FigureStyle
from viability.experiments.workloads import Reference, Workloads
from viability.part1 import (
    CertifiedFlagRule,
    DetectionResult,
    DiscountedReturnModel,
    EntropicReturnOperator,
    EntropicReturnSolver,
    NonViabilityDetector,
    RiskNeutralQSolver,
    RobustReturnSolver,
    SignFlagRule,
)


@dataclass(frozen=True, slots=True)
class PartOneCase:
    """An instance prepared for Section 1: Assumption 1 model, W, Q*_P, and the truth."""

    name: str
    model: DiscountedReturnModel
    robust: FloatArray  # W = sup ess inf G, the Prop 3 limit
    risk_neutral: FloatArray  # Q*_P
    nonviable: BoolArray  # exact non-viable pairs, from V*_inf on the original margin

    @classmethod
    def of(cls, instance: ExampleInstance, gamma: float) -> PartOneCase:
        model = DiscountedReturnModel.from_safety_margin(instance.mdp, gamma)
        return cls(
            name=instance.name,
            model=model,
            robust=RobustReturnSolver(model).solve(),
            risk_neutral=RiskNeutralQSolver(model).solve(),
            nonviable=~Reference.of(instance).result.viable_pairs(),
        )

    def horizon(self, cap: int) -> int:
        """Steps until every non-viable pair can be flagged: ln(c_gamma/min|W|)/ln(1/gamma) + 50."""
        horizon: int = self.model.max_lambda_exponent
        w_neg: FloatArray = -self.robust[self.nonviable]
        if w_neg.size:
            needed = int(
                np.ceil(
                    np.log(self.model.c_gamma / w_neg.min()) / -np.log(self.model.gamma)
                )
            )
            horizon = min(horizon, needed + 50)
        return min(horizon, cap)

    def entropic(self, lam: float, tol: float = 1e-9) -> tuple[FloatArray, float]:
        value = EntropicReturnSolver(self.model, tol).solve(lam, self.risk_neutral)
        return value.q, value.error_bound


class FlagCurve:
    """Share of a set of pairs flagged by each step k of a detection run."""

    @staticmethod
    def share(found: DetectionResult, members: BoolArray) -> FloatArray:
        total: int = max(int(members.sum()), 1)
        flagged_at: IntArray = found.first_flag[members & (found.first_flag >= 0)]
        counts = np.bincount(flagged_at, minlength=found.iterations + 1)
        return np.cumsum(counts[: found.iterations + 1]) / total


class E01EntropicLimit(Experiment):
    key: ClassVar[str] = "E01"
    title: ClassVar[str] = "Entropic risk tends to the essential infimum"
    claim: ClassVar[str] = (
        "Proposition 1: E_beta(X) >= ess inf X, beta -> E_beta(X) is nonincreasing, and "
        "E_beta(X) -> ess inf X. For finite X (Lemma 4(ii)): m <= E_beta(X) <= m - ln(p)/beta, "
        "with m = ess inf X and p = P[X = m]."
    )
    setup: ClassVar[str] = (
        "Three discrete payoffs: a 5% chance of losing 1, a three-point payoff, and a 0.1% "
        "chance of a catastrophic -5. beta on a log grid from 0.01 to 1000."
    )
    DISTRIBUTIONS: ClassVar[dict[str, DiscreteDistribution]] = {
        "5% loss": DiscreteDistribution(np.array([-1.0, 2.0]), np.array([0.05, 0.95])),
        "three-point": DiscreteDistribution(
            np.array([0.0, 1.0, 3.0]), np.array([0.2, 0.5, 0.3])
        ),
        "0.1% catastrophe": DiscreteDistribution(
            np.array([-5.0, 1.0]), np.array([0.001, 0.999])
        ),
    }

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        betas: FloatArray = np.logspace(-2, 3, 81)
        fig, (ax,) = FigureStyle.panels()
        rows: list[tuple[str, ...]] = []
        for (name, dist), color in zip(
            self.DISTRIBUTIONS.items(), FigureStyle.SERIES, strict=False
        ):
            m, p = dist.ess_inf, dist.mass_at_ess_inf
            values: FloatArray = np.array([EntropicRisk(b).of(dist) for b in betas])
            upper: FloatArray = m - np.log(p) / betas
            out.check(
                f"{name}: E_beta is nonincreasing in beta",
                bool(np.all(np.diff(values) <= 1e-12)),
                f"largest increase {Fmt.num(float(np.max(np.diff(values))))}",
            )
            out.check(
                f"{name}: m <= E_beta <= m - ln(p)/beta for all beta",
                bool(np.all(values >= m - 1e-12) and np.all(values <= upper + 1e-12)),
                f"min(E_beta - m) = {Fmt.num(float(np.min(values - m)))}",
            )
            within: FloatArray = betas[values - m <= 0.1]
            needed: float = float(within[0]) if within.size else float("nan")
            rows.append(
                (
                    name,
                    Fmt.num(ExpectedValue().of(dist)),
                    Fmt.num(m),
                    Fmt.num(p),
                    Fmt.num(needed),
                    Fmt.num(-np.log(p) / 0.1),
                )
            )
            ax.loglog(betas, values - m, color=color, label=name)
            ax.loglog(betas, upper - m, color=color, linestyle=":", linewidth=1.2)
        ax.set(
            xlabel="beta",
            ylabel="E_beta(X) - ess inf X",
            title="Gap to the essential infimum (dotted: Lemma 4 bound -ln p / beta)",
        )
        ax.legend()
        out.figure(
            fig,
            "gap",
            "E_beta(X) - ess inf X against beta; dotted lines are -ln(p)/beta.",
        )
        FigureStyle.close(fig)
        out.table(
            "Distributions",
            (
                "payoff",
                "E[X]",
                "ess inf",
                "p = P[X = ess inf]",
                "beta with gap <= 0.1",
                "bound -ln(p)/0.1",
            ),
            rows,
        )
        out.note(
            "The beta needed scales like ln(1/p)/epsilon: the rarer the worst outcome, the "
            "larger beta must be before E_beta sees it."
        )


class E02Interchange(Experiment):
    key: ClassVar[str] = "E02"
    title: ClassVar[str] = "Limit of the entropic value, and its sign"
    claim: ClassVar[str] = (
        "Proposition 3: lim_{lambda->inf} Q*_D(lambda) = sup_pi ess inf G = W. "
        "Proposition 4: (x, a) is non-viable iff W(x, a) < 0."
    )
    setup: ClassVar[str] = (
        "Q*_D(lambda) computed with a certified error <= 1e-9 (Props 5-6), W by its robust "
        "Bellman equation, non-viability exactly from V*_inf. Instances: the risky-shortcut toy "
        "(closed form), the slippery gridworld, and random MDPs. Margins clipped to Assumption 1."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        lams: FloatArray = np.logspace(-1, 2.5, 6 if ctx.quick else 12)
        toy = RiskyShortcutToy(0.1)
        cases: list[PartOneCase] = [
            PartOneCase.of(toy.build(), loads.gamma),
            PartOneCase.of(loads.gridworld().build(), loads.gamma),
        ]
        randoms: list[PartOneCase] = [
            PartOneCase.of(r.build(), loads.gamma) for r in loads.random_mdps()
        ]
        closed: FloatArray = np.array([toy.entropic(lam, loads.gamma) for lam in lams])
        series: dict[str, FloatArray] = {}
        lower_ok: bool = True
        for case in [*cases, *randoms]:
            gaps: list[float] = []
            for lam in lams:
                q, bound = case.entropic(float(lam))
                gaps.append(float(np.max(q - case.robust)))
                lower_ok &= bool(np.min(q - case.robust) >= -bound - 1e-9)
            series[case.name] = np.asarray(gaps)
        toy_q = np.array([cases[0].entropic(float(lam))[0][1, 0] for lam in lams])
        out.check(
            "Risky toy: computed Q*_D(lambda) matches the closed form",
            bool(np.allclose(toy_q, closed, atol=1e-8)),
            f"max deviation {Fmt.num(float(np.max(np.abs(toy_q - closed))))}",
        )
        random_gaps: FloatArray = np.vstack([series[c.name] for c in randoms])
        out.check(
            "Q*_D(lambda) >= W everywhere (Prop 1(i) under the sup)",
            lower_ok,
            "min over instances and lambdas of Q*_D - W, allowing the certified error",
        )
        out.check(
            "The gap max(Q*_D(lambda) - W) is nonincreasing in lambda (Prop 1(ii))",
            all(bool(np.all(np.diff(g) <= 1e-8)) for g in series.values()),
            "checked on every instance",
        )
        equal: list[bool] = [
            bool(np.array_equal(c.robust < 0.0, c.nonviable))
            for c in [*cases, *randoms]
        ]
        out.check(
            "Prop 4: {W < 0} equals the exact non-viable pairs",
            all(equal),
            f"{sum(equal)}/{len(equal)} instances agree exactly",
        )
        rows: list[tuple[str, ...]] = []
        fig, (ax,) = FigureStyle.panels()
        named: dict[str, FloatArray] = {
            cases[0].name: series[cases[0].name],
            cases[1].name: series[cases[1].name],
            f"random MDPs (median of {len(randoms)})": np.median(random_gaps, axis=0),
        }
        for (name, curve), color in zip(
            named.items(), FigureStyle.SERIES, strict=False
        ):
            slope: float = float(
                np.polyfit(
                    np.log(lams[-4:]), np.log(np.maximum(curve[-4:], 1e-300)), 1
                )[0]
            )
            rows.append(
                (
                    name,
                    Fmt.num(float(curve[0])),
                    Fmt.num(float(curve[len(curve) // 2])),
                    Fmt.num(float(curve[-1])),
                    f"{slope:.2f}",
                )
            )
            ax.loglog(
                lams, np.maximum(curve, 1e-16), color=color, label=name, marker="o"
            )
        ax.set(
            xlabel="lambda",
            ylabel="max (Q*_D(lambda) - W)",
            title="Distance to the limit W",
        )
        ax.legend()
        out.figure(fig, "gap", "max(Q*_D(lambda) - W) against lambda.")
        FigureStyle.close(fig)
        out.table(
            "Gap to the limit",
            (
                "instance",
                f"lambda={Fmt.num(lams[0])}",
                f"lambda={Fmt.num(lams[len(lams) // 2])}",
                f"lambda={Fmt.num(lams[-1])}",
                "log-log slope (tail)",
            ),
            rows,
        )
        out.note(
            "A slope near -1 means the entropic value approaches its limit like 1/lambda, as "
            "the bound m - ln(p)/lambda of Lemma 4 suggests per policy."
        )


class E03BellmanPartOne(Experiment):
    key: ClassVar[str] = "E03"
    title: ClassVar[str] = "Bellman equation and contraction of T^lambda"
    claim: ClassVar[str] = (
        "Proposition 5: Q*_D(lambda) = T^lambda Q*_D(gamma lambda); T^lambda is monotone, "
        "T^lambda(Q + c) = T^lambda Q + gamma c, and T^lambda is a gamma-contraction."
    )
    setup: ClassVar[str] = (
        "Both sides of the Bellman equation from the certified solver; 40 random pairs of "
        "Q-tables per lambda for the contraction; a random shift c for the shift identity."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        rng = np.random.default_rng(ctx.seed)
        cases: list[PartOneCase] = [
            PartOneCase.of(loads.gridworld().build(), loads.gamma)
        ] + [PartOneCase.of(r.build(), loads.gamma) for r in loads.random_mdps()[:3]]
        rows: list[tuple[str, ...]] = []
        bellman_ok = contraction_ok = shift_ok = True
        for case in cases:
            operator = EntropicReturnOperator(case.model)
            g: float = case.model.gamma
            for lam in (0.5, 5.0, 50.0):
                left, left_bound = case.entropic(lam)
                right_in, right_bound = case.entropic(g * lam)
                residual: float = float(
                    np.max(np.abs(left - operator.apply(right_in, lam)))
                )
                allowed: float = left_bound + g * right_bound + 1e-9
                bellman_ok &= residual <= allowed
                ratios: list[float] = []
                for _ in range(40):
                    q1: FloatArray = left + rng.normal(0.0, 3.0, left.shape)
                    q2: FloatArray = q1 + rng.normal(0.0, 1.0, left.shape)
                    gap: float = float(
                        np.max(
                            np.abs(operator.apply(q1, lam) - operator.apply(q2, lam))
                        )
                    )
                    ratios.append(gap / float(np.max(np.abs(q1 - q2))))
                contraction_ok &= max(ratios) <= g + 1e-12
                c: float = float(rng.normal(0.0, 5.0))
                shift_err: float = float(
                    np.max(
                        np.abs(
                            operator.apply(left + c, lam)
                            - operator.apply(left, lam)
                            - g * c
                        )
                    )
                )
                shift_ok &= shift_err <= 1e-9 * max(1.0, abs(c))
                rows.append(
                    (
                        case.name,
                        Fmt.num(lam),
                        Fmt.num(residual),
                        Fmt.num(allowed),
                        f"{max(ratios):.4f}",
                        Fmt.num(shift_err),
                    )
                )
        out.check(
            "Bellman residual within the certified error of both sides",
            bellman_ok,
            "every instance and lambda",
        )
        out.check(
            "Observed contraction ratio <= gamma",
            contraction_ok,
            f"gamma = {loads.gamma}",
        )
        out.check(
            "Shift identity T(Q + c) = TQ + gamma c holds", shift_ok, "to 1e-9 relative"
        )
        out.table(
            "Proposition 5 checks",
            (
                "instance",
                "lambda",
                "Bellman residual",
                "allowed (certified)",
                "max contraction ratio",
                "shift error",
            ),
            rows,
        )


class E04RiskNeutralGap(Experiment):
    key: ClassVar[str] = "E04"
    title: ClassVar[str] = "How tight is the risk-neutral bound c_gamma?"
    claim: ClassVar[str] = (
        "Proposition 6: Q*_P - lambda c_gamma <= Q*_D(lambda) <= Q*_P, with "
        "c_gamma = gamma^2 Delta_l^2 / (8 (1 - gamma)^2)."
    )
    setup: ClassVar[str] = (
        "Actual gap max(Q*_P - Q*_D(lambda)) against the bound lambda c_gamma, lambda from "
        "0.01 to 100, on the car wall, the gridworld, the risky toy and random MDPs."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        lams: FloatArray = np.logspace(-2, 2, 5 if ctx.quick else 9)
        cases: list[PartOneCase] = [
            PartOneCase.of(
                loads.car_wall(n=41 if ctx.quick else 61).build(), loads.gamma
            ),
            PartOneCase.of(loads.gridworld().build(), loads.gamma),
            PartOneCase.of(RiskyShortcutToy(0.1).build(), loads.gamma),
            *[PartOneCase.of(r.build(), loads.gamma) for r in loads.random_mdps()[:5]],
        ]
        sandwich_ok: bool = True
        rows: list[tuple[str, ...]] = []
        ratios: list[float] = []
        large_ratios: list[float] = []
        fig, (ax,) = FigureStyle.panels()
        for idx, case in enumerate(cases):
            c: float = case.model.c_gamma
            gaps: list[float] = []
            for lam in lams:
                q, bound = case.entropic(float(lam))
                gaps.append(float(np.max(case.risk_neutral - q)))
                sandwich_ok &= bool(np.all(q <= case.risk_neutral + bound + 1e-9))
                sandwich_ok &= bool(
                    np.all(q >= case.risk_neutral - lam * c - bound - 1e-9)
                )
            gap_arr: FloatArray = np.asarray(gaps)
            limit: float = float(np.max(case.risk_neutral - case.robust))
            ratio_curve: FloatArray = gap_arr / (lams * c)
            ratios.append(float(ratio_curve[0]))
            large_ratios.append(float(ratio_curve[-1]))
            rows.append(
                (
                    case.name,
                    Fmt.num(c),
                    Fmt.num(float(gap_arr[-1])),
                    Fmt.num(limit),
                    Fmt.num(float(ratio_curve[0])),
                    Fmt.num(float(ratio_curve[-1])),
                )
            )
            if idx < 2:
                color: str = FigureStyle.SERIES[idx]
                ax.loglog(
                    lams,
                    np.maximum(gap_arr, 1e-16),
                    color=color,
                    marker="o",
                    label=f"{case.name}: actual",
                )
                ax.loglog(
                    lams,
                    lams * c,
                    color=color,
                    linestyle=":",
                    linewidth=1.2,
                    label=f"{case.name}: lambda c_gamma",
                )
        out.check(
            "Q*_P - lambda c_gamma <= Q*_D(lambda) <= Q*_P on every instance",
            sandwich_ok,
            "allowing the certified solver error",
        )
        ax.set(
            xlabel="lambda",
            ylabel="max (Q*_P - Q*_D(lambda))",
            title="Actual gap vs the Prop 6 bound",
        )
        ax.legend()
        out.figure(
            fig, "gap", "Actual gap (solid) and the bound lambda c_gamma (dotted)."
        )
        FigureStyle.close(fig)
        out.table(
            "Risk-neutral gap",
            (
                "instance",
                "c_gamma",
                f"gap at lambda={Fmt.num(lams[-1])}",
                "limit max(Q*_P - W)",
                f"gap / bound at lambda={Fmt.num(lams[0])}",
                f"gap / bound at lambda={Fmt.num(lams[-1])}",
            ),
            rows,
        )
        out.note(
            f"At lambda={Fmt.num(lams[0])} the gap reaches up to {Fmt.pct(max(ratios))} of "
            f"lambda c_gamma (the bound is nearly tight for small lambda); at "
            f"lambda={Fmt.num(lams[-1])} it is at most {Fmt.pct(max(large_ratios))}, because the "
            "gap saturates at max(Q*_P - W) while the bound keeps growing. Prop 7 flags against "
            "gamma^k c_gamma, so this slack sets how long detection waits."
        )


class E05Detection(Experiment):
    key: ClassVar[str] = "E05"
    title: ClassVar[str] = "Detecting non-viable pairs"
    claim: ClassVar[str] = (
        "Proposition 7: with Q_0 = Q*_P and Q_k = T^{gamma^-k} Q_{k-1}, a pair is flagged "
        "when Q_k < -gamma^k c_gamma; flags are sound, and every non-viable pair is "
        "eventually flagged. Approach A (mask flagged pairs as you go) is a candidate."
    )
    setup: ClassVar[str] = (
        "Certified rule, Approach A, and the sign rule (flag when Q_k < 0, in floating "
        "point), against the exact non-viable pairs. Run until every non-viable pair could "
        "have been flagged: k up to ln(c_gamma / min|W|) / ln(1/gamma) + 50."
    )

    @override
    def body(self, ctx: RunContext, out: ResultBuilder) -> None:
        loads = Workloads(ctx.quick)
        cases: list[PartOneCase] = [
            PartOneCase.of(
                loads.car_wall(n=41 if ctx.quick else 61).build(), loads.gamma
            ),
            PartOneCase.of(loads.gridworld().build(), loads.gamma),
            *[PartOneCase.of(r.build(), loads.gamma) for r in loads.random_mdps()[:5]],
        ]
        rows: list[tuple[str, ...]] = []
        hits: dict[str, FloatArray] = {}
        false_hits: dict[str, FloatArray] = {}
        certified_ok = approach_a_ok = True
        delays: list[float] = []
        for idx, case in enumerate(cases):
            w_neg: FloatArray = -case.robust[case.nonviable]
            horizon: int = case.horizon(800 if ctx.quick else 3000)
            variants: dict[str, NonViabilityDetector] = {
                "certified": NonViabilityDetector(
                    case.model, horizon, CertifiedFlagRule()
                ),
                "Approach A": NonViabilityDetector(
                    case.model, horizon, CertifiedFlagRule(), True
                ),
                "sign, Q_k < 0": NonViabilityDetector(
                    case.model, horizon, SignFlagRule()
                ),
            }
            for label, detector in variants.items():
                found: DetectionResult = detector.run()
                flagged: BoolArray = found.flagged()
                false_flags: int = int(np.sum(flagged & ~case.nonviable))
                missed: int = int(np.sum(case.nonviable & ~flagged))
                done_k: str = (
                    str(int(found.first_flag[case.nonviable].max()))
                    if case.nonviable.any() and missed == 0
                    else "-"
                )
                rows.append(
                    (
                        case.name,
                        label,
                        str(horizon),
                        Fmt.count(int(flagged.sum()), int(case.nonviable.sum())),
                        str(false_flags),
                        str(missed),
                        done_k,
                    )
                )
                if label == "certified":
                    certified_ok &= false_flags == 0 and missed == 0
                    if w_neg.size:
                        predicted: FloatArray = np.ceil(
                            np.log(case.model.c_gamma / w_neg) / -np.log(loads.gamma)
                        )
                        delays.extend(
                            (found.first_flag[case.nonviable] - predicted).tolist()
                        )
                if label == "Approach A":
                    approach_a_ok &= false_flags == 0 and missed == 0
                if idx == 0:
                    hits[label] = FlagCurve.share(found, case.nonviable)
                if idx == 1:
                    false_hits[label] = FlagCurve.share(found, ~case.nonviable)
        out.check(
            "Certified rule: no false flags and no missed pairs (Prop 7 (ii), (iii))",
            certified_ok,
            "every instance, run long enough for the smallest |W|",
        )
        out.check(
            "Approach A gives the same flags (not covered by Prop 7)",
            approach_a_ok,
            "zero false flags and zero misses on every instance",
        )
        out.table(
            "Detection",
            (
                "instance",
                "rule",
                "steps run",
                "flagged / non-viable",
                "false flags",
                "missed",
                "k when complete",
            ),
            rows,
        )
        if delays:
            arr: FloatArray = np.asarray(delays)
            out.note(
                f"Flag time vs the prediction k = ceil(ln(c_gamma/|W|)/ln(1/gamma)): median "
                f"difference {Fmt.num(float(np.median(arr)))} steps, range "
                f"[{Fmt.num(float(arr.min()))}, {Fmt.num(float(arr.max()))}]. Detection time is "
                "set by how small |W| is relative to c_gamma."
            )
        fig, axes = FigureStyle.panels(2)
        for ax, curves in ((axes[0], hits), (axes[1], false_hits)):
            for (label, curve), color in zip(
                curves.items(), FigureStyle.SERIES, strict=False
            ):
                ax.plot(np.arange(curve.size), curve, color=color, label=label)
        axes[0].set(
            xlabel="step k",
            ylabel="share of non-viable pairs flagged",
            title=f"{cases[0].name}: detection",
        )
        axes[1].set(
            xlabel="step k",
            ylabel="share of viable pairs flagged",
            title=f"{cases[1].name}: false flags",
        )
        axes[1].legend()
        out.figure(
            fig,
            "flags",
            "Left: share of non-viable pairs flagged by step k (the certified and "
            "Approach A curves coincide). Right: share of viable pairs wrongly flagged; "
            "only the sign rule makes such errors, and E15 shows they are rounding "
            "residues of about 1e-16.",
        )
        FigureStyle.close(fig)
