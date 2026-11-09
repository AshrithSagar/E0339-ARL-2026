"""
Safe-action analysis for the 1-D point car under entropic risk.

    Q_m(s, a) = (1 - gamma) * l(s) + gamma * rho_m[ min{ l(s), V_{m'}(f(s, a, w)) } ]
    V_m(s)    = max_a Q_m(s, a)
    safe      <=>  Q_m(s, a) >= 0
    viable    <=>  V_m(s) >= 0  <=>  exists a with Q_m(s, a) >= 0

Reuses the model, dynamics, margin, risk measures, grid, simulator and
partition/plot helpers from car_wall.py.  Run: uv run safe_actions.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from car_wall import (
    BoolArray,
    ConstantPolicy,
    Dynamics,
    EntropicRisk,
    EpisodeSimulator,
    ExpectedValue,
    ExperimentConfig,
    FloatArray,
    InitialSampler,
    IntArray,
    MarkovRegimeModel,
    MonteCarloEvaluator,
    PointCarDynamics,
    RegimeSafetyOperator,
    RegimeValueFunction,
    RiskMeasure,
    SafetyPartition,
    SafetyPlotter,
    StateGrid,
    StoppingMargin,
    TabulatedPolicy,
    WorstCase,
    invariance_report,
)

# ============================================================================
# Safety problem: Q-table and value iteration
# ============================================================================


@dataclass(frozen=True, slots=True)
class SafetyProblem:
    grid: StateGrid
    dynamics: Dynamics
    margin: StoppingMargin
    model: MarkovRegimeModel
    actions: FloatArray
    gamma: float

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if self.actions.ndim != 1 or self.actions.size == 0:
            raise ValueError("actions must be a non-empty 1-D array")

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.model.n_regimes, *self.grid.shape)

    def q_table(self, risk: RiskMeasure, v_tables: FloatArray) -> FloatArray:
        """Q[a, m, i, j]; shape (n_actions, K, Nd, Nv)."""
        states = self.grid.states()
        here = self.margin(states)
        value = RegimeValueFunction(self.grid, v_tables)
        joint = self.model.joint_probs()  # (K, K*J), column m'*J + j
        n_regimes = self.model.n_regimes

        rows: list[FloatArray] = []
        for accel in self.actions:
            branches = [
                np.minimum(
                    here, value(self.dynamics.step(states, float(accel), float(w)))
                )
                for w in self.model.disturbance_values
            ]  # each (K, Nd, Nv), indexed by m'
            pay = np.stack(branches, axis=1).reshape((-1, *self.grid.shape))
            risky = np.stack(
                [risk.aggregate(pay, joint[m]) for m in range(n_regimes)]
            )  # (K, Nd, Nv)
            rows.append((1.0 - self.gamma) * here + self.gamma * risky)
        return np.stack(rows)

    def solve(
        self, risk: RiskMeasure, tol: float, max_iter: int
    ) -> tuple[FloatArray, int, bool]:
        v = np.broadcast_to(self.margin(self.grid.states()), self.shape).copy()
        for k in range(1, max_iter + 1):
            v_next = self.q_table(risk, v).max(axis=0)
            if float(np.max(np.abs(v_next - v))) < tol:
                return v_next, k, True
            v = v_next
        return v, max_iter, False


# ============================================================================
# Safe action sets
# ============================================================================


@dataclass(frozen=True, slots=True)
class SafeActions:
    actions: FloatArray  # ascending; more negative = more braking
    q: FloatArray  # (A, K, Nd, Nv)

    @property
    def safe(self) -> BoolArray:
        return self.q >= 0.0

    @property
    def viable(self) -> BoolArray:
        return self.safe.any(axis=0)

    def largest_safe_accel(self) -> FloatArray:
        """Least braking that is still safe; NaN where no action is safe."""
        idx = self.actions.size - 1 - np.argmax(self.safe[::-1], axis=0)
        out = self.actions[idx].astype(np.float64)
        out[~self.viable] = np.nan
        return out

    def greedy_index(self) -> IntArray:
        """Action maximising the safety Q-value (the most conservative choice)."""
        return np.argmax(self.q, axis=0)

    def least_braking_index(self) -> IntArray:
        """Least braking that is still safe; full braking where nothing is safe."""
        idx = self.actions.size - 1 - np.argmax(self.safe[::-1], axis=0)
        return np.where(self.viable, idx, 0)

    def upward_closed_fraction(self) -> float:
        """Fraction of viable (m, i, j) whose safe set equals {a <= a_max_safe}.

        Braking more (smaller a) should never make a safe action unsafe.
        Values below 1 mean the safe set has holes.
        """
        lim = self.largest_safe_accel()
        predicted = self.actions[:, None, None, None] <= lim[None]
        agrees = np.all(predicted == self.safe, axis=0)
        v = self.viable
        return float(np.mean(agrees[v])) if v.any() else float("nan")


# ============================================================================
# Helpers
# ============================================================================


def make_evaluator(
    cfg: ExperimentConfig, dynamics: Dynamics, truth: MarkovRegimeModel
) -> MonteCarloEvaluator:
    return MonteCarloEvaluator(
        simulator=EpisodeSimulator(
            dynamics=dynamics, true_model=truth, max_steps=cfg.max_episode_steps
        ),
        sampler=InitialSampler(
            distance=cfg.init_distance,
            speed=cfg.init_speed,
            n_regimes=cfg.design_model.n_regimes,
        ),
        episodes=cfg.episodes,
        seed=cfg.seed,
    )


def _extent(grid: StateGrid) -> tuple[float, float, float, float]:
    return (
        float(grid.distance[0]),
        float(grid.distance[-1]),
        float(grid.speed[0]),
        float(grid.speed[-1]),
    )


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_largest_safe_accel(
    solved: dict[str, tuple[FloatArray, SafeActions]],
    names: tuple[str, ...],
    grid: StateGrid,
    decel: float,
    regime_names: tuple[str, ...],
    actions: FloatArray,
    out_dir: Path,
) -> Path:
    n_reg = len(regime_names)
    fig, axes = plt.subplots(
        len(names),
        n_reg,
        figsize=(4.0 * n_reg, 3.3 * len(names)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    cmap = matplotlib.colormaps["coolwarm"].copy()
    cmap.set_bad("0.85")  # grey: no safe action
    v = grid.speed
    bd, bv = v**2 / (2.0 * decel), v
    im = None
    for r, name in enumerate(names):
        lim = solved[name][1].largest_safe_accel()
        for m in range(n_reg):
            ax = axes[r, m]
            im = ax.imshow(
                np.ma.masked_invalid(lim[m]).T,
                origin="lower",
                extent=_extent(grid),
                aspect="auto",
                cmap=cmap,
                vmin=float(actions.min()),
                vmax=float(actions.max()),
            )
            ax.plot(bd, bv, "k--", lw=1)
            ax.set_title(f"{name} | {regime_names[m]}", fontsize=9)
            if r == len(names) - 1:
                ax.set_xlabel("distance d [m]")
            if m == 0:
                ax.set_ylabel("speed v [m/s]")
    if im is not None:
        fig.colorbar(
            im,
            ax=axes.ravel().tolist(),
            shrink=0.6,
            label="largest safe accel [m/s²]",
        )
    fig.suptitle("Largest safe acceleration (grey: no safe action)")
    return _save(fig, out_dir, "largest_safe_accel")


def plot_q_slices(
    solved: dict[str, tuple[FloatArray, SafeActions]],
    names: tuple[str, ...],
    problem: SafetyProblem,
    probes: tuple[tuple[float, float], ...],
    regime_names: tuple[str, ...],
    out_dir: Path,
) -> Path:
    n_reg = len(regime_names)
    fig, axes = plt.subplots(
        len(probes), n_reg, figsize=(4.0 * n_reg, 2.9 * len(probes)), squeeze=False
    )
    for r, (d, v) in enumerate(probes):
        i, j = problem.grid.nearest_index(np.array([d, v], dtype=np.float64))
        for m in range(n_reg):
            ax = axes[r, m]
            for name in names:
                q = solved[name][1].q[:, m, i, j]
                ax.plot(problem.actions, q, marker=".", label=name)
            ax.axhline(0.0, color="k", lw=0.8)
            ax.set_title(f"d={d:g} m, v={v:g} m/s | {regime_names[m]}", fontsize=8)
            ax.set_xlabel("acceleration a [m/s²]", fontsize=8)
    axes[0, 0].set_ylabel("Q(s, a)")
    axes[0, -1].legend(fontsize=7)
    fig.suptitle("Q(s, a) against acceleration: a is safe where Q >= 0")
    return _save(fig, out_dir, "q_slices")


# ============================================================================
# Experiment
# ============================================================================


def main() -> None:
    cfg = ExperimentConfig()
    grid = StateGrid(
        distance=np.linspace(*cfg.distance_bounds, cfg.n_distance),
        speed=np.linspace(*cfg.speed_bounds, cfg.n_speed),
    )
    dynamics = PointCarDynamics(dt=cfg.dt, v_max=cfg.v_max)
    margin = StoppingMargin(guaranteed_decel=cfg.guaranteed_decel)
    actions = np.linspace(*cfg.action_bounds, cfg.n_actions)
    problem = SafetyProblem(
        grid, dynamics, margin, cfg.design_model, actions, cfg.gamma
    )
    regime_names = cfg.design_model.regime_names
    out_dir = Path("figures_safe")

    risks: dict[str, RiskMeasure] = {"expected": ExpectedValue()}
    for lam in sorted(cfg.lambdas):
        risks[f"entropic lam={lam:g}"] = EntropicRisk(lam)
    risks["worst-case"] = WorstCase()

    # ---- solve and extract safe sets --------------------------------------
    lm = margin(grid.states())
    solved: dict[str, tuple[FloatArray, SafeActions]] = {}
    for name, risk in risks.items():
        v, iters, converged = problem.solve(risk, cfg.solver_tol, cfg.solver_max_iter)
        if not converged:
            print(f"WARNING: {name} did not converge in {iters} iterations")
        solved[name] = (v, SafeActions(actions, problem.q_table(risk, v)))

    ref_safe = solved["expected"][1].safe
    print(
        f"{'risk':<18}{'viable':>9}{'mean a_max':>12}{'safe pairs':>12}"
        f"{'upward':>9}{'disagree':>10}{'V<=l viol':>11}"
    )
    for name, (v, sa) in solved.items():
        viable = sa.viable
        a_max = sa.largest_safe_accel()
        safe_pairs = float(sa.safe[:, viable].mean()) if viable.any() else float("nan")
        disagree = float(np.mean(sa.safe != ref_safe))
        print(
            f"{name:<18}{viable.mean():>9.4f}{np.nanmean(a_max):>12.3f}"
            f"{safe_pairs:>12.3f}{sa.upward_closed_fraction():>9.4f}"
            f"{disagree:>10.4f}{float(np.max(v - lm)):>11.2e}"
        )

    # ---- closed-loop check under design and true models -------------------
    design_eval = make_evaluator(cfg, dynamics, cfg.design_model)
    true_eval = make_evaluator(cfg, dynamics, cfg.true_model)
    naive = ConstantPolicy(0.0)
    print(
        f"\n{'policy':<26}{'crash|design':>14}{'crash|true':>12}{'se':>8}{'mean v':>9}"
    )
    for label, policy in (("naive a=0", naive),):
        d = design_eval.evaluate(policy)
        t = true_eval.evaluate(policy)
        print(
            f"{label:<26}{d.crash_rate:>14.3f}{t.crash_rate:>12.3f}"
            f"{t.crash_se:>8.3f}{t.mean_speed:>9.2f}"
        )
    for name, (_, sa) in solved.items():
        for kind, idx in (
            ("greedy-safe", sa.greedy_index()),
            ("least-brake-safe", sa.least_braking_index()),
        ):
            pol = TabulatedPolicy(grid, actions, idx)
            d = design_eval.evaluate(pol)
            t = true_eval.evaluate(pol)
            print(
                f"{name + ' / ' + kind:<26}{d.crash_rate:>14.3f}"
                f"{t.crash_rate:>12.3f}{t.crash_se:>8.3f}{t.mean_speed:>9.2f}"
            )

    # ---- viability partitions and invariance -----------------------------
    plotter = SafetyPlotter(grid, cfg.guaranteed_decel, regime_names, out_dir)
    for name in ("expected", "entropic lam=2", "worst-case"):
        v, sa = solved[name]
        part = SafetyPartition.build(lm, v)
        slug = name.replace(" ", "_").replace("=", "")
        print(f"\n[{name}] viability fractions")
        for label, frac in part.fractions().items():
            print(f"  {label:<20} {frac:.4f}")
        op = RegimeSafetyOperator(
            grid, dynamics, margin, cfg.design_model, risks[name], actions, cfg.gamma
        )
        inv = invariance_report(op, part, sa.greedy_index())
        print(
            f"  invariance (greedy): {inv.fraction:.4f} "
            + f"({inv.transitions_checked} transitions, {inv.escapes} escapes)"
        )
        plotter.partition(part, f"Viability partition: {name}", f"partition_{slug}")
        plotter.values(v, f"Value V(s) and V=0 contour: {name}", f"value_{slug}")

    # ---- safe-action figures ---------------------------------------------
    names = ("expected", "entropic lam=2", "worst-case")
    plot_largest_safe_accel(
        solved, names, grid, cfg.guaranteed_decel, regime_names, actions, out_dir
    )
    probes = ((30.0, 15.0), (50.0, 20.0), (60.0, 10.0))
    plot_q_slices(solved, names, problem, probes, regime_names, out_dir)
    print(f"\nFigures written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
