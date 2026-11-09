"""
Entropic-risk safety Bellman operator for a 1-D point car in a Markov-regime
environment (dry / wet / icy), with design-model / true-model mismatch.

Regime-augmented operator with joint one-step outcomes (m', j) ~ Q_m:

    T V(s, m) = (1 - gamma) l(s) + gamma * max_a rho_m[ min{ l(s), V(m', f(s, a, w_j)) } ]
    Q_m(m', j) = P[m, m'] * D[m', j]
"""

# pyright: standard
# pyright: reportAny = false
# pyright: reportExplicitAny = false
# pyright: reportUnusedParameter = false

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, final

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

matplotlib.use("Agg")  # Headless: write PNGs, no window

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.intp]
type BoolArray = NDArray[np.bool_]


# ============================================================================
# Stochastic environment: Markov regime with regime-dependent disturbances
# ============================================================================


@dataclass(frozen=True, slots=True)
class MarkovRegimeModel:
    """Regime chain P and regime-dependent disturbance laws on a shared support."""

    regime_names: tuple[str, ...]
    transition: FloatArray  # (K, K): row m is P(m' | m)
    disturbance_values: FloatArray  # (J,)
    disturbance_probs: FloatArray  # (K, J): row m' is D(w | m')

    def __post_init__(self) -> None:
        k = len(self.regime_names)
        j = self.disturbance_values.size
        if self.disturbance_values.ndim != 1:
            raise ValueError("disturbance_values must be 1-D")
        if self.transition.shape != (k, k) or self.disturbance_probs.shape != (k, j):
            raise ValueError("transition must be (K, K) and disturbance_probs (K, J)")
        if np.any(self.transition <= 0.0) or np.any(self.disturbance_probs <= 0.0):
            raise ValueError("all probabilities must be strictly positive")
        if not (
            np.allclose(self.transition.sum(axis=1), 1.0)
            and np.allclose(self.disturbance_probs.sum(axis=1), 1.0)
        ):
            raise ValueError("each probability row must sum to one")

    @property
    def n_regimes(self) -> int:
        return len(self.regime_names)

    def joint_probs(self) -> FloatArray:
        """Q[m, m' * J + j] = P[m, m'] * D[m', j]; shape (K, K*J)."""
        joint = (
            self.transition[:, :, np.newaxis] * self.disturbance_probs[np.newaxis, :, :]
        )
        return joint.reshape(self.n_regimes, -1)

    def sample_step(self, regime: int, rng: np.random.Generator) -> tuple[int, float]:
        next_regime = int(rng.choice(self.n_regimes, p=self.transition[regime]))
        w = float(
            rng.choice(self.disturbance_values, p=self.disturbance_probs[next_regime])
        )
        return next_regime, w


class RegimeCatalog:
    """Design (nominal) and true (ambiguous) models. The true model has more ice."""

    @staticmethod
    def design() -> MarkovRegimeModel:
        return MarkovRegimeModel(
            regime_names=("dry", "wet", "icy"),
            transition=np.array(
                [[0.90, 0.08, 0.02], [0.20, 0.70, 0.10], [0.10, 0.30, 0.60]]
            ),
            disturbance_values=np.array([-1.0, 0.0, 1.5, 3.0]),
            disturbance_probs=np.array(
                [
                    [0.10, 0.80, 0.09, 0.01],
                    [0.05, 0.40, 0.40, 0.15],
                    [0.01, 0.09, 0.40, 0.50],
                ]
            ),
        )

    @staticmethod
    def ambiguous() -> MarkovRegimeModel:
        return MarkovRegimeModel(
            regime_names=("dry", "wet", "icy"),
            transition=np.array(
                [[0.85, 0.10, 0.05], [0.15, 0.65, 0.20], [0.05, 0.25, 0.70]]
            ),
            disturbance_values=np.array([-1.0, 0.0, 1.5, 3.0]),
            disturbance_probs=np.array(
                [
                    [0.10, 0.80, 0.09, 0.01],
                    [0.05, 0.40, 0.40, 0.15],
                    [0.01, 0.05, 0.34, 0.60],
                ]
            ),
        )


# ============================================================================
# Dynamics and safety margin
# ============================================================================


class Dynamics(Protocol):
    def step(
        self, state: FloatArray, accel: float, disturbance: float
    ) -> FloatArray: ...


@dataclass(frozen=True, slots=True)
class PointCarDynamics:
    dt: float
    v_max: float

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.v_max <= 0.0:
            raise ValueError("dt and v_max must be positive")

    def step(self, state: FloatArray, accel: float, disturbance: float) -> FloatArray:
        dist = state[..., 0]
        speed = state[..., 1]
        next_dist = dist - speed * self.dt
        next_speed = np.clip(speed + (accel + disturbance) * self.dt, 0.0, self.v_max)
        return np.stack([next_dist, next_speed], axis=-1)


class SafetyMargin(Protocol):
    def __call__(self, state: FloatArray) -> FloatArray: ...


@dataclass(frozen=True, slots=True)
class StoppingMargin:
    """Distance left after braking at the guaranteed deceleration."""

    guaranteed_decel: float

    def __post_init__(self) -> None:
        if self.guaranteed_decel <= 0.0:
            raise ValueError("guaranteed_decel must be positive")

    def __call__(self, state: FloatArray) -> FloatArray:
        return state[..., 0] - state[..., 1] ** 2 / (2.0 * self.guaranteed_decel)


# ============================================================================
# Risk measures (payoff convention: larger is better)
# ============================================================================


class RiskMeasure(Protocol):
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        """payoffs: (N, *S); probs: (N,) strictly positive; returns (*S)."""
        ...


@dataclass(frozen=True, slots=True)
class ExpectedValue:
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        return np.tensordot(probs, payoffs, axes=(0, 0))


@dataclass(frozen=True, slots=True)
class WorstCase:
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        return payoffs.min(axis=0)


@dataclass(frozen=True, slots=True)
class EntropicRisk:
    """rho_lam[X] = -(1/lam) ln E exp(-lam X) = min_Q { E_Q X + KL(Q||P)/lam }."""

    lam: float

    def __post_init__(self) -> None:
        if self.lam <= 0.0:
            raise ValueError(
                "lam must be positive; use ExpectedValue or WorstCase for limits"
            )

    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        log_w = np.log(probs).reshape((-1,) + (1,) * (payoffs.ndim - 1))
        return -logsumexp(log_w - self.lam * payoffs, axis=0) / self.lam


# ============================================================================
# Grid and regime-indexed value function
# ============================================================================


@dataclass(frozen=True, slots=True)
class StateGrid:
    distance: FloatArray
    speed: FloatArray

    @property
    def shape(self) -> tuple[int, int]:
        return (self.distance.size, self.speed.size)

    def states(self) -> FloatArray:
        d, v = np.meshgrid(self.distance, self.speed, indexing="ij")
        return np.stack([d, v], axis=-1)

    def clip(self, states: FloatArray) -> FloatArray:
        return np.stack(
            [
                np.clip(states[..., 0], self.distance[0], self.distance[-1]),
                np.clip(states[..., 1], self.speed[0], self.speed[-1]),
            ],
            axis=-1,
        )

    def nearest_index(self, state: FloatArray) -> tuple[int, int]:
        d_step = self.distance[1] - self.distance[0]
        v_step = self.speed[1] - self.speed[0]
        i = int(
            np.clip(
                round((state[0] - self.distance[0]) / d_step), 0, self.distance.size - 1
            )
        )
        j = int(
            np.clip(round((state[1] - self.speed[0]) / v_step), 0, self.speed.size - 1)
        )
        return i, j


@final
class RegimeValueFunction:
    """Tabulated V_m(s) for every regime m, multilinear in s."""

    def __init__(self, grid: StateGrid, tables: FloatArray) -> None:
        if tables.shape[1:] != grid.shape:
            raise ValueError(
                f"tables trailing shape {tables.shape[1:]} != grid {grid.shape}"
            )
        self._grid = grid
        self._tables = tables
        self._interps = tuple(
            RegularGridInterpolator((grid.distance, grid.speed), t) for t in tables
        )

    @classmethod
    def from_margin(
        cls, grid: StateGrid, margin: SafetyMargin, n_regimes: int
    ) -> RegimeValueFunction:
        base = margin(grid.states())
        return cls(grid, np.broadcast_to(base, (n_regimes, *grid.shape)).copy())

    @property
    def tables(self) -> FloatArray:
        return self._tables

    def __call__(self, states: FloatArray) -> FloatArray:
        """Returns shape (K, *states.shape[:-1])."""
        flat = self._grid.clip(states).reshape(-1, 2)
        out = [
            np.asarray(interp(flat)).reshape(states.shape[:-1])
            for interp in self._interps
        ]
        return np.stack(out)


# ============================================================================
# Regime-augmented Bellman operator
# ============================================================================


@dataclass(frozen=True, slots=True)
class RegimeSafetyOperator:
    grid: StateGrid
    dynamics: Dynamics
    margin: SafetyMargin
    model: MarkovRegimeModel
    risk: RiskMeasure
    actions: FloatArray
    gamma: float

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if self.actions.ndim != 1 or self.actions.size == 0:
            raise ValueError("actions must be a non-empty 1-D array")

    def payoffs(
        self, states: FloatArray, value: RegimeValueFunction, accel: float
    ) -> FloatArray:
        """min{l(s), V_{m'}(f(s, a, w_j))} for all (m', j); shape (K*J, *S)."""
        here = self.margin(states)
        per_disturbance = [
            np.minimum(here, value(self.dynamics.step(states, accel, float(w))))
            for w in self.model.disturbance_values
        ]
        stacked = np.stack(per_disturbance, axis=1)  # (K, J, *S)
        return stacked.reshape((-1, *states.shape[:-1]))

    def q_values(self, states: FloatArray, value: RegimeValueFunction) -> FloatArray:
        """Shape (n_actions, K, *S): risk-aggregated payoff per action and current regime."""
        joint = self.model.joint_probs()
        rows: list[FloatArray] = []
        for accel in self.actions:
            pay = self.payoffs(states, value, float(accel))
            per_regime = [
                self.risk.aggregate(pay, joint[m]) for m in range(self.model.n_regimes)
            ]
            rows.append(np.stack(per_regime))
        return np.stack(rows)

    def apply(self, value: RegimeValueFunction) -> FloatArray:
        states = self.grid.states()
        q_max = self.q_values(states, value).max(axis=0)
        return (1.0 - self.gamma) * self.margin(states) + self.gamma * q_max


@dataclass(frozen=True, slots=True)
class GreedyMap:
    """Action-index table over the grid, shape (K, Nd, Nv)."""

    operator: RegimeSafetyOperator
    value: RegimeValueFunction

    def action_indices(self) -> IntArray:
        q = self.operator.q_values(self.operator.grid.states(), self.value)
        return np.argmax(q, axis=0)


# ============================================================================
# Solver
# ============================================================================


@dataclass(frozen=True, slots=True)
class SolveReport:
    value: RegimeValueFunction
    iterations: int
    residuals: tuple[float, ...]
    converged: bool


@dataclass(frozen=True, slots=True)
class ValueIterationSolver:
    operator: RegimeSafetyOperator
    tol: float = 1e-6
    max_iter: int = 2000

    def solve(self, initial: RegimeValueFunction) -> SolveReport:
        value = initial
        residuals: list[float] = []
        for k in range(1, self.max_iter + 1):
            tables = self.operator.apply(value)
            residual = float(np.max(np.abs(tables - value.tables)))
            residuals.append(residual)
            value = RegimeValueFunction(self.operator.grid, tables)
            if residual < self.tol:
                return SolveReport(value, k, tuple(residuals), converged=True)
        return SolveReport(value, self.max_iter, tuple(residuals), converged=False)


# ============================================================================
# Policies
# ============================================================================


class Policy(Protocol):
    def act(self, state: FloatArray, regime: int) -> float: ...


@dataclass(frozen=True, slots=True)
class ConstantPolicy:
    accel: float

    def act(self, state: FloatArray, regime: int) -> float:
        return self.accel


@dataclass(frozen=True, slots=True)
class TabulatedPolicy:
    """Nearest-grid lookup into a precomputed greedy action table."""

    grid: StateGrid
    actions: FloatArray
    table: IntArray

    def act(self, state: FloatArray, regime: int) -> float:
        i, j = self.grid.nearest_index(state)
        return float(self.actions[self.table[regime, i, j]])


# ============================================================================
# Viability
# ============================================================================


@dataclass(frozen=True, slots=True)
class ViableSet:
    """
    Tabulated viable set Omega_m = {s : V_m(s) >= 0} for each regime m.

    Convention: margin l(s) >= 0 is safe. V_m(s) >= 0 means the design-model
    policy keeps the entropic-discounted minimum margin nonnegative from (s, m).
    This is a numerical proxy for the viability kernel; see the notes for the
    exact (existential) definition and its open equivalence.
    """

    grid: StateGrid
    mask: NDArray[np.bool_]  # shape (K, Nd, Nv)

    @classmethod
    def from_value(
        cls, value: RegimeValueFunction, grid: StateGrid, tol: float = 0.0
    ) -> ViableSet:
        return cls(grid=grid, mask=value.tables >= -tol)

    def contains(self, state: FloatArray, regime: int) -> bool:
        i, j = self.grid.nearest_index(state)
        return bool(self.mask[regime, i, j])

    def fraction(self) -> float:
        return float(np.mean(self.mask))


@dataclass(frozen=True, slots=True)
class InvarianceAudit:
    """
    For each viable (s, m) and the greedy action, check that every
    disturbance branch lands in the viable set (nearest-grid lookup).

    Reports the fraction of viable states whose greedy action is kernel-preserving
    against all branches of the design model. A value near 1 is evidence of
    forward invariance on the grid; a value below 1 identifies escape branches.
    """

    operator: RegimeSafetyOperator
    viable: ViableSet
    greedy: IntArray  # shape (K, Nd, Nv)

    def preserving_fraction(self) -> float:
        op = self.operator
        grid = op.grid
        ok = 0
        total = 0
        for m in range(op.model.n_regimes):
            for i in range(grid.distance.size):
                for j in range(grid.speed.size):
                    if not self.viable.mask[m, i, j]:
                        continue
                    total += 1
                    s = np.array([grid.distance[i], grid.speed[j]], dtype=np.float64)
                    a = float(op.actions[self.greedy[m, i, j]])
                    preserved = True
                    for mp in range(op.model.n_regimes):
                        if op.model.transition[m, mp] <= 0.0:
                            continue
                        for w in op.model.disturbance_values:
                            nxt = op.dynamics.step(s, a, float(w))
                            if not self.viable.contains(nxt, mp):
                                preserved = False
                                break
                        if not preserved:
                            break
                    ok += int(preserved)
        return ok / total if total else float("nan")


@dataclass(frozen=True, slots=True)
class ViabilityCertificate:
    """
    Numerical version of the notes' beta -> infinity test.

    For a fixed state-regime, compute the entropic value of the one-step payoff
    under the design model for increasing lam, and report its sign trend.
    lim_{lam->inf} E_lam = ess inf, so a value that stays negative as lam grows
    indicates an unsafe combination in the sense of the notes.
    """

    operator: RegimeSafetyOperator
    value: RegimeValueFunction
    lams: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)

    def sign_profile(self, accel: float) -> FloatArray:
        states = self.operator.grid.states()
        pay = self.operator.payoffs(states, self.value, accel)
        joint = self.operator.model.joint_probs()
        rows: list[FloatArray] = []
        for lam in self.lams:
            per_regime = [
                EntropicRisk(lam).aggregate(pay, joint[m])
                for m in range(self.operator.model.n_regimes)
            ]
            rows.append(np.stack(per_regime))
        return np.stack(rows)  # (len(lams), K, Nd, Nv)

    def unsafe_fraction_limit(self, accel: float) -> float:
        """Fraction of (m, s) where the largest-lam entropic value is negative."""
        prof = self.sign_profile(accel)
        return float(np.mean(prof[-1] < 0.0))  # pyright: ignore[reportUnknownArgumentType]


# ============================================================================
# Simulation (true environment, possibly different from the design model)
# ============================================================================


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    crashed: bool
    mean_speed: float


@dataclass(frozen=True, slots=True)
class EpisodeSimulator:
    dynamics: Dynamics
    true_model: MarkovRegimeModel
    max_steps: int = 400
    stop_speed: float = 1e-6

    def run(
        self, policy: Policy, state0: FloatArray, regime0: int, rng: np.random.Generator
    ) -> EpisodeOutcome:
        state = np.array(state0, dtype=np.float64)
        regime = regime0
        speeds: list[float] = []
        for _ in range(self.max_steps):
            if state[0] <= 0.0 or state[1] <= self.stop_speed:
                break
            speeds.append(float(state[1]))
            accel = policy.act(state, regime)
            regime, w = self.true_model.sample_step(regime, rng)
            state = self.dynamics.step(state, accel, w)
        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        return EpisodeOutcome(crashed=bool(state[0] <= 0.0), mean_speed=mean_speed)


@dataclass(frozen=True, slots=True)
class InitialSampler:
    distance: tuple[float, float]
    speed: tuple[float, float]
    n_regimes: int

    def sample(self, rng: np.random.Generator) -> tuple[FloatArray, int]:
        state = np.array(
            [rng.uniform(*self.distance), rng.uniform(*self.speed)], dtype=np.float64
        )
        return state, int(rng.integers(self.n_regimes))


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    crash_rate: float
    crash_se: float
    mean_speed: float


@dataclass(frozen=True, slots=True)
class MonteCarloEvaluator:
    """Per-episode seeding gives common random numbers across policies."""

    simulator: EpisodeSimulator
    sampler: InitialSampler
    episodes: int
    seed: int

    def evaluate(self, policy: Policy) -> EvaluationSummary:
        outcomes: list[EpisodeOutcome] = []
        for i in range(self.episodes):
            rng = np.random.default_rng((self.seed, i))
            state0, regime0 = self.sampler.sample(rng)
            outcomes.append(self.simulator.run(policy, state0, regime0, rng))
        p = float(np.mean([o.crashed for o in outcomes]))
        return EvaluationSummary(
            crash_rate=p,
            crash_se=float(np.sqrt(p * (1.0 - p) / self.episodes)),
            mean_speed=float(np.mean([o.mean_speed for o in outcomes])),
        )


# ============================================================================
# Audits
# ============================================================================


@dataclass(frozen=True, slots=True)
class ContractionAudit:
    gamma: float
    empirical_modulus: float

    @property
    def holds(self) -> bool:
        return self.empirical_modulus <= self.gamma + 1e-9


@dataclass(frozen=True, slots=True)
class ContractionAuditor:
    """Random-pair sup-norm test. Necessary, not sufficient."""

    operator: RegimeSafetyOperator
    pairs: int = 10
    scale: float = 5.0
    seed: int = 0

    def run(self) -> ContractionAudit:
        rng = np.random.default_rng(self.seed)
        grid = self.operator.grid
        base = self.operator.margin(grid.states())
        shape = (self.operator.model.n_regimes, *grid.shape)
        modulus = 0.0
        for _ in range(self.pairs):
            v = RegimeValueFunction(grid, base + rng.normal(0.0, self.scale, shape))
            w = RegimeValueFunction(grid, base + rng.normal(0.0, self.scale, shape))
            num = float(np.max(np.abs(self.operator.apply(v) - self.operator.apply(w))))
            den = float(np.max(np.abs(v.tables - w.tables)))
            modulus = max(modulus, num / den)
        return ContractionAudit(gamma=self.operator.gamma, empirical_modulus=modulus)


@dataclass(frozen=True, slots=True)
class OrderAudit:
    tol: float = 1e-4

    def holds(self, upper: RegimeValueFunction, lower: RegimeValueFunction) -> bool:
        return bool(np.all(lower.tables <= upper.tables + self.tol))


@dataclass(frozen=True, slots=True)
class DualityAudit:
    """
    One-step certificate: E_true[X] >= rho_lam^design[X] - KL(true || design) / lam.
    Returns the largest violation over states; holds when it is <= tol.
    """

    lam: float
    tol: float = 1e-9

    def max_violation(
        self, payoffs: FloatArray, design: FloatArray, truth: FloatArray
    ) -> float:
        rho = EntropicRisk(self.lam).aggregate(payoffs, design)
        expect_true = np.tensordot(truth, payoffs, axes=(0, 0))
        kl = float(np.sum(truth * np.log(truth / design)))
        return float(np.max(rho - kl / self.lam - expect_true))

    def holds(self, violation: float) -> bool:
        return violation <= self.tol


# ============================================================================
# Viability partition, diagnostics, and plotting
# ============================================================================

UNSAFE, SAFE_NOT_VIABLE, VIABLE = 0, 1, 2


@dataclass(frozen=True, slots=True)
class SafetyPartition:
    """Per-regime partition of the grid.

    margin_unsafe   : l(s) < 0
    safe_not_viable : l(s) >= 0 and V(s) < 0   (safe now, not kept safe)
    viable          : V(s) >= 0                (viable under the computed policy)
    """

    margin: FloatArray  # (Nd, Nv), broadcast over regimes
    value: FloatArray  # (K, Nd, Nv)
    margin_unsafe: BoolArray
    safe_not_viable: BoolArray
    viable: BoolArray

    @classmethod
    def build(
        cls, margin: FloatArray, value: FloatArray, tol: float = 0.0
    ) -> SafetyPartition:
        lm = np.broadcast_to(margin, value.shape)
        viable = value >= -tol
        margin_unsafe = lm < 0.0
        safe_not_viable = (~margin_unsafe) & (~viable)
        return cls(margin, value, margin_unsafe, safe_not_viable, viable)

    def labels(self) -> IntArray:
        out = np.full(self.value.shape, SAFE_NOT_VIABLE, dtype=np.intp)
        out[self.margin_unsafe] = UNSAFE
        out[self.viable] = VIABLE
        return out

    def bound_violation(self) -> float:
        """max(V - l). Theory says <= 0; a positive value flags a bug or tolerance issue."""
        lm = np.broadcast_to(self.margin, self.value.shape)
        return float(np.max(self.value - lm))

    def near_margin_curve(self, d_step: float) -> float:
        """Fraction of safe-not-viable states within one grid cell of l = 0.

        Large fraction => likely discretisation. Small => genuinely doomed states.
        """
        lm = np.broadcast_to(self.margin, self.value.shape)
        if not self.safe_not_viable.any():
            return float("nan")
        near = self.safe_not_viable & (lm < d_step)
        return float(near.sum() / self.safe_not_viable.sum())

    def fractions(self) -> dict[str, float]:
        n = float(self.value.size)
        return {
            "unsafe (margin<0)": float(self.margin_unsafe.sum() / n),
            "safe, not viable": float(self.safe_not_viable.sum() / n),
            "viable": float(self.viable.sum() / n),
        }


@dataclass(frozen=True, slots=True)
class InvarianceReport:
    """Counts transitions checked, so the invariance result cannot be vacuous."""

    preserved_states: int
    viable_states: int
    transitions_checked: int
    escapes: int

    @property
    def fraction(self) -> float:
        return (
            self.preserved_states / self.viable_states
            if self.viable_states
            else float("nan")
        )


def invariance_report(
    operator: RegimeSafetyOperator, partition: SafetyPartition, greedy: IntArray
) -> InvarianceReport:
    grid = operator.grid
    K = operator.model.n_regimes
    preserved = viable_n = checked = escapes = 0
    for m in range(K):
        for i, j in zip(*np.nonzero(partition.viable[m])):
            viable_n += 1
            s = np.array([grid.distance[i], grid.speed[j]], dtype=np.float64)
            a = float(operator.actions[greedy[m, i, j]])
            ok = True
            for mp in range(K):
                for w in operator.model.disturbance_values:
                    checked += 1
                    nxt = operator.dynamics.step(s, a, float(w))
                    ii, jj = grid.nearest_index(nxt)
                    if not partition.viable[mp, ii, jj]:
                        escapes += 1
                        ok = False
            preserved += int(ok)
    return InvarianceReport(preserved, viable_n, checked, escapes)


@dataclass(frozen=True, slots=True)
class SafetyPlotter:
    grid: StateGrid
    guaranteed_decel: float
    regime_names: tuple[str, ...]
    out_dir: Path

    def _extent(self) -> tuple[float, float, float, float]:
        return (
            float(self.grid.distance[0]),
            float(self.grid.distance[-1]),
            float(self.grid.speed[0]),
            float(self.grid.speed[-1]),
        )

    def _margin_curve(self) -> tuple[FloatArray, FloatArray]:
        v = self.grid.speed
        return v**2 / (2.0 * self.guaranteed_decel), v

    def _save(self, fig: plt.Figure, name: str) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def partition(self, part: SafetyPartition, title: str, name: str) -> Path:
        labels = part.labels()
        cmap = ListedColormap(["#d62728", "#ff7f0e", "#2ca02c"])
        K = labels.shape[0]
        fig, axes = plt.subplots(1, K, figsize=(4.6 * K, 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        bd, bv = self._margin_curve()
        for m, ax in enumerate(axes):
            ax.imshow(
                labels[m].T,  # rows = speed, columns = distance
                origin="lower",
                extent=self._extent(),
                aspect="auto",
                cmap=cmap,
                vmin=0,
                vmax=2,
                interpolation="nearest",
            )
            ax.plot(bd, bv, "k--", lw=1)
            ax.set(title=self.regime_names[m], xlabel="distance d [m]")
        axes[0].set_ylabel("speed v [m/s]")
        handles = [
            Patch(color="#d62728", label="margin-unsafe"),
            Patch(color="#ff7f0e", label="safe, not viable"),
            Patch(color="#2ca02c", label="viable"),
        ]
        axes[-1].legend(handles=handles, loc="upper right", fontsize=8)
        fig.suptitle(title)
        return self._save(fig, name)

    def values(self, value: FloatArray, title: str, name: str) -> Path:
        K = value.shape[0]
        fig, axes = plt.subplots(1, K, figsize=(4.6 * K, 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        vmax = float(np.max(np.abs(value)))
        for m, ax in enumerate(axes):
            im = ax.imshow(
                value[m].T,
                origin="lower",
                extent=self._extent(),
                aspect="auto",
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
            )
            d = self.grid.distance
            v = self.grid.speed
            ax.contour(d, v, value[m].T, levels=[0.0], colors="k", linewidths=1.2)
            ax.set(title=self.regime_names[m], xlabel="distance d [m]")
        axes[0].set_ylabel("speed v [m/s]")
        fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="V (margin units)")
        fig.suptitle(title)
        return self._save(fig, name)

    def policy(
        self, actions: FloatArray, table: IntArray, title: str, name: str
    ) -> Path:
        accel = actions[table]
        K = accel.shape[0]
        fig, axes = plt.subplots(1, K, figsize=(4.6 * K, 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for m, ax in enumerate(axes):
            im = ax.imshow(
                accel[m].T,
                origin="lower",
                extent=self._extent(),
                aspect="auto",
                cmap="coolwarm",
                vmin=float(actions.min()),
                vmax=float(actions.max()),
            )
            ax.set(title=self.regime_names[m], xlabel="distance d [m]")
        axes[0].set_ylabel("speed v [m/s]")
        fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="greedy accel [m/s²]")
        fig.suptitle(title)
        return self._save(fig, name)


def report_viability(
    *,
    grid: StateGrid,
    margin: StoppingMargin,
    operator_for: Callable[[RiskMeasure], RegimeSafetyOperator],
    risks: dict[str, RiskMeasure],
    reports: dict[str, SolveReport],
    maps: dict[str, IntArray],
    regime_names: tuple[str, ...],
    guaranteed_decel: float,
    out_dir: Path,
    names: tuple[str, ...] = ("expected", "entropic lam=2", "worst-case"),
) -> None:
    plotter = SafetyPlotter(grid, guaranteed_decel, regime_names, out_dir)
    lm = margin(grid.states())
    d_step = float(grid.distance[1] - grid.distance[0])
    for name in names:
        V = reports[name].value.tables
        part = SafetyPartition.build(lm, V)
        slug = name.replace(" ", "_").replace("=", "")
        print(
            f"\n[{name}]  V <= l violation (should be <= 0): {part.bound_violation():.2e}"
        )
        for label, frac in part.fractions().items():
            print(f"  {label:<20} {frac:.4f}")
        print(
            "  safe-not-viable within one grid cell of l=0: "
            f"{part.near_margin_curve(d_step):.3f}"
        )
        inv = invariance_report(operator_for(risks[name]), part, maps[name])
        print(
            f"  invariance: {inv.fraction:.4f} "
            f"({inv.preserved_states}/{inv.viable_states} viable states, "
            f"{inv.transitions_checked} transitions, {inv.escapes} escapes)"
        )
        plotter.partition(part, f"Viability partition: {name}", f"partition_{slug}")
        plotter.values(V, f"Value V(s) and V=0 contour: {name}", f"value_{slug}")
        plotter.policy(
            operator_for(risks[name]).actions,
            maps[name],
            f"Greedy policy: {name}",
            f"policy_{slug}",
        )


# ============================================================================
# Experiment
# ============================================================================


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    dt: float = 0.1
    v_max: float = 30.0
    gamma: float = 0.95
    guaranteed_decel: float = 4.0
    distance_bounds: tuple[float, float] = (-2.0, 80.0)
    n_distance: int = 121
    speed_bounds: tuple[float, float] = (0.0, 30.0)
    n_speed: int = 41
    action_bounds: tuple[float, float] = (-7.0, 3.0)
    n_actions: int = 17
    lambdas: tuple[float, ...] = (0.5, 2.0, 10.0, 1000.0)
    init_distance: tuple[float, float] = (30.0, 70.0)
    init_speed: tuple[float, float] = (10.0, 25.0)
    episodes: int = 1000
    max_episode_steps: int = 400
    seed: int = 1
    solver_tol: float = 1e-6
    solver_max_iter: int = 2000
    design_model: MarkovRegimeModel = field(default_factory=RegimeCatalog.design)
    true_model: MarkovRegimeModel = field(default_factory=RegimeCatalog.ambiguous)


@final
class ExperimentRunner:
    def __init__(self, config: ExperimentConfig) -> None:
        self._cfg = config
        self._dynamics = PointCarDynamics(dt=config.dt, v_max=config.v_max)
        self._margin = StoppingMargin(guaranteed_decel=config.guaranteed_decel)
        self._grid = StateGrid(
            distance=np.linspace(*config.distance_bounds, config.n_distance),
            speed=np.linspace(*config.speed_bounds, config.n_speed),
        )
        self._actions = np.linspace(*config.action_bounds, config.n_actions)

    def _operator(self, risk: RiskMeasure) -> RegimeSafetyOperator:
        """The controller always plans with the design model."""
        return RegimeSafetyOperator(
            grid=self._grid,
            dynamics=self._dynamics,
            margin=self._margin,
            model=self._cfg.design_model,
            risk=risk,
            actions=self._actions,
            gamma=self._cfg.gamma,
        )

    def _solve(self, risk: RiskMeasure) -> SolveReport:
        solver = ValueIterationSolver(
            self._operator(risk),
            tol=self._cfg.solver_tol,
            max_iter=self._cfg.solver_max_iter,
        )
        initial = RegimeValueFunction.from_margin(
            self._grid, self._margin, self._cfg.design_model.n_regimes
        )
        return solver.solve(initial)

    def _risks(self) -> dict[str, RiskMeasure]:
        risks: dict[str, RiskMeasure] = {"expected": ExpectedValue()}
        for lam in sorted(self._cfg.lambdas):
            risks[f"entropic lam={lam:g}"] = EntropicRisk(lam)
        risks["worst-case"] = WorstCase()
        return risks

    def _evaluator(self, truth: MarkovRegimeModel) -> MonteCarloEvaluator:
        return MonteCarloEvaluator(
            simulator=EpisodeSimulator(
                dynamics=self._dynamics,
                true_model=truth,
                max_steps=self._cfg.max_episode_steps,
            ),
            sampler=InitialSampler(
                distance=self._cfg.init_distance,
                speed=self._cfg.init_speed,
                n_regimes=self._cfg.design_model.n_regimes,
            ),
            episodes=self._cfg.episodes,
            seed=self._cfg.seed,
        )

    def run(self) -> None:
        risks = self._risks()
        reports = {name: self._solve(risk) for name, risk in risks.items()}
        maps: dict[str, IntArray] = {
            name: GreedyMap(self._operator(risk), reports[name].value).action_indices()
            for name, risk in risks.items()
        }

        policies: dict[str, Policy] = {"naive a=0": ConstantPolicy(0.0)}
        policies.update(
            {
                name: TabulatedPolicy(self._grid, self._actions, table)
                for name, table in maps.items()
            }
        )

        design_eval = self._evaluator(self._cfg.design_model)
        true_eval = self._evaluator(self._cfg.true_model)

        print(
            f"{'policy':<18}{'iters':>7}{'crash|design':>14}{'crash|true':>12}"
            + f"{'se':>8}{'mean v':>9}{'vs expected':>13}"
        )
        for name, policy in policies.items():
            d = design_eval.evaluate(policy)
            t = true_eval.evaluate(policy)
            iters = f"{reports[name].iterations}" if name in reports else "-"
            disagree = (
                f"{np.mean(maps[name] != maps['expected']):.3f}"
                if name in maps
                else "-"
            )
            print(
                f"{name:<18}{iters:>7}{d.crash_rate:>14.3f}{t.crash_rate:>12.3f}"
                + f"{t.crash_se:>8.3f}{t.mean_speed:>9.2f}{disagree:>13}"
            )

        print("\nContraction audit (empirical sup-norm modulus vs gamma):")
        for name, risk in risks.items():
            audit: Any = ContractionAuditor(self._operator(risk)).run()
            print(
                f"  {name:<18} modulus={audit.empirical_modulus:.4f}  holds={audit.holds}"
            )

        print("\nOrder chain on value tables (expected >= entropic asc >= worst-case):")
        names = list(risks)
        order = OrderAudit()
        for upper, lower in itertools.pairwise(names):
            ok = order.holds(reports[upper].value, reports[lower].value)
            print(f"  {upper} >= {lower}: {ok}")

        print("\nOne-step duality certificate, max violation (<= 0 means it holds):")
        states = self._grid.states()
        design_q = self._cfg.design_model.joint_probs()
        true_q = self._cfg.true_model.joint_probs()
        for lam in self._cfg.lambdas:
            name = f"entropic lam={lam:g}"
            pay = self._operator(EntropicRisk(lam)).payoffs(
                states, reports[name].value, accel=0.0
            )
            audit = DualityAudit(lam)
            worst = max(
                audit.max_violation(pay, design_q[m], true_q[m])
                for m in range(self._cfg.design_model.n_regimes)
            )
            print(f"  {name:<18} violation={worst:.2e}  holds={audit.holds(worst)}")

        print("\nViability (regime-wise, design-model greedy):")
        ref = reports["entropic lam=2"].value
        viable = (
            ViableSet.from_value(ref.tables and ref, self._grid)
            if False
            else ViableSet.from_value(ref, self._grid)
        )
        print(f"  viable fraction: {viable.fraction():.4f}")
        greedy = maps["entropic lam=2"]
        inv = InvarianceAudit(self._operator(EntropicRisk(2.0)), viable, greedy)
        print(f"  forward-invariance (greedy, grid): {inv.preserving_fraction():.4f}")
        cert = ViabilityCertificate(self._operator(EntropicRisk(2.0)), ref)
        print(f"  unsafe fraction at large lam: {cert.unsafe_fraction_limit(0.0):.4f}")

        report_viability(
            grid=self._grid,
            margin=self._margin,
            operator_for=self._operator,
            risks=risks,
            reports=reports,
            maps=maps,
            regime_names=self._cfg.design_model.regime_names,
            guaranteed_decel=self._cfg.guaranteed_decel,
            out_dir=Path("figures"),
        )


if __name__ == "__main__":
    ExperimentRunner(ExperimentConfig()).run()
