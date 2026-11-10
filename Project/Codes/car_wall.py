"""
Point car approaching a wall: gymnasium-style safety env, finite disturbance
model, entropic / expected / worst-case value iteration on a grid, robust and
probabilistic viability, and two restrictions of the Bellman operator to the
viable set (Approach A: flagged risk schedule; Approach B: two-timescale).

Successor states are evaluated on the grid through a `Lookup`:
    NearestLookup  - snap to the nearest node (weight 1)
    LinearLookup   - bilinear interpolation over the 4 surrounding nodes

State    s = (d, v)   distance to wall [m], speed [m/s]
Control  a            acceleration [m/s^2]
Disturb. w            additive acceleration disturbance, finite support
Margin   l(s) = d - v^2 / (2 * a_brake)     braking distance to the wall
Unsafe   U = {s : l(s) < 0}                 crash = {d <= 0}

Payoff convention: larger is better. l >= 0 is safe.

Value (fixed risk):  V(s) = (1 - g) l(s) + g max_a rho[ min{ l(s), V(f(s,a,w)) } ]
Viability:           W(s) = 1{l(s) >= 0} * max_a agg_w W(f(s,a,w))
                        agg = min over w  -> robust viability     (threshold 1)
                        agg = E over w    -> probabilistic viability (threshold 1 - delta)
where f(...) is evaluated through the chosen Lookup.
"""

# pyright: standard

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.random._generator import Generator
from numpy.typing import NDArray
from scipy.special import logsumexp

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.intp]
type BoolArray = NDArray[np.bool_]

# Sentinel payoff for forbidden actions, in margin units. Finite so that the
# entropic risk (logsumexp) stays well defined.
FLOOR: float = -1.0e4
_TOL_IN: float = 1e-9  # slack for "W >= threshold" comparisons


# ============================================================================
# Dynamics
# ============================================================================


class Dynamics(ABC):
    @abstractmethod
    def step(self, state: FloatArray, accel: float, disturbance: float) -> FloatArray:
        """Vectorised over leading dims: state has shape (..., 2)."""


@dataclass(frozen=True, slots=True)
class PointCarDynamics(Dynamics):
    dt: float
    v_max: float

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.v_max <= 0.0:
            raise ValueError("dt and v_max must be positive")

    def step(self, state: FloatArray, accel: float, disturbance: float) -> FloatArray:
        dist: FloatArray = state[..., 0]
        speed: FloatArray = state[..., 1]
        next_dist: FloatArray = dist - speed * self.dt
        next_speed: FloatArray = np.clip(
            speed + (accel + disturbance) * self.dt, 0.0, self.v_max
        )
        return np.stack([next_dist, next_speed], axis=-1)


# ============================================================================
# Safety margin
# ============================================================================


class SafetyMargin(ABC):
    @abstractmethod
    def __call__(self, state: FloatArray) -> FloatArray:
        """l(s); l(s) >= 0 is safe, l(s) < 0 is unsafe."""


@dataclass(frozen=True, slots=True)
class BrakingMargin(SafetyMargin):
    """Distance left after braking at a guaranteed deceleration."""

    a_brake: float

    def __post_init__(self) -> None:
        if self.a_brake <= 0.0:
            raise ValueError("a_brake must be positive")

    def __call__(self, state: FloatArray) -> FloatArray:
        return state[..., 0] - state[..., 1] ** 2 / (2.0 * self.a_brake)


# ============================================================================
# Disturbance model (finite support with a law)
# ============================================================================


@dataclass(frozen=True, slots=True)
class FiniteDisturbance:
    values: FloatArray
    probs: FloatArray

    def __post_init__(self) -> None:
        if self.values.shape != self.probs.shape or self.values.ndim != 1:
            raise ValueError("values and probs must be matching 1-D arrays")
        if np.any(self.probs <= 0.0) or not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("probs must be strictly positive and sum to one")

    @classmethod
    def point(cls, value: float = 0.0) -> FiniteDisturbance:
        return cls(np.array([value]), np.array([1.0]))

    def sample(self, rng: Generator) -> float:
        if self.values.size == 1:
            return float(self.values[0])
        return float(rng.choice(self.values, p=self.probs))


# ============================================================================
# Risk measures (payoff convention: larger is better)
# ============================================================================


class RiskMeasure(ABC):
    @abstractmethod
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        """payoffs: (N, *S); probs: (N,); returns (*S)."""


class ExpectedValue(RiskMeasure):
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        return np.tensordot(probs, payoffs, axes=(0, 0))


class WorstCase(RiskMeasure):
    """lim_{lam -> inf} rho_lam = ess inf over the support."""

    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        return payoffs.min(axis=0)


@dataclass(frozen=True, slots=True)
class EntropicRisk(RiskMeasure):
    """rho_lam[X] = -(1/lam) ln E exp(-lam X)."""

    lam: float

    def __post_init__(self) -> None:
        if self.lam <= 0.0:
            raise ValueError("lam must be positive; use ExpectedValue or WorstCase")

    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        log_w: FloatArray = np.log(probs).reshape((-1,) + (1,) * (payoffs.ndim - 1))
        return -logsumexp(log_w - self.lam * payoffs, axis=0) / self.lam


# ============================================================================
# Gymnasium environment
# ============================================================================


@dataclass(frozen=True, slots=True)
class CarWallConfig:
    dt: float = 0.1
    v_max: float = 30.0
    a_min: float = -7.0
    a_max: float = 3.0
    a_brake: float = 4.0
    init_distance: tuple[float, float] = (30.0, 70.0)
    init_speed: tuple[float, float] = (10.0, 25.0)
    max_steps: int = 400
    crash_penalty: float = 100.0


class CarWallEnv(gym.Env):
    """Continuous point car. Observation (d, v); action a in [a_min, a_max].

    The env draws its disturbance from `disturbance`, which is the TRUE law.
    The controller plans with a DESIGN law; mismatch is tested by passing
    different objects.
    """

    def __init__(
        self,
        cfg: CarWallConfig | None = None,
        dynamics: Dynamics | None = None,
        margin: SafetyMargin | None = None,
        disturbance: FiniteDisturbance | None = None,
    ) -> None:
        self.cfg: CarWallConfig = cfg if cfg is not None else CarWallConfig()
        self.dynamics: Dynamics = (
            dynamics
            if dynamics is not None
            else PointCarDynamics(self.cfg.dt, self.cfg.v_max)
        )
        self.margin: SafetyMargin = (
            margin if margin is not None else BrakingMargin(self.cfg.a_brake)
        )
        self.disturbance: FiniteDisturbance = (
            disturbance if disturbance is not None else FiniteDisturbance.point(0.0)
        )
        self._rng: Generator = np.random.default_rng()
        self._state: FloatArray = np.zeros(2, dtype=np.float64)
        self._steps: int = 0
        self.action_space = spaces.Box(
            low=self.cfg.a_min, high=self.cfg.a_max, shape=(1,), dtype=np.float64
        )
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, 0.0]),
            high=np.array([np.inf, self.cfg.v_max]),
            dtype=np.float64,
        )
        self.metadata: dict[str, Any] = {"render_modes": []}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, float | bool]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        d: float = self._rng.uniform(*self.cfg.init_distance)
        v: float = self._rng.uniform(*self.cfg.init_speed)
        self._state = np.array([d, v], dtype=np.float64)
        self._steps = 0
        return self._state.copy(), self._info(0.0)

    def step(
        self, action: FloatArray | float
    ) -> tuple[FloatArray, float, bool, bool, dict[str, float | bool]]:
        raw: float = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        accel: float = float(np.clip(raw, self.cfg.a_min, self.cfg.a_max))
        w: float = self.disturbance.sample(self._rng)
        self._state = self.dynamics.step(self._state, accel, w)
        self._steps += 1

        crashed: bool = bool(self._state[0] <= 0.0)
        stopped: bool = bool(self._state[1] <= 0.0)
        terminated: bool = crashed or stopped
        truncated: bool = (not terminated) and self._steps >= self.cfg.max_steps
        reward: float
        if crashed:
            reward = -self.cfg.crash_penalty
        else:
            reward = float(self._state[1]) * self.cfg.dt
        return self._state.copy(), reward, terminated, truncated, self._info(w)

    def is_unsafe(self, state: FloatArray) -> bool:
        return bool(self.margin(np.asarray(state, dtype=np.float64)) < 0.0)

    def _info(self, w: float) -> dict[str, float | bool]:
        margin: float = float(self.margin(self._state))
        return {
            "margin": margin,
            "unsafe": margin < 0.0,
            "crashed": bool(self._state[0] <= 0.0),
            "disturbance": w,
        }


# ============================================================================
# Grid
# ============================================================================


@dataclass(frozen=True, slots=True)
class StateGrid:
    distance: FloatArray
    speed: FloatArray

    def __post_init__(self) -> None:
        if self.distance.size < 2 or self.speed.size < 2:
            raise ValueError("each grid axis needs at least two nodes")

    @classmethod
    def uniform(
        cls,
        distance_bounds: tuple[float, float],
        n_distance: int,
        speed_bounds: tuple[float, float],
        n_speed: int,
    ) -> StateGrid:
        return cls(
            distance=np.linspace(*distance_bounds, n_distance),
            speed=np.linspace(*speed_bounds, n_speed),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.distance.size, self.speed.size)

    def points(self) -> FloatArray:
        d, v = np.meshgrid(self.distance, self.speed, indexing="ij")
        return np.stack([d, v], axis=-1)


# ============================================================================
# Lookup: evaluating a value table at a continuous successor state
# ============================================================================


class Lookup(ABC):
    """
    A lookup returns, for each query state, a stencil of table nodes and weights.
    Weights are nonnegative and sum to one, so any lookup maps constants to constants.
    """

    @abstractmethod
    def stencil(
        self, grid: StateGrid, states: FloatArray
    ) -> tuple[IntArray, IntArray, FloatArray]:
        """Return (ii, jj, ww), each of shape (K, *states.shape[:-1])."""

    def evaluate(
        self, grid: StateGrid, table: FloatArray, states: FloatArray
    ) -> FloatArray:
        ii, jj, ww = self.stencil(grid, states)
        return np.sum(ww * table[ii, jj], axis=0)


def _nearest_index(coords: FloatArray, x: FloatArray) -> IntArray:
    """Index of the nearest node, ties to the lower node (same as argmin of |x - c|)."""
    mids: FloatArray = 0.5 * (coords[1:] + coords[:-1])
    return np.searchsorted(mids, x, side="left").astype(np.intp)


@dataclass(frozen=True, slots=True)
class NearestLookup(Lookup):
    """Snap to the nearest node. Out-of-range states clamp to the edge."""

    def stencil(
        self, grid: StateGrid, states: FloatArray
    ) -> tuple[IntArray, IntArray, FloatArray]:
        i: IntArray = _nearest_index(grid.distance, states[..., 0])
        j: IntArray = _nearest_index(grid.speed, states[..., 1])
        ii: IntArray = i[np.newaxis]
        jj: IntArray = j[np.newaxis]
        ww: FloatArray = np.ones(ii.shape, dtype=np.float64)
        return ii, jj, ww


def _bracket(coords: FloatArray, x: FloatArray) -> tuple[IntArray, FloatArray]:
    """Left node index and fractional position in [0, 1] (clamped outside the axis)."""
    n: int = coords.size
    idx: IntArray = np.clip(np.searchsorted(coords, x, side="right") - 1, 0, n - 2)
    t: FloatArray = np.clip(
        (x - coords[idx]) / (coords[idx + 1] - coords[idx]), 0.0, 1.0
    )
    return idx.astype(np.intp), t


@dataclass(frozen=True, slots=True)
class LinearLookup(Lookup):
    """Bilinear interpolation over the four surrounding nodes."""

    def stencil(
        self, grid: StateGrid, states: FloatArray
    ) -> tuple[IntArray, IntArray, FloatArray]:
        i, ti = _bracket(grid.distance, states[..., 0])
        j, tj = _bracket(grid.speed, states[..., 1])
        ii: IntArray = np.stack([i, i + 1, i, i + 1]).astype(np.intp)
        jj: IntArray = np.stack([j, j, j + 1, j + 1]).astype(np.intp)
        ww: FloatArray = np.stack(
            [
                (1.0 - ti) * (1.0 - tj),
                ti * (1.0 - tj),
                (1.0 - ti) * tj,
                ti * tj,
            ]
        )
        return ii, jj, ww


# ============================================================================
# Bellman operator
# ============================================================================


@dataclass(frozen=True, slots=True)
class SafetyOperator:
    grid: StateGrid
    dynamics: Dynamics
    margin: SafetyMargin
    disturbance: FiniteDisturbance  # the DESIGN law the controller plans with
    risk: RiskMeasure
    actions: FloatArray
    gamma: float
    lookup: Lookup = field(default_factory=NearestLookup)

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if self.actions.ndim != 1 or self.actions.size == 0:
            raise ValueError("actions must be a non-empty 1-D array")

    def with_risk(self, risk: RiskMeasure) -> SafetyOperator:
        return replace(self, risk=risk)

    def with_lookup(self, lookup: Lookup) -> SafetyOperator:
        return replace(self, lookup=lookup)

    def here(self) -> FloatArray:
        return self.margin(self.grid.points())

    def branch_values(self, table: FloatArray, accel: float) -> FloatArray:
        """Shape (J, Nd, Nv): table evaluated at f(s, a, w_j) through the lookup."""
        states: FloatArray = self.grid.points()
        out: list[FloatArray] = [
            self.lookup.evaluate(
                self.grid, table, self.dynamics.step(states, accel, float(w))
            )
            for w in self.disturbance.values
        ]
        return np.stack(out)

    def payoffs(self, value: FloatArray, accel: float) -> FloatArray:
        """Shape (J, Nd, Nv): min{l(s), V(f(s, a, w_j))}."""
        return np.minimum(self.here(), self.branch_values(value, accel))

    def q_values(
        self, value: FloatArray, risk: RiskMeasure | None = None
    ) -> FloatArray:
        """Shape (A, Nd, Nv): risk-aggregated payoff per action."""
        r: RiskMeasure = self.risk if risk is None else risk
        return np.stack(
            [
                r.aggregate(self.payoffs(value, float(a)), self.disturbance.probs)
                for a in self.actions
            ]
        )

    def apply(
        self,
        value: FloatArray,
        risk: RiskMeasure | None = None,
        allowed: BoolArray | None = None,
    ) -> FloatArray:
        q: FloatArray = self.q_values(value, risk)
        if allowed is not None:
            q = np.where(allowed, q, FLOOR)
        return (1.0 - self.gamma) * self.here() + self.gamma * q.max(axis=0)

    def greedy(
        self,
        value: FloatArray,
        risk: RiskMeasure | None = None,
        allowed: BoolArray | None = None,
    ) -> IntArray:
        q: FloatArray = self.q_values(value, risk)
        if allowed is not None:
            q = np.where(allowed, q, FLOOR)
        return q.argmax(axis=0).astype(np.intp)


# ============================================================================
# Solvers
# ============================================================================


@dataclass(frozen=True, slots=True)
class SolveResult:
    value: FloatArray  # (Nd, Nv)
    policy: IntArray  # (Nd, Nv): index into actions
    iterations: int
    residual: float
    converged: bool


@dataclass(frozen=True, slots=True)
class ValueIterationSolver:
    """Fixed-risk value iteration. `allowed` restricts actions (Approach B uses it)."""

    operator: SafetyOperator
    tol: float = 1e-6
    max_iter: int = 2000
    allowed: BoolArray | None = None

    def solve(self) -> SolveResult:
        op: SafetyOperator = self.operator
        value: FloatArray = op.here()
        residual: float = float("inf")
        iterations: int = 0
        for iterations in range(1, self.max_iter + 1):
            new_value: FloatArray = op.apply(value, allowed=self.allowed)
            residual = float(np.max(np.abs(new_value - value)))
            value = new_value
            if residual < self.tol:
                break
        return SolveResult(
            value=value,
            policy=op.greedy(value, allowed=self.allowed),
            iterations=iterations,
            residual=residual,
            converged=residual < self.tol,
        )


@dataclass(frozen=True, slots=True)
class FlaggedRiskSchedule:
    """
    Approach A (notes): T_h Q = 1{F_k = 1} T Q, with risk index lam_k = 1 / gamma^k.

    F_k(s, a) = 0 (flagged unsafe) when Q_k(s, a) < -bound_k, with
        bound_k = gamma^k * gamma^3 * span^2 / (8 (1 - gamma^3)),
    span = l_max - l_min on the grid (Claim 4 of the notes).

    Flagged pairs are forbidden by sending their payoff to FLOOR. The notes write
    the mask as multiplication by an indicator; with larger-is-better payoffs that
    would set forbidden pairs to 0, which beats every genuinely unsafe value.

    Phase 1 runs the lam schedule until lam_k exceeds lam_cap. Phase 2 uses
    worst-case risk with bound 0 (flag Q < 0) until convergence.
    """

    operator: SafetyOperator
    tol: float = 1e-6
    max_iter: int = 2000
    lam_cap: float = 1.0e3

    def _bound(self, k: int, span: float) -> float:
        g: float = self.operator.gamma
        return g**k * g**3 * span**2 / (8.0 * (1.0 - g**3))

    def solve(self) -> SolveResult:
        op: SafetyOperator = self.operator
        g: float = op.gamma
        here: FloatArray = op.here()
        span: float = float(here.max() - here.min())
        value: FloatArray = here.copy()
        residual: float = float("inf")
        in_schedule: bool = False
        k: int = 0
        for k in range(1, self.max_iter + 1):
            lam: float = g ** (-k)
            in_schedule = lam <= self.lam_cap
            risk: RiskMeasure = EntropicRisk(lam) if in_schedule else WorstCase()
            bound: float = self._bound(k, span) if in_schedule else 0.0
            q: FloatArray = op.q_values(value, risk)
            allowed: BoolArray = q >= -bound
            new_value: FloatArray = (1.0 - g) * here + g * np.where(
                allowed, q, FLOOR
            ).max(axis=0)
            residual = float(np.max(np.abs(new_value - value)))
            value = new_value
            if not in_schedule and residual < self.tol:
                break
        q_final: FloatArray = op.q_values(value, WorstCase())
        allowed_final: BoolArray = q_final >= 0.0
        return SolveResult(
            value=value,
            policy=op.greedy(value, WorstCase(), allowed_final),
            iterations=k,
            residual=residual,
            converged=(not in_schedule) and residual < self.tol,
        )


# ============================================================================
# Viability: robust (min over w) or probabilistic (E over w, threshold 1 - delta)
# ============================================================================


@dataclass(frozen=True, slots=True)
class ViabilityResult:
    mask: BoolArray  # (Nd, Nv): viable at the chosen threshold
    allowed: BoolArray  # (A, Nd, Nv): action keeps the next state at threshold
    prob: FloatArray  # (Nd, Nv): W, the robust or maximal probability of staying safe
    iterations: int
    converged: bool


@dataclass(frozen=True, slots=True)
class ViabilityIteration:
    """
    Greatest fixed point of  W <- 1{l >= 0} * max_a agg_w W(f(s, a, w)).

    aggregator = WorstCase,      threshold = 1       -> robust viability kernel
    aggregator = ExpectedValue,  threshold = 1 - d   -> delta-viability
                                    (Markov policy with P[never unsafe] >= 1 - d)

    With a nonnegative lookup, W is non-increasing over iterations, so the
    iteration terminates on a finite grid.
    """

    operator: SafetyOperator
    aggregator: RiskMeasure
    threshold: float = 1.0
    tol: float = 1e-10
    max_iter: int = 20000

    def _action_values(self, prob: FloatArray) -> FloatArray:
        op: SafetyOperator = self.operator
        return np.stack(
            [
                self.aggregator.aggregate(
                    op.branch_values(prob, float(a)), op.disturbance.probs
                )
                for a in op.actions
            ]
        )

    def run(self) -> ViabilityResult:
        op: SafetyOperator = self.operator
        safe: BoolArray = op.here() >= 0.0
        prob: FloatArray = safe.astype(np.float64)
        residual: float = float("inf")
        k: int = 0
        for k in range(1, self.max_iter + 1):
            new_prob: FloatArray = safe * self._action_values(prob).max(axis=0)
            residual = float(np.max(np.abs(new_prob - prob)))
            prob = new_prob
            if residual < self.tol:
                break
        wa: FloatArray = self._action_values(prob)
        allowed: BoolArray = safe[np.newaxis] & (wa >= self.threshold - _TOL_IN)
        mask: BoolArray = safe & (prob >= self.threshold - _TOL_IN)
        return ViabilityResult(
            mask=mask,
            allowed=allowed,
            prob=prob,
            iterations=k,
            converged=residual < self.tol,
        )


@dataclass(frozen=True, slots=True)
class TwoTimescaleSolver:
    """
    Approach B (notes): first the viability kernel F_inf (slow), then the value
    iteration restricted to it, T_hat = 1{F_inf} T (fast).
    """

    operator: SafetyOperator
    viability: ViabilityResult
    tol: float = 1e-6
    max_iter: int = 2000

    def solve(self) -> SolveResult:
        return ValueIterationSolver(
            self.operator,
            tol=self.tol,
            max_iter=self.max_iter,
            allowed=self.viability.allowed,
        ).solve()


@dataclass(frozen=True, slots=True)
class SolvedSafety:
    """Queries a solved table at continuous states. Values use `lookup`; actions snap."""

    grid: StateGrid
    actions: FloatArray
    result: SolveResult
    lookup: Lookup = field(default_factory=NearestLookup)

    def value_at(self, state: FloatArray) -> float:
        s: FloatArray = np.asarray(state, dtype=np.float64)
        return float(self.lookup.evaluate(self.grid, self.result.value, s))

    def action_at(self, state: FloatArray) -> float:
        # Policies are indexed by node, so queries always snap to the nearest node.
        i, j, _ = NearestLookup().stencil(
            self.grid, np.asarray(state, dtype=np.float64)
        )
        return float(self.actions[self.result.policy[i[0], j[0]]])


@dataclass(frozen=True, slots=True)
class EntropicViabilityTest:
    """Declares x viable at level eps when V_beta(x) >= eps."""

    solved: SolvedSafety
    eps: float = 0.0

    def is_viable(self, state: FloatArray) -> bool:
        return self.solved.value_at(state) >= self.eps


# ============================================================================
# Demo
# ============================================================================


def _demo_design_and_truth() -> tuple[FiniteDisturbance, FiniteDisturbance]:
    values: FloatArray = np.array([-1.0, 0.0, 1.5])
    design: FiniteDisturbance = FiniteDisturbance(values, np.array([0.2, 0.6, 0.2]))
    truth: FiniteDisturbance = FiniteDisturbance(values, np.array([0.3, 0.4, 0.3]))
    return design, truth


def main() -> None:
    cfg: CarWallConfig = CarWallConfig(
        dt=0.1,
        v_max=30,
        a_min=-7,
        a_max=3,
        a_brake=4,
        init_distance=(30, 70),
        init_speed=(10, 25),
        max_steps=400,
        crash_penalty=100,
    )
    grid: StateGrid = StateGrid.uniform((-2.0, 80.0), 121, (0.0, cfg.v_max), 41)
    design, truth = _demo_design_and_truth()
    for lookup in (NearestLookup(), LinearLookup()):
        op: SafetyOperator = SafetyOperator(
            grid=grid,
            dynamics=PointCarDynamics(cfg.dt, cfg.v_max),
            margin=BrakingMargin(cfg.a_brake),
            disturbance=design,
            risk=EntropicRisk(lam=2.0),
            actions=np.linspace(cfg.a_min, cfg.a_max, 17),
            gamma=0.95,
            lookup=lookup,
        )
        robust: ViabilityResult = ViabilityIteration(op, WorstCase(), 1.0).run()
        print(
            f"[{type(lookup).__name__}] robust viability: fraction={robust.mask.mean():.4f} "
            f"iterations={robust.iterations} converged={robust.converged}"
        )
        result_b: SolveResult = TwoTimescaleSolver(op, robust).solve()
        result_a: SolveResult = FlaggedRiskSchedule(op).solve()
        print(
            f"  Approach B: iterations={result_b.iterations}  "
            f"Approach A: iterations={result_a.iterations}"
        )
        solved: SolvedSafety = SolvedSafety(grid, op.actions, result_b, lookup)
        env: CarWallEnv = CarWallEnv(cfg, disturbance=truth)
        obs, info = env.reset(seed=0)
        total: float = 0.0
        for _ in range(cfg.max_steps):
            obs, reward, terminated, truncated, info = env.step(solved.action_at(obs))
            total += reward
            if terminated or truncated:
                break
        viable: bool = EntropicViabilityTest(solved).is_viable(obs)
        print(
            f"  demo (truth != design): crashed={info['crashed']} "
            f"return={total:.2f} viable_at_end={viable}"
        )


if __name__ == "__main__":
    main()
