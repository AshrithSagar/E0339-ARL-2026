"""
Point car approaching a wall: a gymnasium safety env, a finite disturbance
model, entropic / expected / worst-case value iteration on a grid, robust and
probabilistic viability, and two restrictions of the Bellman operator to the
viable set (Approach A: flagged risk schedule; Approach B: two-timescale).

State    s = (d, v)   distance to wall [m], speed [m/s]
Control  a            acceleration [m/s^2]
Disturb. w            additive acceleration disturbance, finite support
Margin   l(s) = d - v^2 / (2 * a_brake)     braking distance to the wall
Unsafe   U = {s : l(s) < 0}                 crash = {d <= 0}

Payoff convention: larger is better. l >= 0 is safe.

Value (fixed risk):  V(s) = (1 - g) l(s) + g max_a rho[ min{ l(s), V(f(s,a,w)) } ]
Viability:           W(s) = 1{l(s) >= 0} * max_a agg_w W(f(s,a,w))
                        agg = min over w  -> robust viability        (threshold 1)
                        agg = E over w    -> probabilistic viability (threshold 1 - delta)

Successor states f(s, a, w) are evaluated on the grid through a `Lookup`:
    NearestLookup  - snap to the nearest node (weight 1)
    LinearLookup   - bilinear interpolation over the 4 surrounding nodes

Layout
    Dynamics, SafetyMargin, FiniteDisturbance, RiskMeasure   model pieces
    CarWallEnv                                               gymnasium env (true law)
    StateGrid, AxisLocator, Stencil, Lookup                  discretisation
    ActionFilter                                             which actions a sweep may use
    SafetyOperator                                           one Bellman step (design law)
    SweepRule, FixedPointIteration                           the shared iteration loop
    ValueIterationSolver, FlaggedRiskSchedule (A),
    ViabilityIteration, TwoTimescaleSolver (B)               solvers
    SolvedSafety, EntropicViabilityTest                      querying a solution
    CarWallDemo                                              runnable demo
"""

# pyright: standard

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Final, override

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.special import logsumexp

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.intp]
type BoolArray = NDArray[np.bool_]

# Sentinel payoff for forbidden actions, in margin units. Finite so that the
# entropic risk (logsumexp) stays well defined.
FLOOR: Final[float] = -1.0e4
# Slack for "W >= threshold" comparisons in viability.
THRESHOLD_SLACK: Final[float] = 1e-9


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

    @override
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

    @override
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


@dataclass(frozen=True, slots=True)
class ExpectedValue(RiskMeasure):
    @override
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        return np.tensordot(probs, payoffs, axes=(0, 0))


@dataclass(frozen=True, slots=True)
class WorstCase(RiskMeasure):
    """lim_{lam -> inf} rho_lam = ess inf over the support."""

    @override
    def aggregate(self, payoffs: FloatArray, probs: FloatArray) -> FloatArray:
        return payoffs.min(axis=0)


@dataclass(frozen=True, slots=True)
class EntropicRisk(RiskMeasure):
    """rho_lam[X] = -(1/lam) ln E exp(-lam X)."""

    lam: float

    def __post_init__(self) -> None:
        if self.lam <= 0.0:
            raise ValueError("lam must be positive; use ExpectedValue or WorstCase")

    @override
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


type StepInfo = dict[str, float | bool]


class CarWallEnv(gym.Env[FloatArray, FloatArray]):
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
            disturbance if disturbance is not None else FiniteDisturbance.point()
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

    @override
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, StepInfo]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        d: float = self._rng.uniform(*self.cfg.init_distance)
        v: float = self._rng.uniform(*self.cfg.init_speed)
        self._state = np.array([d, v], dtype=np.float64)
        self._steps = 0
        return self._state.copy(), self._info(0.0)

    @override
    def step(
        self, action: FloatArray | float
    ) -> tuple[FloatArray, float, bool, bool, StepInfo]:
        raw: float = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        accel: float = float(np.clip(raw, self.cfg.a_min, self.cfg.a_max))
        w: float = self.disturbance.sample(self._rng)
        self._state = self.dynamics.step(self._state, accel, w)
        self._steps += 1

        crashed: bool = self._crashed()
        stopped: bool = bool(self._state[1] <= 0.0)
        terminated: bool = crashed or stopped
        truncated: bool = (not terminated) and self._steps >= self.cfg.max_steps
        reward: float = (
            -self.cfg.crash_penalty if crashed else float(self._state[1]) * self.cfg.dt
        )
        return self._state.copy(), reward, terminated, truncated, self._info(w)

    def is_unsafe(self, state: FloatArray) -> bool:
        return bool(self.margin(np.asarray(state, dtype=np.float64)) < 0.0)

    def _crashed(self) -> bool:
        return bool(self._state[0] <= 0.0)

    def _info(self, w: float) -> StepInfo:
        margin: float = float(self.margin(self._state))
        return {
            "margin": margin,
            "unsafe": margin < 0.0,
            "crashed": self._crashed(),
            "disturbance": w,
        }


# ============================================================================
# Discretisation: grid, axis location, stencils, lookups
# ============================================================================


@dataclass(frozen=True, slots=True)
class StateGrid:
    distance: FloatArray
    speed: FloatArray
    _points: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.distance.size < 2 or self.speed.size < 2:
            raise ValueError("each grid axis needs at least two nodes")
        d, v = np.meshgrid(self.distance, self.speed, indexing="ij")
        points: FloatArray = np.stack([d, v], axis=-1)
        points.setflags(write=False)
        object.__setattr__(self, "_points", points)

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
        """All grid nodes, shape (Nd, Nv, 2). Cached and read-only."""
        return self._points


class AxisLocator:
    """Locates query coordinates on a sorted 1-D array of nodes."""

    @staticmethod
    def nearest(nodes: FloatArray, x: FloatArray) -> IntArray:
        """Index of the nearest node, ties to the lower node (= argmin |x - node|)."""
        mids: FloatArray = 0.5 * (nodes[1:] + nodes[:-1])
        return np.searchsorted(mids, x, side="left").astype(np.intp)

    @staticmethod
    def bracket(nodes: FloatArray, x: FloatArray) -> tuple[IntArray, FloatArray]:
        """Left node index and fractional position in [0, 1], clamped outside the axis."""
        n: int = nodes.size
        idx: IntArray = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, n - 2)
        t: FloatArray = np.clip(
            (x - nodes[idx]) / (nodes[idx + 1] - nodes[idx]), 0.0, 1.0
        )
        return idx.astype(np.intp), t


@dataclass(frozen=True, slots=True)
class Stencil:
    """Table nodes and weights for a batch of query states.

    Each array has shape (K, *batch): K nodes per query. Weights are nonnegative
    and sum to one over K.
    """

    rows: IntArray
    cols: IntArray
    weights: FloatArray

    def apply(self, table: FloatArray) -> FloatArray:
        return np.sum(self.weights * table[self.rows, self.cols], axis=0)


class Lookup(ABC):
    """Evaluates a node table at continuous states through a `Stencil`.

    Because stencil weights are nonnegative and sum to one, every lookup maps
    constants to constants and preserves order.
    """

    @abstractmethod
    def stencil(self, grid: StateGrid, states: FloatArray) -> Stencil:
        """Stencil for states of shape (*batch, 2)."""

    def evaluate(
        self, grid: StateGrid, table: FloatArray, states: FloatArray
    ) -> FloatArray:
        return self.stencil(grid, states).apply(table)


@dataclass(frozen=True, slots=True)
class NearestLookup(Lookup):
    """Snap to the nearest node. Out-of-range states clamp to the edge."""

    @override
    def stencil(self, grid: StateGrid, states: FloatArray) -> Stencil:
        i: IntArray = AxisLocator.nearest(grid.distance, states[..., 0])
        j: IntArray = AxisLocator.nearest(grid.speed, states[..., 1])
        rows: IntArray = i[np.newaxis]
        return Stencil(
            rows=rows,
            cols=j[np.newaxis],
            weights=np.ones(rows.shape, dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class LinearLookup(Lookup):
    """Bilinear interpolation over the four surrounding nodes."""

    @override
    def stencil(self, grid: StateGrid, states: FloatArray) -> Stencil:
        i, ti = AxisLocator.bracket(grid.distance, states[..., 0])
        j, tj = AxisLocator.bracket(grid.speed, states[..., 1])
        return Stencil(
            rows=np.stack([i, i + 1, i, i + 1]).astype(np.intp),
            cols=np.stack([j, j, j + 1, j + 1]).astype(np.intp),
            weights=np.stack(
                [
                    (1.0 - ti) * (1.0 - tj),
                    ti * (1.0 - tj),
                    (1.0 - ti) * tj,
                    ti * tj,
                ]
            ),
        )


# ============================================================================
# Action filters: which actions a Bellman sweep may choose
# ============================================================================


class ActionFilter(ABC):
    """Forbids some (action, state) pairs by sending their payoff to FLOOR.

    Forbidding (rather than multiplying by an indicator) matters: with
    larger-is-better payoffs a zeroed pair would beat every unsafe value.
    """

    @abstractmethod
    def allowed(self, q: FloatArray) -> BoolArray | None:
        """Mask of shape q.shape, or None to allow everything."""

    def restrict(self, q: FloatArray) -> FloatArray:
        mask: BoolArray | None = self.allowed(q)
        return q if mask is None else np.where(mask, q, FLOOR)


@dataclass(frozen=True, slots=True)
class AllActions(ActionFilter):
    @override
    def allowed(self, q: FloatArray) -> BoolArray | None:
        return None


@dataclass(frozen=True, slots=True)
class FixedActions(ActionFilter):
    """A precomputed mask, e.g. the viability kernel F_inf (Approach B)."""

    mask: BoolArray  # (A, Nd, Nv)

    @override
    def allowed(self, q: FloatArray) -> BoolArray | None:
        return self.mask


@dataclass(frozen=True, slots=True)
class ThresholdActions(ActionFilter):
    """Keep pairs with Q >= -bound (Approach A's F_k = 1)."""

    bound: float

    @override
    def allowed(self, q: FloatArray) -> BoolArray | None:
        return q >= -self.bound


ALL_ACTIONS: Final[ActionFilter] = AllActions()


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
    _margin_table: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if self.actions.ndim != 1 or self.actions.size == 0:
            raise ValueError("actions must be a non-empty 1-D array")
        table: FloatArray = self.margin(self.grid.points())
        table.setflags(write=False)
        object.__setattr__(self, "_margin_table", table)

    def with_risk(self, risk: RiskMeasure) -> SafetyOperator:
        return replace(self, risk=risk)

    def with_lookup(self, lookup: Lookup) -> SafetyOperator:
        return replace(self, lookup=lookup)

    @property
    def margin_table(self) -> FloatArray:
        """l(s) at every node, shape (Nd, Nv). Cached and read-only."""
        return self._margin_table

    @property
    def safe_mask(self) -> BoolArray:
        return self._margin_table >= 0.0

    def branch_values(self, table: FloatArray, accel: float) -> FloatArray:
        """Shape (J, Nd, Nv): table evaluated at f(s, a, w_j) through the lookup."""
        states: FloatArray = self.grid.points()
        return np.stack(
            [
                self.lookup.evaluate(
                    self.grid, table, self.dynamics.step(states, accel, float(w))
                )
                for w in self.disturbance.values
            ]
        )

    def payoffs(self, value: FloatArray, accel: float) -> FloatArray:
        """Shape (J, Nd, Nv): min{l(s), V(f(s, a, w_j))}."""
        return np.minimum(self._margin_table, self.branch_values(value, accel))

    def aggregate_by_action(
        self, table: FloatArray, aggregator: RiskMeasure, cap_at_margin: bool
    ) -> FloatArray:
        """Shape (A, Nd, Nv): aggregator over w of the table at each successor.

        cap_at_margin=True gives the value backup min{l, V(f)}; False gives the
        raw successor values used by viability.
        """
        probs: FloatArray = self.disturbance.probs
        return np.stack(
            [
                aggregator.aggregate(
                    self.payoffs(table, float(a))
                    if cap_at_margin
                    else self.branch_values(table, float(a)),
                    probs,
                )
                for a in self.actions
            ]
        )

    def q_values(
        self, value: FloatArray, risk: RiskMeasure | None = None
    ) -> FloatArray:
        """Shape (A, Nd, Nv): risk-aggregated payoff per action."""
        chosen: RiskMeasure = self.risk if risk is None else risk
        return self.aggregate_by_action(value, chosen, cap_at_margin=True)

    def apply(
        self,
        value: FloatArray,
        risk: RiskMeasure | None = None,
        action_filter: ActionFilter = ALL_ACTIONS,
    ) -> FloatArray:
        q: FloatArray = action_filter.restrict(self.q_values(value, risk))
        return (1.0 - self.gamma) * self._margin_table + self.gamma * q.max(axis=0)

    def greedy(
        self,
        value: FloatArray,
        risk: RiskMeasure | None = None,
        action_filter: ActionFilter = ALL_ACTIONS,
    ) -> IntArray:
        q: FloatArray = action_filter.restrict(self.q_values(value, risk))
        return q.argmax(axis=0).astype(np.intp)


# ============================================================================
# Shared iteration loop
# ============================================================================


class SweepRule(ABC):
    """One sweep of a fixed-point iteration, possibly depending on the sweep index."""

    @abstractmethod
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        """Table after sweep k (k starts at 1)."""

    def may_stop(self, k: int) -> bool:
        """Whether convergence after sweep k may end the iteration."""
        return True


@dataclass(frozen=True, slots=True)
class IterationTrace:
    table: FloatArray
    iterations: int
    residual: float
    converged: bool


@dataclass(frozen=True, slots=True)
class FixedPointIteration:
    """Sweeps until the sup-norm change drops below tol (and the rule allows stopping)."""

    tol: float
    max_iter: int

    def run(self, rule: SweepRule, initial: FloatArray) -> IterationTrace:
        table: FloatArray = initial
        residual: float = float("inf")
        may_stop: bool = True
        k: int = 0
        for k in range(1, self.max_iter + 1):
            new_table: FloatArray = rule.sweep(table, k)
            residual = float(np.max(np.abs(new_table - table)))
            table = new_table
            may_stop = rule.may_stop(k)
            if may_stop and residual < self.tol:
                break
        return IterationTrace(
            table=table,
            iterations=k,
            residual=residual,
            converged=may_stop and residual < self.tol,
        )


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
class ValueIterationSolver(SweepRule):
    """Fixed-risk value iteration, optionally restricted by an action filter."""

    operator: SafetyOperator
    tol: float = 1e-6
    max_iter: int = 2000
    action_filter: ActionFilter = ALL_ACTIONS

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        return self.operator.apply(table, action_filter=self.action_filter)

    def solve(self) -> SolveResult:
        op: SafetyOperator = self.operator
        trace: IterationTrace = FixedPointIteration(self.tol, self.max_iter).run(
            self, op.margin_table.copy()
        )
        return SolveResult(
            value=trace.table,
            policy=op.greedy(trace.table, action_filter=self.action_filter),
            iterations=trace.iterations,
            residual=trace.residual,
            converged=trace.converged,
        )


@dataclass(frozen=True, slots=True)
class FlaggedRiskSchedule(SweepRule):
    """
    Approach A (notes): T_h Q = 1{F_k = 1} T Q, with risk index lam_k = 1 / gamma^k.

    F_k(s, a) = 0 (flagged unsafe) when Q_k(s, a) < -bound_k, with
        bound_k = gamma^k * gamma^3 * span^2 / (8 (1 - gamma^3)),
    span = l_max - l_min on the grid (Claim 4 of the notes).

    Phase 1 runs the lam schedule while lam_k <= lam_cap. Phase 2 uses
    worst-case risk with bound 0 (flag Q < 0) until convergence.
    """

    operator: SafetyOperator
    tol: float = 1e-6
    max_iter: int = 2000
    lam_cap: float = 1.0e3

    def _lam(self, k: int) -> float:
        return self.operator.gamma ** (-k)

    def _in_schedule(self, k: int) -> bool:
        return self._lam(k) <= self.lam_cap

    def _bound(self, k: int) -> float:
        g: float = self.operator.gamma
        margin: FloatArray = self.operator.margin_table
        span: float = float(margin.max() - margin.min())
        return g**k * g**3 * span**2 / (8.0 * (1.0 - g**3))

    def _stage(self, k: int) -> tuple[RiskMeasure, ActionFilter]:
        if self._in_schedule(k):
            return EntropicRisk(self._lam(k)), ThresholdActions(self._bound(k))
        return WorstCase(), ThresholdActions(0.0)

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        risk, action_filter = self._stage(k)
        return self.operator.apply(table, risk, action_filter)

    @override
    def may_stop(self, k: int) -> bool:
        return not self._in_schedule(k)

    def solve(self) -> SolveResult:
        op: SafetyOperator = self.operator
        trace: IterationTrace = FixedPointIteration(self.tol, self.max_iter).run(
            self, op.margin_table.copy()
        )
        return SolveResult(
            value=trace.table,
            policy=op.greedy(trace.table, WorstCase(), ThresholdActions(0.0)),
            iterations=trace.iterations,
            residual=trace.residual,
            converged=trace.converged,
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

    def action_filter(self) -> FixedActions:
        return FixedActions(self.allowed)


@dataclass(frozen=True, slots=True)
class ViabilityIteration(SweepRule):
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
        return self.operator.aggregate_by_action(
            prob, self.aggregator, cap_at_margin=False
        )

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        return self.operator.safe_mask * self._action_values(table).max(axis=0)

    def run(self) -> ViabilityResult:
        safe: BoolArray = self.operator.safe_mask
        trace: IterationTrace = FixedPointIteration(self.tol, self.max_iter).run(
            self, safe.astype(np.float64)
        )
        prob: FloatArray = trace.table
        level: float = self.threshold - THRESHOLD_SLACK
        return ViabilityResult(
            mask=safe & (prob >= level),
            allowed=safe[np.newaxis] & (self._action_values(prob) >= level),
            prob=prob,
            iterations=trace.iterations,
            converged=trace.converged,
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
            action_filter=self.viability.action_filter(),
        ).solve()


# ============================================================================
# Querying a solution at continuous states
# ============================================================================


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
        node: Stencil = NearestLookup().stencil(
            self.grid, np.asarray(state, dtype=np.float64)
        )
        return float(self.actions[self.result.policy[node.rows[0], node.cols[0]]])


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


@dataclass(frozen=True, slots=True)
class CarWallDemo:
    """Robust viability, Approaches A and B, and one episode, for each lookup."""

    cfg: CarWallConfig = field(default_factory=CarWallConfig)
    gamma: float = 0.95
    n_actions: int = 17
    seed: int = 0

    @staticmethod
    def disturbances() -> tuple[FiniteDisturbance, FiniteDisturbance]:
        """(design, truth): same support, the truth puts more mass on the extremes."""
        values: FloatArray = np.array([-1.0, 0.0, 1.5])
        design = FiniteDisturbance(values, np.array([0.2, 0.6, 0.2]))
        truth = FiniteDisturbance(values, np.array([0.3, 0.4, 0.3]))
        return design, truth

    def grid(self) -> StateGrid:
        return StateGrid.uniform((-2.0, 80.0), 121, (0.0, self.cfg.v_max), 41)

    def operator(self, lookup: Lookup, design: FiniteDisturbance) -> SafetyOperator:
        return SafetyOperator(
            grid=self.grid(),
            dynamics=PointCarDynamics(self.cfg.dt, self.cfg.v_max),
            margin=BrakingMargin(self.cfg.a_brake),
            disturbance=design,
            risk=EntropicRisk(lam=2.0),
            actions=np.linspace(self.cfg.a_min, self.cfg.a_max, self.n_actions),
            gamma=self.gamma,
            lookup=lookup,
        )

    def episode(
        self, solved: SolvedSafety, truth: FiniteDisturbance
    ) -> tuple[FloatArray, float, StepInfo]:
        env = CarWallEnv(self.cfg, disturbance=truth)
        obs, info = env.reset(seed=self.seed)
        total: float = 0.0
        for _ in range(self.cfg.max_steps):
            obs, reward, terminated, truncated, info = env.step(solved.action_at(obs))
            total += reward
            if terminated or truncated:
                break
        return obs, total, info

    def run(self) -> None:
        design, truth = self.disturbances()
        for lookup in (NearestLookup(), LinearLookup()):
            op: SafetyOperator = self.operator(lookup, design)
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
            solved = SolvedSafety(op.grid, op.actions, result_b, lookup)
            obs, total, info = self.episode(solved, truth)
            viable: bool = EntropicViabilityTest(solved).is_viable(obs)
            print(
                f"  demo (truth != design): crashed={info['crashed']} "
                f"return={total:.2f} viable_at_end={viable}"
            )


if __name__ == "__main__":
    CarWallDemo().run()
