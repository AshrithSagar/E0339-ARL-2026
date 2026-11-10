"""
Point car approaching a wall: a gymnasium-style safety env, one shared finite
disturbance model for env and solver, a discretised entropic-discounted safety
solver (V_beta), and a robust viability kernel (F_inf).

State    s = (d, v)   distance to wall [m], speed [m/s]
Control  a            acceleration [m/s^2]
Margin   l(s) = d - v^2 / (2 * a_brake)     braking distance to the wall
Unsafe   U = {s : l(s) < 0}                 crash = {d <= 0}

Discounted operator on a finite grid, nearest-grid snapping:

    V(s) = (1 - gamma) l(s) + gamma * max_a rho[ min{ l(s), V(snap f(s, a, w)) } ]

rho is a RiskMeasure over the finite disturbance support. Limits:
    EntropicRisk(lam) -> WorstCase as lam -> infinity.
"""

# pyright: standard

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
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
        dist = state[..., 0]
        speed = state[..., 1]
        next_dist = dist - speed * self.dt
        next_speed = np.clip(speed + (accel + disturbance) * self.dt, 0.0, self.v_max)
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
# Disturbances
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

    def support(self) -> FloatArray:
        """All values the disturbance can take; viability quantifies over these."""
        return self.values

    def sample(self, rng: np.random.Generator) -> float:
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

    The env draws its disturbance from `disturbance`. Pass the same object the
    solver was built with to test the matched case; pass a different one to test
    design/true mismatch.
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
        self, *, seed: int | None = None, options: dict | None = None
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
        if crashed:
            reward: float = -self.cfg.crash_penalty
        else:
            reward = float(self._state[1]) * self.cfg.dt
        return self._state.copy(), reward, terminated, truncated, self._info(w)

    def is_unsafe(self, state: FloatArray) -> bool:
        return bool(self.margin(np.asarray(state, dtype=np.float64)) < 0.0)

    def _info(self, w: float) -> dict[str, float | bool]:
        margin = float(self.margin(self._state))
        return {
            "margin": margin,
            "unsafe": margin < 0.0,
            "crashed": bool(self._state[0] <= 0.0),
            "disturbance": w,
        }


# ============================================================================
# Discretised grid with nearest-grid snapping
# ============================================================================


@dataclass(frozen=True, slots=True)
class StateGrid:
    distance: FloatArray
    speed: FloatArray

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

    def snap(self, states: FloatArray) -> tuple[IntArray, IntArray]:
        """Nearest grid index per coordinate. Out-of-range states clamp to the edge."""
        i: IntArray = np.abs(states[..., 0, None] - self.distance).argmin(axis=-1)
        j: IntArray = np.abs(states[..., 1, None] - self.speed).argmin(axis=-1)
        return i, j


# ============================================================================
# Bellman operator and value iteration (V_beta family)
# ============================================================================


@dataclass(frozen=True, slots=True)
class SafetyOperator:
    grid: StateGrid
    dynamics: Dynamics
    margin: SafetyMargin
    disturbance: FiniteDisturbance
    risk: RiskMeasure
    actions: FloatArray
    gamma: float

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if self.actions.ndim != 1 or self.actions.size == 0:
            raise ValueError("actions must be a non-empty 1-D array")

    def _lookup(self, value: FloatArray, states: FloatArray) -> FloatArray:
        i, j = self.grid.snap(states)
        return value[i, j]

    def payoffs(self, value: FloatArray, accel: float) -> FloatArray:
        """Shape (W, Nd, Nv): min{l(s), V(snap f(s, a, w_j))} over the support."""
        states: FloatArray = self.grid.points()
        here: FloatArray = self.margin(states)
        branches: list[NDArray] = [
            np.minimum(
                here,
                self._lookup(value, self.dynamics.step(states, accel, float(w))),
            )
            for w in self.disturbance.values
        ]
        return np.stack(branches)

    def q_values(self, value: FloatArray) -> FloatArray:
        """Shape (A, Nd, Nv): risk-aggregated payoff for each action."""
        return np.stack(
            [
                self.risk.aggregate(
                    self.payoffs(value, float(a)), self.disturbance.probs
                )
                for a in self.actions
            ]
        )

    def apply(self, value: FloatArray) -> FloatArray:
        here: FloatArray = self.margin(self.grid.points())
        best: FloatArray = self.q_values(value).max(axis=0)
        return (1.0 - self.gamma) * here + self.gamma * best


@dataclass(frozen=True, slots=True)
class SolveResult:
    value: FloatArray  # (Nd, Nv)
    policy: IntArray  # (Nd, Nv): index into actions
    iterations: int
    residual: float
    converged: bool


@dataclass(frozen=True, slots=True)
class ValueIterationSolver:
    operator: SafetyOperator
    tol: float = 1e-6
    max_iter: int = 2000

    def solve(self) -> SolveResult:
        value: FloatArray = self.operator.margin(self.operator.grid.points())
        residual: float = float("inf")
        iterations: int = 0
        for iterations in range(1, self.max_iter + 1):
            new_value: FloatArray = self.operator.apply(value)
            residual = float(np.max(np.abs(new_value - value)))
            value = new_value
            if residual < self.tol:
                break
        policy: IntArray = self.operator.q_values(value).argmax(axis=0)
        return SolveResult(
            value=value,
            policy=policy,
            iterations=iterations,
            residual=residual,
            converged=residual < self.tol,
        )


@dataclass(frozen=True, slots=True)
class SolvedSafety:
    """Queries a solved value table at continuous states (nearest snap)."""

    grid: StateGrid
    actions: FloatArray
    result: SolveResult

    def value_at(self, state: FloatArray) -> float:
        i, j = self.grid.snap(np.asarray(state, dtype=np.float64))
        return float(self.result.value[i, j])

    def action_at(self, state: FloatArray) -> float:
        i, j = self.grid.snap(np.asarray(state, dtype=np.float64))
        return float(self.actions[self.result.policy[i, j]])


# ============================================================================
# Robust viability kernel (F_inf / viable set on the grid)
# ============================================================================


@dataclass(frozen=True, slots=True)
class ViabilityResult:
    mask: BoolArray  # (Nd, Nv): grid states in the viability kernel
    greedy: IntArray  # (Nd, Nv): action index that keeps the state inside, -1 if none
    iterations: int


@dataclass(frozen=True, slots=True)
class RobustViabilityKernel:
    """
    Largest K subset of {l >= 0} such that every s in K has an action a with
    snap(f(s, a, w)) in K for every w in the disturbance support.

    Computed as the greatest fixed point of K <- K & Pre(K), which decreases
    monotonically on the finite grid and therefore terminates.
    """

    operator: SafetyOperator
    max_iter: int = 100_000

    def _robust_ok(self, pts: FloatArray, keep: BoolArray, accel: float) -> BoolArray:
        grid: StateGrid = self.operator.grid
        ok: BoolArray = np.ones(grid.shape, dtype=bool)
        for w in self.operator.disturbance.support():
            i, j = grid.snap(self.operator.dynamics.step(pts, accel, float(w)))
            ok &= keep[i, j]
        return ok

    def _pre(self, pts: FloatArray, keep: BoolArray) -> BoolArray:
        """Per-action robust-ok masks, shape (A, Nd, Nv)."""
        return np.stack(
            [self._robust_ok(pts, keep, float(a)) for a in self.operator.actions]
        )

    def compute(self) -> ViabilityResult:
        grid: StateGrid = self.operator.grid
        pts: FloatArray = grid.points()
        keep: BoolArray = self.operator.margin(pts) >= 0.0
        k: int = 0
        for k in range(1, self.max_iter + 1):
            new_keep: BoolArray = keep & self._pre(pts, keep).any(axis=0)
            if np.array_equal(new_keep, keep):
                break
            keep = new_keep
        ok: BoolArray = self._pre(pts, keep)
        greedy: IntArray = np.where(
            keep & ok.any(axis=0), ok.argmax(axis=0), -1
        ).astype(np.intp)
        return ViabilityResult(mask=keep, greedy=greedy, iterations=k)


@dataclass(frozen=True, slots=True)
class EntropicViabilityTest:
    """Declares x viable at level eps when V_beta(x) >= eps."""

    solved: SolvedSafety
    eps: float = 0.0

    def is_viable(self, state: FloatArray) -> bool:
        return self.solved.value_at(state) >= self.eps


# ============================================================================
# Demo: matched disturbance, plus a shifted true disturbance for the mismatch
# ============================================================================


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
    design: FiniteDisturbance = FiniteDisturbance(
        np.array([-1.0, 0.0, 1.5]), np.array([0.2, 0.6, 0.2])
    )
    truth: FiniteDisturbance = FiniteDisturbance(
        np.array([-1.0, 0.0, 1.5]), np.array([0.3, 0.4, 0.3])
    )

    operator: SafetyOperator = SafetyOperator(
        grid=grid,
        dynamics=PointCarDynamics(cfg.dt, cfg.v_max),
        margin=BrakingMargin(cfg.a_brake),
        disturbance=design,
        risk=EntropicRisk(lam=2.0),
        actions=np.linspace(cfg.a_min, cfg.a_max, 17),
        gamma=0.95,
    )
    result: SolveResult = ValueIterationSolver(operator).solve()
    print(
        f"V_beta solve: converged={result.converged} "
        f"iterations={result.iterations} residual={result.residual:.2e}"
    )

    kernel: ViabilityResult = RobustViabilityKernel(operator).compute()
    print(
        f"viability kernel: fraction={kernel.mask.mean():.4f} "
        f"iterations={kernel.iterations}"
    )

    solved: SolvedSafety = SolvedSafety(grid, operator.actions, result)
    test: EntropicViabilityTest = EntropicViabilityTest(solved, eps=0.0)
    env: CarWallEnv = CarWallEnv(cfg, disturbance=truth)
    obs, info = env.reset(seed=0)
    total: float = 0.0
    for _ in range(cfg.max_steps):
        obs, reward, terminated, truncated, info = env.step(solved.action_at(obs))
        total += reward
        if terminated or truncated:
            break
    print(
        f"demo episode (true != design): crashed={info['crashed']} "
        f"return={total:.2f} viable_at_start={test.is_viable(obs)}"
    )


if __name__ == "__main__":
    main()
