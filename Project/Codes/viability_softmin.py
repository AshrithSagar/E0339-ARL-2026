"""
Softmin relaxation of viability on the car-wall problem.

Everything runs on a finite MDP built from the car-wall grid, which is the setting
the theorems are proved in. A `Lookup` from car_wall.py becomes a transition
kernel: the successor f(s, a, w) is replaced by the stencil nodes of the lookup,
reached with probability P(w) * weight.

Part I (Props 5-7): entropic risk of the discounted return
    Margin under Assumption 1:  l_I(x) = min(l(x), 0) <= 0
    (T^lam Q)(x,a) = l_I(x) - (1/lam) ln sum_x' P(x'|x,a) exp(-gamma lam max_b Q(x',b))
    Q_0 = Q*_P (risk neutral),  Q_k = T^{gamma^-k} Q_{k-1}
    (x, a) is non-viable  <=>  Q_k(x, a) < -gamma^k c_gamma  for some k,
    c_gamma = gamma^2 (l_max - l_min)^2 / (8 (1 - gamma)^2).

Part II (Thms 2-5): softmin value, l is the real safety margin
    (T^beta V)(x) = -(1/beta) ln min_a [ e^{-beta l(x)} + gamma E[ e^{-f(beta) V(X1)} | x, a ] ]
    beta_{k+1} = f^{-1}(beta_k),  V_{k+1} = T^{beta_{k+1}} V_k  ->  V*_inf
    V*_inf(x) = sup_pi essinf min_k l(X_k);  V*_inf > 0 certifies viability.

Reference: on a finite MDP V*_inf is computed exactly by MinMarginValue.

Approaches A and B (candidates in the PDF, not covered by its theorems):
    A  forbid flagged pairs inside the Part I iteration as they are flagged
    B  run Part I to the end, then run Part II restricted to unflagged pairs
Forbidden pairs are excluded from the max, not multiplied by an indicator: with
larger-is-better values a zeroed pair would beat every unsafe value.

Run:  uv run viability_softmin.py
"""

# pyright: standard

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Final, override

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

from car_wall import (
    AxisLocator,
    BoolArray,
    BrakingMargin,
    CarWallConfig,
    CarWallEnv,
    Dynamics,
    FiniteDisturbance,
    FixedPointIteration,
    FloatArray,
    IntArray,
    LinearLookup,
    Lookup,
    NearestLookup,
    PointCarDynamics,
    SafetyMargin,
    StateGrid,
    SweepRule,
)

# Largest log(lambda) the Part I iteration may reach; keeps gamma*lam*|Q| finite.
_MAX_LOG_LAMBDA: Final[float] = 575.0


# ============================================================================
# Finite MDP
# ============================================================================


@dataclass(frozen=True, slots=True)
class FiniteMDP:
    """Finite MDP with a margin l(x) and, per (a, x), successors with probabilities.

    `successors` and `probs` have shape (A, S, M). Each row of `probs` is
    nonnegative and sums to one; entries with probability 0 are padding and are
    ignored by every operation.
    """

    margin: FloatArray  # (S,)
    successors: IntArray  # (A, S, M)
    probs: FloatArray  # (A, S, M)
    _support: BoolArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.margin.ndim != 1:
            raise ValueError("margin must be 1-D")
        if self.successors.shape != self.probs.shape or self.probs.ndim != 3:
            raise ValueError("successors and probs must share shape (A, S, M)")
        if self.probs.shape[1] != self.margin.size:
            raise ValueError("second axis of probs must match the number of states")
        if np.any(self.probs < 0.0) or not np.allclose(self.probs.sum(axis=-1), 1.0):
            raise ValueError("each transition row must be nonnegative and sum to one")
        if self.successors.min() < 0 or self.successors.max() >= self.margin.size:
            raise ValueError("successor index out of range")
        object.__setattr__(self, "_support", self.probs > 0.0)

    @property
    def n_states(self) -> int:
        return self.margin.size

    @property
    def n_actions(self) -> int:
        return self.probs.shape[0]

    def with_margin(self, margin: FloatArray) -> FiniteMDP:
        return replace(self, margin=margin)

    def gather(self, table: FloatArray) -> FloatArray:
        """Shape (A, S, M): table at every successor."""
        return table[self.successors]

    def expectation(self, table: FloatArray) -> FloatArray:
        """Shape (A, S): E[table(X1) | x, a]."""
        return np.sum(self.probs * self.gather(table), axis=-1)

    def support_min(self, table: FloatArray) -> FloatArray:
        """Shape (A, S): min of table over successors with positive probability."""
        return np.where(self._support, self.gather(table), np.inf).min(axis=-1)

    def log_expectation_exp(self, exponent: FloatArray) -> FloatArray:
        """Shape (A, S): ln E[exp(exponent(X1)) | x, a], computed stably."""
        return np.asarray(
            logsumexp(self.gather(exponent), b=self.probs, axis=-1), dtype=np.float64
        )


@dataclass(frozen=True, slots=True)
class ActionSet:
    """Allowed (action, state) pairs. A state with no allowed action may use any."""

    allowed: BoolArray  # (A, S)

    @classmethod
    def every(cls, mdp: FiniteMDP) -> ActionSet:
        return cls(np.ones((mdp.n_actions, mdp.n_states), dtype=np.bool_))

    def effective(self) -> BoolArray:
        return self.allowed | ~self.allowed.any(axis=0)[np.newaxis]

    def best(self, q: FloatArray) -> FloatArray:
        """Shape (S,): max over allowed actions."""
        return np.where(self.effective(), q, -np.inf).max(axis=0)

    def argbest(self, q: FloatArray) -> IntArray:
        """Shape (S,): index of the best allowed action."""
        return np.where(self.effective(), q, -np.inf).argmax(axis=0).astype(np.intp)


# ============================================================================
# Car-wall grid as a finite MDP
# ============================================================================


@dataclass(frozen=True, slots=True)
class GridMDP:
    """A finite MDP whose states are the nodes of a StateGrid (flattened C-order)."""

    grid: StateGrid
    actions: FloatArray
    mdp: FiniteMDP

    def to_grid[T: np.generic](self, flat: NDArray[T]) -> NDArray[T]:
        """Reshape (..., S) to (..., Nd, Nv), keeping the element type."""
        return flat.reshape(*flat.shape[:-1], *self.grid.shape)

    def node_index(self, state: FloatArray) -> int:
        s: FloatArray = np.asarray(state, dtype=np.float64)
        i: int = int(AxisLocator.nearest(self.grid.distance, s[..., 0]))
        j: int = int(AxisLocator.nearest(self.grid.speed, s[..., 1]))
        return i * self.grid.shape[1] + j


@dataclass(frozen=True, slots=True)
class CarWallMDPBuilder:
    """Turns grid + dynamics + disturbance + lookup into a finite MDP.

    For each (a, node, w) the lookup's stencil nodes become successors with
    probability P(w) * weight, so M = J * K successors per (a, node).
    """

    grid: StateGrid
    dynamics: Dynamics
    margin: SafetyMargin
    disturbance: FiniteDisturbance
    actions: FloatArray
    lookup: Lookup

    def _kernel_for(self, accel: float) -> tuple[IntArray, FloatArray]:
        points: FloatArray = self.grid.points()
        n_speed: int = self.grid.shape[1]
        successors: list[IntArray] = []
        probs: list[FloatArray] = []
        for w, p in zip(self.disturbance.values, self.disturbance.probs, strict=True):
            stencil = self.lookup.stencil(
                self.grid, self.dynamics.step(points, accel, float(w))
            )
            k: int = stencil.rows.shape[0]
            successors.append((stencil.rows * n_speed + stencil.cols).reshape(k, -1))
            probs.append(float(p) * stencil.weights.reshape(k, -1))
        return (
            np.concatenate(successors).T.astype(np.intp),
            np.concatenate(probs).T,
        )

    def build(self) -> GridMDP:
        kernels: list[tuple[IntArray, FloatArray]] = [
            self._kernel_for(float(a)) for a in self.actions
        ]
        mdp = FiniteMDP(
            margin=self.margin(self.grid.points()).ravel(),
            successors=np.stack([s for s, _ in kernels]),
            probs=np.stack([p for _, p in kernels]),
        )
        return GridMDP(grid=self.grid, actions=self.actions, mdp=mdp)


# ============================================================================
# Exact reference: V*_inf = sup_pi essinf min_k l(X_k)
# ============================================================================


@dataclass(frozen=True, slots=True)
class MinMarginResult:
    value: FloatArray  # (S,): V*_inf
    q: FloatArray  # (A, S): Q*_inf
    iterations: int

    def viable_states(self) -> BoolArray:
        """V*_inf >= 0. On a finite MDP the boundary case 0 is viable (PDF, Section 2)."""
        return self.value >= 0.0

    def viable_pairs(self) -> BoolArray:
        return self.q >= 0.0


@dataclass(frozen=True, slots=True)
class MinMarginValue:
    """Greatest fixed point of V = min{l, max_a min_supp V(X1)}, started at V = l.

    The iterates decrease and only take values in the finite set {l(x)}, so the
    iteration terminates exactly. Q*_inf(x, a) = min{l(x), min_supp V*_inf(X1)}.
    """

    mdp: FiniteMDP
    max_iter: int = 100_000

    def _pair_values(self, value: FloatArray) -> FloatArray:
        return np.minimum(self.mdp.margin[np.newaxis], self.mdp.support_min(value))

    def solve(self) -> MinMarginResult:
        value: FloatArray = self.mdp.margin.copy()
        k: int = 0
        for k in range(1, self.max_iter + 1):
            new_value: FloatArray = self._pair_values(value).max(axis=0)
            if np.array_equal(new_value, value):
                break
            value = new_value
        return MinMarginResult(value=value, q=self._pair_values(value), iterations=k)


# ============================================================================
# Part I: entropic risk of the discounted return (Props 5-7)
# ============================================================================


@dataclass(frozen=True, slots=True)
class DiscountedReturnModel:
    """Part I setting: Assumption 1 margin l_I = min(l, 0) and discount gamma."""

    mdp: FiniteMDP  # margin already satisfies Assumption 1
    gamma: float

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if np.any(self.mdp.margin > 0.0):
            raise ValueError("Assumption 1: the margin must be <= 0 everywhere")

    @classmethod
    def from_safety_margin(cls, mdp: FiniteMDP, gamma: float) -> DiscountedReturnModel:
        return cls(mdp.with_margin(np.minimum(mdp.margin, 0.0)), gamma)

    @property
    def c_gamma(self) -> float:
        """Prop 6: c_gamma = gamma^2 (l_max - l_min)^2 / (8 (1 - gamma)^2)."""
        span: float = float(self.mdp.margin.max() - self.mdp.margin.min())
        return self.gamma**2 * span**2 / (8.0 * (1.0 - self.gamma) ** 2)


@dataclass(frozen=True, slots=True)
class RiskNeutralQSolver(SweepRule):
    """Q*_P = sup_pi E[G]: fixed point of Q = l + gamma E[max_b Q(X1, b)]."""

    model: DiscountedReturnModel
    tol: float = 1e-10
    max_iter: int = 100_000

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        return mdp.margin[np.newaxis] + self.model.gamma * mdp.expectation(
            table.max(axis=0)
        )

    def solve(self) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        initial: FloatArray = np.tile(mdp.margin, (mdp.n_actions, 1))
        return FixedPointIteration(self.tol, self.max_iter).run(self, initial).table


@dataclass(frozen=True, slots=True)
class EntropicReturnOperator:
    """Prop 5: (T^lam Q)(x,a) = l(x) - (1/lam) ln E[exp(-gamma lam max_b Q(X1,b))]."""

    model: DiscountedReturnModel

    def apply(self, q: FloatArray, lam: float, actions: ActionSet) -> FloatArray:
        mdp: FiniteMDP = self.model.mdp
        next_value: FloatArray = actions.best(q)
        exponent: FloatArray = -self.model.gamma * lam * next_value
        return mdp.margin[np.newaxis] - mdp.log_expectation_exp(exponent) / lam


@dataclass(frozen=True, slots=True)
class DetectionResult:
    q: FloatArray  # (A, S): last iterate Q_K
    first_flag: IntArray  # (A, S): first k with Q_k < -gamma^k c_gamma, -1 if never
    iterations: int
    c_gamma: float

    def flagged(self) -> BoolArray:
        """Pairs certified non-viable."""
        return self.first_flag >= 0

    def action_set(self) -> ActionSet:
        """Unflagged pairs: F_inf of the PDF, used by Approach B."""
        return ActionSet(~self.flagged())


@dataclass(frozen=True, slots=True)
class NonViabilityDetector:
    """
    Prop 7: Q_0 = Q*_P, Q_k = T^{gamma^-k} Q_{k-1}; flag (x, a) once
    Q_k(x, a) < -gamma^k c_gamma.

    mask_flagged=False is the PDF's procedure: every flag is sound, and every
    non-viable pair is flagged for k large enough.
    mask_flagged=True is Approach A: flagged pairs are excluded from max_b as soon
    as they are flagged. Prop 7 does not cover this variant.
    """

    model: DiscountedReturnModel
    n_iter: int = 600
    mask_flagged: bool = False

    def __post_init__(self) -> None:
        if self.n_iter * -np.log(self.model.gamma) > _MAX_LOG_LAMBDA:
            raise ValueError("n_iter too large: gamma^-n_iter would overflow")

    def run(self) -> DetectionResult:
        model: DiscountedReturnModel = self.model
        operator = EntropicReturnOperator(model)
        c_gamma: float = model.c_gamma
        every: ActionSet = ActionSet.every(model.mdp)
        q: FloatArray = RiskNeutralQSolver(model).solve()
        first_flag: IntArray = np.where(q < -c_gamma, 0, -1).astype(np.intp)
        for k in range(1, self.n_iter + 1):
            actions: ActionSet = (
                ActionSet(first_flag < 0) if self.mask_flagged else every
            )
            q = operator.apply(q, model.gamma ** (-k), actions)
            newly: BoolArray = (first_flag < 0) & (q < -(model.gamma**k) * c_gamma)
            first_flag[newly] = k
        return DetectionResult(
            q=q, first_flag=first_flag, iterations=self.n_iter, c_gamma=c_gamma
        )


# ============================================================================
# Part II: the softmin relaxation (Thms 2A-5B)
# ============================================================================


class SoftminSchedule(ABC):
    """The map f: continuous bijection, f(0) = 0, 0 < f(b)/b < 1, f(b) - b -> 0."""

    @abstractmethod
    def forward(self, beta: float) -> float: ...

    @abstractmethod
    def inverse(self, beta: float) -> float: ...

    def modulus(self, beta: float) -> float:
        """Lemma 5: T^beta contracts with modulus f(beta) / beta."""
        return self.forward(beta) / beta


@dataclass(frozen=True, slots=True)
class RationalSchedule(SoftminSchedule):
    """f(b) = b^3 / (b^2 + c^2).

    Odd and strictly increasing; f(b)/b = b^2 / (b^2 + c^2) in (0, 1) and
    f(b) - b = -c^2 b / (b^2 + c^2) -> 0. Since f(b) >= b - c/2, the inverse of
    y > 0 lies in [y, y + c] and is found by bisection.
    """

    scale: float = 1.0
    bisection_steps: int = 200

    def __post_init__(self) -> None:
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")

    @override
    def forward(self, beta: float) -> float:
        return beta**3 / (beta**2 + self.scale**2)

    @override
    def inverse(self, beta: float) -> float:
        if beta == 0.0:
            return 0.0
        if beta < 0.0:
            return -self.inverse(-beta)
        lo, hi = beta, beta + self.scale
        for _ in range(self.bisection_steps):
            mid: float = 0.5 * (lo + hi)
            if self.forward(mid) < beta:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15 * hi:
                break
        return 0.5 * (lo + hi)


@dataclass(frozen=True, slots=True)
class BetaLadder:
    """beta_{k+1} = f^{-1}(beta_k) from beta_0 until beta_target (or max_steps)."""

    schedule: SoftminSchedule
    beta0: float = 1.0
    beta_target: float = 50.0
    max_steps: int = 100_000

    def __post_init__(self) -> None:
        if self.beta0 <= 0.0 or self.beta_target <= self.beta0:
            raise ValueError("need 0 < beta0 < beta_target")

    def levels(self) -> FloatArray:
        """beta_1, ..., beta_K (beta_0 excluded)."""
        betas: list[float] = []
        beta: float = self.beta0
        while beta < self.beta_target and len(betas) < self.max_steps:
            beta = self.schedule.inverse(beta)
            betas.append(beta)
        return np.asarray(betas, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SoftminOperator:
    """Thm 2A: T^beta on V, and Thm 2B: T^beta_Q on Q."""

    mdp: FiniteMDP
    gamma: float
    schedule: SoftminSchedule

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")

    def backup(self, next_value: FloatArray, beta: float) -> FloatArray:
        """Shape (A, S): -(1/beta) ln( e^{-beta l(x)} + gamma E[e^{-f(beta) V(X1)}] )."""
        continuation: FloatArray = np.log(self.gamma) + self.mdp.log_expectation_exp(
            -self.schedule.forward(beta) * next_value
        )
        here: FloatArray = -beta * self.mdp.margin[np.newaxis]
        return -np.logaddexp(here, continuation) / beta

    def apply_v(self, value: FloatArray, beta: float, actions: ActionSet) -> FloatArray:
        return actions.best(self.backup(value, beta))

    def apply_q(self, q: FloatArray, beta: float, actions: ActionSet) -> FloatArray:
        return self.backup(actions.best(q), beta)


@dataclass(frozen=True, slots=True)
class SoftminResult:
    q: FloatArray  # (A, S): Q_K
    value: FloatArray  # (S,): best allowed Q_K
    policy: IntArray  # (S,): greedy action index
    betas: FloatArray  # beta_1 .. beta_K

    @property
    def iterations(self) -> int:
        return self.betas.size

    @property
    def final_beta(self) -> float:
        return float(self.betas[-1]) if self.betas.size else float("nan")


@dataclass(frozen=True, slots=True)
class SoftminIteration:
    """Thm 5A / 5B: one sweep per level, V_{k+1} = T^{beta_{k+1}} V_k."""

    operator: SoftminOperator
    ladder: BetaLadder
    actions: ActionSet | None = None

    def _actions(self) -> ActionSet:
        return (
            self.actions
            if self.actions is not None
            else ActionSet.every(self.operator.mdp)
        )

    def run_v(self, value0: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
        """(V_K, betas). V_0 defaults to the margin; any bounded V_0 works."""
        actions: ActionSet = self._actions()
        value: FloatArray = (
            self.operator.mdp.margin.copy() if value0 is None else value0.copy()
        )
        betas: FloatArray = self.ladder.levels()
        for beta in betas:
            value = self.operator.apply_v(value, float(beta), actions)
        return value, betas

    def run_q(self, q0: FloatArray | None = None) -> SoftminResult:
        actions: ActionSet = self._actions()
        mdp: FiniteMDP = self.operator.mdp
        q: FloatArray = (
            np.tile(mdp.margin, (mdp.n_actions, 1)) if q0 is None else q0.copy()
        )
        betas: FloatArray = self.ladder.levels()
        for beta in betas:
            q = self.operator.apply_q(q, float(beta), actions)
        return SoftminResult(
            q=q, value=actions.best(q), policy=actions.argbest(q), betas=betas
        )


# ============================================================================
# Policies on the continuous environment
# ============================================================================


@dataclass(frozen=True, slots=True)
class GridPolicy:
    """Acts on a continuous state by snapping it to the nearest grid node."""

    grid_mdp: GridMDP
    table: IntArray  # (S,)

    def action_at(self, state: FloatArray) -> float:
        return float(self.grid_mdp.actions[self.table[self.grid_mdp.node_index(state)]])


@dataclass(frozen=True, slots=True)
class RolloutGroup:
    label: str
    episodes: int
    crashes: int


@dataclass(frozen=True, slots=True)
class RolloutEvaluator:
    """Runs a GridPolicy in CarWallEnv from grid nodes chosen by the exact reference.

    Two start groups, both moving (speed >= min_speed) and currently safe (l >= 0):
    viable nodes, and safe-but-non-viable nodes. Each episode starts exactly at
    its node; the env then evolves continuously under the TRUE disturbance law.
    """

    cfg: CarWallConfig
    truth: FiniteDisturbance
    grid_mdp: GridMDP
    reference: MinMarginResult
    episodes_per_group: int = 100
    min_speed: float = 5.0
    seed: int = 0

    def _start_nodes(self, group: BoolArray) -> IntArray:
        speeds: FloatArray = self.grid_mdp.grid.points().reshape(-1, 2)[:, 1]
        candidates: IntArray = np.flatnonzero(group & (speeds >= self.min_speed))
        rng = np.random.default_rng(self.seed)
        size: int = min(self.episodes_per_group, candidates.size)
        return rng.choice(candidates, size=size, replace=False).astype(np.intp)

    def _crashes(self, policy: GridPolicy, node: int, seed: int) -> bool:
        d, v = (float(x) for x in self.grid_mdp.grid.points().reshape(-1, 2)[node])
        env = CarWallEnv(
            replace(self.cfg, init_distance=(d, d), init_speed=(v, v)),
            disturbance=self.truth,
        )
        obs, info = env.reset(seed=seed)
        for _ in range(self.cfg.max_steps):
            obs, _, terminated, truncated, info = env.step(policy.action_at(obs))
            if terminated or truncated:
                break
        return bool(info["crashed"])

    def evaluate(self, policy: GridPolicy) -> tuple[RolloutGroup, ...]:
        safe: BoolArray = self.grid_mdp.mdp.margin >= 0.0
        viable: BoolArray = self.reference.viable_states()
        groups: list[RolloutGroup] = []
        for label, members in (
            ("viable", viable),
            ("safe, non-viable", safe & ~viable),
        ):
            nodes: IntArray = self._start_nodes(members)
            crashes: int = sum(
                self._crashes(policy, int(node), seed)
                for seed, node in enumerate(nodes)
            )
            groups.append(RolloutGroup(label, int(nodes.size), crashes))
        return tuple(groups)


# ============================================================================
# Study
# ============================================================================


@dataclass(frozen=True, slots=True)
class SoftminViabilityStudy:
    """Reference, Part II softmin, Part I detection, Approaches A and B, rollouts."""

    cfg: CarWallConfig = field(default_factory=CarWallConfig)
    gamma: float = 0.95
    n_distance: int = 121
    n_speed: int = 121  # 0.25 m/s spacing: coarser grids cannot represent braking
    n_actions: int = 17
    a_min: float = -4.0
    schedule: SoftminSchedule = field(default_factory=lambda: RationalSchedule(5.0))
    beta0: float = 1.0
    beta_target: float = 200.0
    detection_iters: int = 600

    @staticmethod
    def disturbances() -> tuple[FiniteDisturbance, FiniteDisturbance]:
        """(design, truth): same support, the truth puts more mass on the extremes."""
        values: FloatArray = np.array([-1.0, 0.0, 1.5])
        return (
            FiniteDisturbance(values, np.array([0.2, 0.6, 0.2])),
            FiniteDisturbance(values, np.array([0.3, 0.4, 0.3])),
        )

    def build(self, lookup: Lookup, design: FiniteDisturbance) -> GridMDP:
        return CarWallMDPBuilder(
            grid=StateGrid.uniform(
                (-2.0, 80.0), self.n_distance, (0.0, self.cfg.v_max), self.n_speed
            ),
            dynamics=PointCarDynamics(self.cfg.dt, self.cfg.v_max),
            margin=BrakingMargin(self.cfg.a_brake),
            disturbance=design,
            actions=np.linspace(self.a_min, self.cfg.a_max, self.n_actions),
            lookup=lookup,
        ).build()

    @staticmethod
    def _report_detection(
        label: str, found: DetectionResult, nonviable: BoolArray
    ) -> None:
        flagged: BoolArray = found.flagged()
        print(
            f"  {label}: flagged {int(flagged.sum())} of {int(nonviable.sum())} "
            f"non-viable pairs, false flags={int(np.sum(flagged & ~nonviable))}, "
            f"missed={int(np.sum(nonviable & ~flagged))}"
        )

    def run(self) -> None:
        design, truth = self.disturbances()
        ladder = BetaLadder(self.schedule, self.beta0, self.beta_target)
        for lookup in (NearestLookup(), LinearLookup()):
            grid_mdp: GridMDP = self.build(lookup, design)
            mdp: FiniteMDP = grid_mdp.mdp
            print(
                f"== {type(lookup).__name__}: {mdp.n_states} states, "
                f"{mdp.n_actions} actions, {mdp.probs.shape[-1]} successors per pair"
            )

            reference: MinMarginResult = MinMarginValue(mdp).solve()
            viable: BoolArray = reference.viable_states()
            print(
                f"  reference V*_inf: viable fraction={viable.mean():.4f} "
                f"(exact, {reference.iterations} sweeps)"
            )

            softmin = SoftminIteration(
                SoftminOperator(mdp, self.gamma, self.schedule), ladder
            )
            part2: SoftminResult = softmin.run_q()
            predicted: BoolArray = part2.value >= 0.0
            unsafe_side: BoolArray = reference.value < 0.0
            error: float = float(
                np.max(np.abs(part2.value - reference.value)[unsafe_side])
            )
            print(
                f"  Part II softmin: beta={part2.final_beta:.1f} after "
                f"{part2.iterations} sweeps; sign agreement="
                f"{np.mean(predicted == viable):.4f} (false viable="
                f"{int(np.sum(predicted & ~viable))}, missed viable="
                f"{int(np.sum(~predicted & viable))}); max error where V*_inf<0 "
                f"={error:.2f}; V on viable states in "
                f"[{part2.value[viable].min():.3f}, {part2.value[viable].max():.3f}]"
            )

            model = DiscountedReturnModel.from_safety_margin(mdp, self.gamma)
            nonviable: BoolArray = ~reference.viable_pairs()
            detection: DetectionResult = NonViabilityDetector(
                model, self.detection_iters, mask_flagged=False
            ).run()
            approach_a: DetectionResult = NonViabilityDetector(
                model, self.detection_iters, mask_flagged=True
            ).run()
            for label, found in (
                ("Part I (Prop 7)", detection),
                ("Approach A", approach_a),
            ):
                self._report_detection(label, found, nonviable)

            restricted = SoftminIteration(
                SoftminOperator(mdp, self.gamma, self.schedule),
                ladder,
                detection.action_set(),
            ).run_q()
            evaluator = RolloutEvaluator(self.cfg, truth, grid_mdp, reference)
            for label, result in (("Part II", part2), ("Approach B", restricted)):
                groups: tuple[RolloutGroup, ...] = evaluator.evaluate(
                    GridPolicy(grid_mdp, result.policy)
                )
                summary: str = ", ".join(
                    f"{g.label} starts: {g.crashes}/{g.episodes} crashed"
                    for g in groups
                )
                print(f"  rollouts {label} (true law): {summary}")


if __name__ == "__main__":
    SoftminViabilityStudy().run()
