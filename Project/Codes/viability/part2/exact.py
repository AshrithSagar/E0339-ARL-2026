"""Exact values: V*_inf (min margin) and V*(beta) with certified bounds (Theorem 2A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from scipy.special import logsumexp

from viability.core.iteration import FixedPointIteration, SweepRule
from viability.core.mdp import ActionSet, FiniteMDP
from viability.core.schedules import SoftminSchedule
from viability.core.types import BoolArray, FloatArray, IntArray


@dataclass(frozen=True, slots=True)
class MinMarginResult:
    value: FloatArray  # (S,): V*_inf
    q: FloatArray  # (A, S): Q*_inf
    iterations: int

    def viable_states(self) -> BoolArray:
        """V*_inf >= 0. On a finite MDP the boundary value 0 is viable (Section 2)."""
        return self.value >= 0.0

    def viable_pairs(self) -> BoolArray:
        return self.q >= 0.0


@dataclass(frozen=True, slots=True)
class MinMarginValue(SweepRule):
    """V*_inf(x) = sup_pi ess inf min_k l(X_k), exactly.

    Greatest fixed point of V = max_a min{l, min_supp V(X1)}, started at V = l. The
    iterates decrease and only take values in the finite set {l(x)}, so the loop
    reaches the fixed point exactly (tol = 0).
    """

    mdp: FiniteMDP
    actions: ActionSet | None = None
    max_iter: int = 1_000_000

    def _pairs(self, value: FloatArray) -> FloatArray:
        return np.minimum(self.mdp.margin[np.newaxis], self.mdp.support_min(value))

    def _allowed(self) -> ActionSet:
        return self.actions if self.actions is not None else ActionSet.every(self.mdp)

    @override
    def sweep(self, table: FloatArray, k: int) -> FloatArray:
        return self._allowed().best(self._pairs(table))

    def solve(self) -> MinMarginResult:
        trace = FixedPointIteration(0.0, self.max_iter).run(
            self, self.mdp.margin.copy()
        )
        return MinMarginResult(
            value=trace.table, q=self._pairs(trace.table), iterations=trace.iterations
        )


@dataclass(frozen=True, slots=True)
class SoftminValue:
    lower: FloatArray  # (S,): certified lower bound on V*(beta)
    upper: FloatArray  # (S,): certified upper bound on V*(beta)
    q_lower: FloatArray  # (A, S)
    q_upper: FloatArray  # (A, S)
    policy: IntArray  # (S,): optimal first action (Corollary 1)
    levels: int  # truncation horizon T
    beta: float

    @property
    def value(self) -> FloatArray:
        return 0.5 * (self.lower + self.upper)

    @property
    def q(self) -> FloatArray:
        return 0.5 * (self.q_lower + self.q_upper)

    @property
    def width(self) -> float:
        return float(np.max(np.maximum(self.upper - self.lower, 0.0)))


@dataclass(frozen=True, slots=True)
class ExactSoftminValue:
    """V*(beta) and Q*(beta) by the finite-horizon recursion of Theorem 2A.

    Z*(beta, T): J_T = e^{-beta_T l}, J_k = e^{-beta_k l} + gamma min_a E J_{k+1},
    with beta_k = f^k(beta). For k > T the levels satisfy beta_k <= beta_{T+1}, so
    the tail lies in gamma^{T+1}/(1-gamma) [e^{-beta_{T+1} l_max}, e^{beta_{T+1} l_max}].
    T is the first horizon where the tail's upper bound is below rel_tol times a
    lower bound on J_0 that holds at every state. Computed in log space.
    """

    mdp: FiniteMDP
    gamma: float
    schedule: SoftminSchedule
    rel_tol: float = 1e-12
    max_levels: int = 5_000_000
    actions: ActionSet | None = None

    def _horizon(self, beta: float) -> tuple[FloatArray, float]:
        """Levels beta_0..beta_T and beta_{T+1}."""
        l_max: float = self.mdp.margin_bound
        log_g: float = float(np.log(self.gamma))
        log_tol: float = float(np.log(self.rel_tol))
        levels: list[float] = [beta]
        log_lower: float = -beta * l_max
        nxt: float = self.schedule.forward(beta)
        while len(levels) < self.max_levels:
            k: int = len(levels)
            log_tail: float = k * log_g - float(np.log1p(-self.gamma)) + nxt * l_max
            if k >= 2 and log_tail - log_lower < log_tol:
                break
            levels.append(nxt)
            log_lower = float(np.logaddexp(log_lower, k * log_g - nxt * l_max))
            nxt = self.schedule.forward(nxt)
        return np.asarray(levels), nxt

    def solve(self, beta: float) -> SoftminValue:
        mdp: FiniteMDP = self.mdp
        actions: ActionSet = (
            self.actions if self.actions is not None else ActionSet.every(mdp)
        )
        levels, beta_next = self._horizon(beta)
        horizon: int = levels.size - 1
        log_g: float = float(np.log(self.gamma))
        log_j: FloatArray = -levels[horizon] * mdp.margin
        log_j_one: FloatArray = log_j
        policy: IntArray = np.zeros(mdp.n_states, dtype=np.intp)
        for k in range(horizon - 1, -1, -1):
            log_e: FloatArray = mdp.log_expectation_exp(log_j)  # (A, S)
            if k == 0:
                log_j_one = log_j
                policy = actions.argbest(-log_e)
            log_j = np.logaddexp(-levels[k] * mdp.margin, log_g - actions.best(-log_e))
        l_max: float = mdp.margin_bound
        tail_base: float = (horizon + 1) * log_g - float(np.log1p(-self.gamma))
        log_z_lo: FloatArray = np.logaddexp(log_j, tail_base - beta_next * l_max)
        log_z_hi: FloatArray = np.logaddexp(log_j, tail_base + beta_next * l_max)
        # Z*(f(beta)) uses levels beta_1..beta_T and the same tail divided by gamma.
        log_z1_lo: FloatArray = np.logaddexp(
            log_j_one, tail_base - log_g - beta_next * l_max
        )
        log_z1_hi: FloatArray = np.logaddexp(
            log_j_one, tail_base - log_g + beta_next * l_max
        )
        here: FloatArray = -beta * mdp.margin[np.newaxis]
        q_upper: FloatArray = (
            -np.logaddexp(here, log_g + mdp.log_expectation_exp(log_z1_lo)) / beta
        )
        q_lower: FloatArray = (
            -np.logaddexp(here, log_g + mdp.log_expectation_exp(log_z1_hi)) / beta
        )
        return SoftminValue(
            lower=-log_z_hi / beta,
            upper=-log_z_lo / beta,
            q_lower=q_lower,
            q_upper=q_upper,
            policy=policy,
            levels=horizon,
            beta=beta,
        )


@dataclass(frozen=True, slots=True)
class LadderSum:
    """Lemma 1: -(1/beta) ln sum_k gamma^k exp((beta - f^k(beta)) a) -> 0 as beta -> inf."""

    gamma: float
    schedule: SoftminSchedule

    def terms_for(self, beta: float, a: float) -> int:
        """Beyond this k every term is below e^-60 times the k = 0 term."""
        return int((beta * abs(a) + 60.0) / -np.log(self.gamma)) + 10

    def value(self, beta: float, a: float) -> float:
        count: int = self.terms_for(beta, a)
        levels: FloatArray = self.schedule.levels(beta, count)
        k: FloatArray = np.arange(count, dtype=np.float64)
        return float(-logsumexp(k * np.log(self.gamma) + (beta - levels) * a) / beta)
