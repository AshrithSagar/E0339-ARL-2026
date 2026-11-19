"""Sections 2-8: exact values, Bellman equations, contraction, iteration."""

# pyright: standard

from __future__ import annotations

import numpy as np
import pytest

from viability.core import ActionSet, BetaLadder, PowerRationalSchedule
from viability.core.types import FloatArray
from viability.examples import AbsorbingToy, CarWallExample, SlipperyGridworld
from viability.part2 import (
    AsyncSoftminIteration,
    ExactSoftminValue,
    GaussSeidelScheme,
    LadderSum,
    MinMarginValue,
    SoftminIteration,
    SoftminOperator,
    SynchronousScheme,
)

GAMMA: float = 0.95
SCHED = PowerRationalSchedule(5.0, 2.0)


class TestExactValues:
    @pytest.mark.parametrize("level", [-3.0, 2.0, 40.0])
    @pytest.mark.parametrize("beta", [1.0, 20.0, 150.0])
    def test_absorbing_toy_inside_certified_bounds(
        self, level: float, beta: float
    ) -> None:
        toy = AbsorbingToy(level)
        sv = ExactSoftminValue(toy.build().mdp, GAMMA, SCHED).solve(beta)
        exact: float = toy.softmin_value(beta, GAMMA, SCHED)
        assert sv.lower[0] - 1e-12 <= exact <= sv.upper[0] + 1e-12

    def test_min_margin_on_gridworld_gaps(self) -> None:
        world = SlipperyGridworld()
        viable = world.picture(
            MinMarginValue(world.build().mdp).solve().viable_states().astype(float)
        )
        assert viable[3, 6] == 0.0 and viable[6, 6] == 0.0  # 1-wide gaps through lava
        assert viable[4, 3] == 1.0 and viable[5, 3] == 1.0  # the 2-row corridor

    def test_lemma_1(self) -> None:
        ladder = LadderSum(GAMMA, SCHED)
        for a in (-2.0, 2.0):
            assert abs(ladder.value(1000.0, a)) < abs(ladder.value(1.0, a))


class TestOperators:
    mdp = SlipperyGridworld().build().mdp

    def test_lemma_5_contraction(self) -> None:
        operator = SoftminOperator(self.mdp, GAMMA, SCHED)
        every = ActionSet.every(self.mdp)
        rng = np.random.default_rng(0)
        for beta in (0.5, 5.0, 50.0):
            v1: FloatArray = self.mdp.margin + rng.normal(0.0, 3.0, self.mdp.n_states)
            v2: FloatArray = v1 + rng.normal(0.0, 1.0, self.mdp.n_states)
            gap = np.max(
                np.abs(
                    operator.apply_v(v1, beta, every)
                    - operator.apply_v(v2, beta, every)
                )
            )
            assert gap <= SCHED.modulus(beta) * np.max(np.abs(v1 - v2)) * (1 + 1e-12)

    @pytest.mark.parametrize("beta", [2.0, 40.0])
    def test_theorem_2a(self, beta: float) -> None:
        solver = ExactSoftminValue(self.mdp, GAMMA, SCHED)
        here, there = solver.solve(beta), solver.solve(SCHED.forward(beta))
        rhs = SoftminOperator(self.mdp, GAMMA, SCHED).apply_v(
            there.value, beta, ActionSet.every(self.mdp)
        )
        assert np.max(np.abs(here.value - rhs)) <= here.width + there.width + 1e-9


class TestIteration:
    def test_theorem_5a_rate_against_exact(self) -> None:
        mdp = CarWallExample(n_distance=21, n_speed=21).build().mdp
        solver = ExactSoftminValue(mdp, GAMMA, SCHED)
        result = SoftminIteration(
            SoftminOperator(mdp, GAMMA, SCHED), BetaLadder(SCHED, 1.0, 30.0)
        ).run_v()
        start = np.max(np.abs(mdp.margin - solver.solve(1.0).value))
        exact = solver.solve(result.final_beta)
        assert (
            np.max(np.abs(result.value - exact.value))
            <= start / result.final_beta + exact.width + 1e-9
        )

    def test_one_block_async_equals_synchronous(self) -> None:
        mdp = SlipperyGridworld().build().mdp
        operator = SoftminOperator(mdp, GAMMA, SCHED)
        ladder = BetaLadder(SCHED, 1.0, 20.0)
        sync = SoftminIteration(operator, ladder).run_v().value
        np.testing.assert_allclose(
            AsyncSoftminIteration(operator, ladder, SynchronousScheme()).run().value,
            sync,
        )
        gauss = (
            AsyncSoftminIteration(operator, ladder, GaussSeidelScheme(4)).run().value
        )
        np.testing.assert_array_equal(gauss >= 0.0, sync >= 0.0)
