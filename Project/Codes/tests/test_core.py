"""Core: finite MDPs, action sets, the fixed-point loop, risk measures, schedules."""

# pyright: standard

from __future__ import annotations

import numpy as np
import pytest

from viability.core import (
    ActionSet,
    BetaLadder,
    DiscreteDistribution,
    EntropicRisk,
    ExpectedValue,
    FiniteMDP,
    MonotoneInverse,
    PowerRationalSchedule,
    SoftminSchedule,
)
from viability.core.types import FloatArray
from viability.examples import RiskyShortcutToy


class TestFiniteMDP:
    def test_rejects_rows_that_do_not_sum_to_one(self) -> None:
        with pytest.raises(ValueError):
            FiniteMDP(
                np.zeros(1), np.zeros((1, 1, 1), dtype=np.intp), np.full((1, 1, 1), 0.5)
            )

    def test_dense_round_trip(self) -> None:
        mdp: FiniteMDP = RiskyShortcutToy(0.25).build().mdp
        np.testing.assert_allclose(
            FiniteMDP.from_dense(mdp.margin, mdp.dense()).dense(), mdp.dense()
        )

    def test_support_min_ignores_padding(self) -> None:
        mdp: FiniteMDP = (
            RiskyShortcutToy(0.1).build().mdp
        )  # action 0 at state 0: stay (padded)
        table: FloatArray = np.array([3.0, -7.0])
        assert mdp.support_min(table)[0, 0] == 3.0
        assert mdp.support_min(table)[1, 0] == -7.0

    def test_log_expectation_exp(self) -> None:
        mdp: FiniteMDP = RiskyShortcutToy(0.1).build().mdp
        exponent: FloatArray = np.array([0.3, -1.2])
        expected: float = float(np.log(0.9 * np.exp(0.3) + 0.1 * np.exp(-1.2)))
        assert mdp.log_expectation_exp(exponent)[1, 0] == pytest.approx(expected)
        assert mdp.log_expectation_exp(exponent, np.array([0]))[1, 0] == pytest.approx(
            expected
        )

    def test_under_policy_is_a_one_action_chain(self) -> None:
        mdp: FiniteMDP = RiskyShortcutToy(0.1).build().mdp
        chain: FiniteMDP = mdp.under_policy(np.array([1, 0]))
        assert chain.n_actions == 1
        np.testing.assert_allclose(chain.dense()[0], mdp.dense()[[1, 0], [0, 1]])


class TestActionSet:
    def test_state_without_allowed_action_falls_back_to_all(self) -> None:
        q: FloatArray = np.array([[1.0, 5.0], [2.0, 4.0]])
        actions = ActionSet(np.array([[True, False], [False, False]]))
        np.testing.assert_array_equal(actions.best(q), [1.0, 5.0])
        np.testing.assert_array_equal(actions.argbest(q), [0, 0])


class TestRiskMeasures:
    dist = DiscreteDistribution(np.array([-1.0, 2.0]), np.array([0.05, 0.95]))

    def test_proposition_1(self) -> None:
        betas: FloatArray = np.logspace(-2, 3, 40)
        values: FloatArray = np.array([EntropicRisk(b).of(self.dist) for b in betas])
        assert np.all(np.diff(values) <= 1e-12)  # nonincreasing
        assert np.all(values >= self.dist.ess_inf - 1e-12)  # above ess inf
        assert np.all(
            values
            <= self.dist.ess_inf - np.log(self.dist.mass_at_ess_inf) / betas + 1e-12
        )
        assert EntropicRisk(1e-6).of(self.dist) == pytest.approx(
            ExpectedValue().of(self.dist), abs=1e-5
        )


class TestSchedules:
    @pytest.mark.parametrize(
        ("scale", "power"), [(1.0, 2.0), (5.0, 2.0), (5.0, 1.5), (20.0, 3.0)]
    )
    def test_conditions_and_inverse(self, scale: float, power: float) -> None:
        f = PowerRationalSchedule(scale, power)
        assert f.forward(0.0) == 0.0
        for beta in (1e-3, 0.7, 5.0, 60.0, 3e3, -2.0):
            assert 0.0 < f.forward(beta) / beta < 1.0
            assert f.forward(f.inverse(beta)) == pytest.approx(beta, rel=1e-12)
        assert abs(f.forward(1e7) - 1e7) < 1e-2

    def test_schedule_must_define_a_direction(self) -> None:
        with pytest.raises(TypeError):

            class Neither(SoftminSchedule):
                def label(self) -> str:
                    return "neither"

    def test_monotone_inverse(self) -> None:
        assert MonotoneInverse.solve(lambda x: x**3 + x, 10.0) == pytest.approx(2.0)

    def test_rejects_power_at_most_one(self) -> None:
        with pytest.raises(ValueError):
            PowerRationalSchedule(5.0, 1.0)

    def test_ladder_increases_to_target(self) -> None:
        levels: FloatArray = BetaLadder(
            PowerRationalSchedule(5.0, 2.0), 1.0, 100.0
        ).levels()
        assert np.all(np.diff(levels) > 0.0) and levels[-1] >= 100.0
