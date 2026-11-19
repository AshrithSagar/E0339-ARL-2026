"""
Tests for viability_softmin.py.

Run:  uv run --group test pytest test_viability_softmin.py
"""

# pyright: standard

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from car_wall import (
    BrakingMargin,
    CarWallConfig,
    FloatArray,
    NearestLookup,
    PointCarDynamics,
    SafetyOperator,
    StateGrid,
    ViabilityIteration,
    WorstCase,
)
from viability_softmin import (
    ActionSet,
    BetaLadder,
    CarWallMDPBuilder,
    DiscountedReturnModel,
    FiniteMDP,
    GridMDP,
    MinMarginValue,
    NonViabilityDetector,
    RationalSchedule,
    SoftminIteration,
    SoftminOperator,
    SoftminViabilityStudy,
)

GAMMA: float = 0.95


class TwoStateMDP:
    """s0 safe (l = 1), s1 unsafe and absorbing (l = -1).

    At s0, action 0 stays (with a zero-probability padding entry pointing at s1);
    action 1 moves to s1 with probability 1/2.
    """

    @staticmethod
    def build() -> FiniteMDP:
        return FiniteMDP(
            margin=np.array([1.0, -1.0]),
            successors=np.array([[[0, 1], [1, 1]], [[0, 1], [1, 1]]]),
            probs=np.array([[[1.0, 0.0], [1.0, 0.0]], [[0.5, 0.5], [1.0, 0.0]]]),
        )


class AbsorbingMDP:
    """One absorbing state with margin L: V*(beta) has a closed form."""

    @staticmethod
    def build(margin: float) -> FiniteMDP:
        return FiniteMDP(
            margin=np.array([margin]),
            successors=np.zeros((1, 1, 1), dtype=np.intp),
            probs=np.ones((1, 1, 1)),
        )

    @staticmethod
    def exact_value(
        margin: float, beta: float, schedule: RationalSchedule, terms: int = 200_000
    ) -> float:
        """V*(beta) = -(1/beta) ln sum_k gamma^k exp(-f^k(beta) L)."""
        exponents: list[float] = []
        level: float = beta
        for k in range(terms):
            exponents.append(k * np.log(GAMMA) - level * margin)
            level = schedule.forward(level)
        return float(-logsumexp(exponents) / beta)


class SmallCarWall:
    """A coarse car-wall grid MDP that runs in well under a second."""

    @staticmethod
    def build() -> tuple[GridMDP, SafetyOperator]:
        cfg = CarWallConfig()
        design, _ = SoftminViabilityStudy.disturbances()
        grid = StateGrid.uniform((-2.0, 80.0), 31, (0.0, cfg.v_max), 31)
        actions: FloatArray = np.linspace(-4.0, cfg.a_max, 9)
        dynamics = PointCarDynamics(cfg.dt, cfg.v_max)
        margin = BrakingMargin(cfg.a_brake)
        grid_mdp = CarWallMDPBuilder(
            grid, dynamics, margin, design, actions, NearestLookup()
        ).build()
        operator = SafetyOperator(
            grid, dynamics, margin, design, WorstCase(), actions, GAMMA
        )
        return grid_mdp, operator


class TestRationalSchedule:
    schedule = RationalSchedule(5.0)

    def test_conditions_on_f(self) -> None:
        assert self.schedule.forward(0.0) == 0.0
        for beta in (1e-3, 0.5, 5.0, 50.0, 5e3):
            assert 0.0 < self.schedule.forward(beta) / beta < 1.0
            assert self.schedule.forward(-beta) == -self.schedule.forward(beta)
        assert abs(self.schedule.forward(1e6) - 1e6) < 1e-4

    @pytest.mark.parametrize("beta", [1e-3, 0.5, 5.0, 50.0, 5e3])
    def test_inverse_round_trip(self, beta: float) -> None:
        assert self.schedule.forward(self.schedule.inverse(beta)) == pytest.approx(
            beta, rel=1e-12
        )

    def test_ladder_increases_without_bound(self) -> None:
        levels: FloatArray = BetaLadder(self.schedule, 1.0, 100.0).levels()
        assert np.all(np.diff(levels) > 0.0)
        assert levels[-1] >= 100.0


class TestFiniteMDP:
    def test_rejects_bad_rows(self) -> None:
        with pytest.raises(ValueError):
            FiniteMDP(
                np.zeros(1), np.zeros((1, 1, 1), dtype=np.intp), np.full((1, 1, 1), 0.5)
            )

    def test_support_min_ignores_zero_probability(self) -> None:
        mdp: FiniteMDP = TwoStateMDP.build()
        table: FloatArray = np.array([3.0, -7.0])
        assert mdp.support_min(table)[0, 0] == 3.0  # padding to s1 is ignored
        assert mdp.support_min(table)[1, 0] == -7.0

    def test_log_expectation_exp(self) -> None:
        mdp: FiniteMDP = TwoStateMDP.build()
        exponent: FloatArray = np.array([0.3, -1.2])
        direct: float = float(np.log(0.5 * np.exp(0.3) + 0.5 * np.exp(-1.2)))
        assert mdp.log_expectation_exp(exponent)[1, 0] == pytest.approx(direct)


class TestMinMarginValue:
    def test_two_state_example(self) -> None:
        result = MinMarginValue(TwoStateMDP.build()).solve()
        np.testing.assert_array_equal(result.value, [1.0, -1.0])
        assert result.q[0, 0] == 1.0  # stay: always safe
        assert result.q[1, 0] == -1.0  # risky move reaches the unsafe state

    def test_matches_robust_kernel_with_snapping(self) -> None:
        grid_mdp, operator = SmallCarWall.build()
        reference = MinMarginValue(grid_mdp.mdp).solve()
        kernel = ViabilityIteration(operator, WorstCase(), 1.0).run()
        np.testing.assert_array_equal(
            grid_mdp.to_grid(reference.viable_states()), kernel.mask
        )


class TestSoftmin:
    schedule = RationalSchedule(5.0)

    def test_lemma5_contraction(self) -> None:
        grid_mdp, _ = SmallCarWall.build()
        operator = SoftminOperator(grid_mdp.mdp, GAMMA, self.schedule)
        every = ActionSet.every(grid_mdp.mdp)
        rng = np.random.default_rng(0)
        n_states: int = grid_mdp.mdp.n_states
        for beta in (0.5, 5.0, 50.0):
            v1: FloatArray = grid_mdp.mdp.margin + rng.normal(0.0, 5.0, n_states)
            v2: FloatArray = v1 + rng.normal(0.0, 3.0, n_states)
            gap: float = float(
                np.max(
                    np.abs(
                        operator.apply_v(v1, beta, every)
                        - operator.apply_v(v2, beta, every)
                    )
                )
            )
            bound: float = self.schedule.modulus(beta) * float(np.max(np.abs(v1 - v2)))
            assert gap <= bound * (1.0 + 1e-12)

    @pytest.mark.parametrize("margin", [-3.0, 2.0, 40.0])
    def test_theorem_5a_against_closed_form(self, margin: float) -> None:
        mdp: FiniteMDP = AbsorbingMDP.build(margin)
        ladder = BetaLadder(self.schedule, 1.0, 30.0)
        value, betas = SoftminIteration(
            SoftminOperator(mdp, GAMMA, self.schedule), ladder
        ).run_v()
        start_gap: float = abs(
            margin - AbsorbingMDP.exact_value(margin, 1.0, self.schedule)
        )
        final_gap: float = abs(
            float(value[0])
            - AbsorbingMDP.exact_value(margin, float(betas[-1]), self.schedule)
        )
        assert final_gap <= (1.0 / betas[-1]) * start_gap + 1e-9

    def test_signs_match_reference(self) -> None:
        grid_mdp, _ = SmallCarWall.build()
        reference = MinMarginValue(grid_mdp.mdp).solve()
        result = SoftminIteration(
            SoftminOperator(grid_mdp.mdp, GAMMA, self.schedule),
            BetaLadder(self.schedule, 1.0, 200.0),
        ).run_q()
        np.testing.assert_array_equal(result.value >= 0.0, reference.viable_states())


class TestNonViabilityDetector:
    @pytest.mark.parametrize("mask_flagged", [False, True])
    def test_flags_exactly_the_non_viable_pairs(self, mask_flagged: bool) -> None:
        grid_mdp, _ = SmallCarWall.build()
        reference = MinMarginValue(grid_mdp.mdp).solve()
        model = DiscountedReturnModel.from_safety_margin(grid_mdp.mdp, GAMMA)
        found = NonViabilityDetector(model, 600, mask_flagged).run()
        np.testing.assert_array_equal(found.flagged(), ~reference.viable_pairs())

    def test_rejects_positive_margin(self) -> None:
        with pytest.raises(ValueError):
            DiscountedReturnModel(TwoStateMDP.build(), GAMMA)
