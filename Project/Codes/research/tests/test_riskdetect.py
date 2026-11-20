"""Tests for the risk-detection study code."""

# pyright: standard

from __future__ import annotations

import itertools

import numpy as np
import pytest

from research.riskdetect.approximation import (
    AggregatedLadder,
    AggregatedRiskNeutral,
    BoundedNoise,
    ExactValues,
    NoiseMode,
    StateAggregation,
    ThresholdSweep,
)
from research.riskdetect.detectors import (
    CertifiedEntropicDetector,
    DetectorPanel,
    RiskNeutralSignDetector,
    SupportDetector,
)
from research.riskdetect.environments import (
    DelayedRiskChain,
    EnvironmentSuite,
    SlipperyCliffWalk,
)
from research.riskdetect.estimation import TransitionSampler, UnionBound
from viability.core.types import FloatArray
from viability.crosscheck import RiverCrossing
from viability.part1 import (
    DiscountedReturnModel,
    EntropicReturnSolver,
    RiskNeutralQSolver,
)

GAMMA: float = 0.95


class TestEnvironments:
    @pytest.mark.parametrize(("depth", "p"), [(1, 0.5), (10, 0.01), (4, 0.2)])
    def test_chain_closed_forms(self, depth: int, p: float) -> None:
        chain = DelayedRiskChain(depth, p)
        model = DiscountedReturnModel.indicator(chain.build().mdp, GAMMA)
        q_p = RiskNeutralQSolver(model).solve()
        assert q_p[1, 0] == pytest.approx(chain.risk_neutral(GAMMA), rel=1e-9)
        assert q_p[0, 0] == 0.0
        w = EntropicReturnSolver(model, 1e-10).solve(1e4, q_p).q[1, 0]
        assert w == pytest.approx(chain.robust(GAMMA), abs=1e-3)

    def test_chain_non_viable_pairs(self) -> None:
        chain = DelayedRiskChain(3, 0.1)
        flags = SupportDetector().flag(chain.build().mdp)
        assert flags[1, 0] and not flags[0, 0]
        assert flags[:, 1:4].all() and not flags[:, chain.safe_sink].any()

    def test_cliff_margin_and_gust(self) -> None:
        cliff = SlipperyCliffWalk(slip=0.1)
        mdp = cliff.build().mdp
        bad = cliff.unsafe()
        assert int(bad.sum()) == cliff.cols - 2
        assert np.all((mdp.margin < 0.0) == bad)
        flags = SupportDetector().flag(mdp)
        above_cliff = cliff.index(np.array([5]), np.array([cliff.rows - 2]))[0]
        north, east = 0, 1
        assert not flags[north, above_cliff] and flags[east, above_cliff]
        assert not flags[:, ~bad].all(axis=0).any()  # no safe state is doomed

    def test_suite_has_six_named_environments(self) -> None:
        names = [i.name for i in EnvironmentSuite.instances()]
        assert len(names) == 6 and len(set(names)) == 6


class TestDetectors:
    def test_panel_agrees_on_the_river(self) -> None:
        flags = DetectorPanel.standard(GAMMA).run(RiverCrossing(slip=0.2).build().mdp)
        assert DetectorPanel.agree(flags)

    def test_sign_tolerance_misses_rare_failures(self) -> None:
        mdp = DelayedRiskChain(10, 1e-9).build().mdp
        assert not RiskNeutralSignDetector(GAMMA, 1e-6).flag(mdp)[1, 0]
        assert CertifiedEntropicDetector(GAMMA).flag(mdp)[1, 0]


class TestEstimation:
    @pytest.mark.parametrize(
        "mdp_name", ["river", "chain"]
    )  # the chain has padding entries
    def test_empirical_support_is_a_subset(self, mdp_name: str) -> None:
        mdp = (
            (
                RiverCrossing(slip=0.2)
                if mdp_name == "river"
                else DelayedRiskChain(3, 0.2)
            )
            .build()
            .mdp
        )
        emp = TransitionSampler(3, seed=4).empirical(mdp)
        assert np.all((emp.probs > 0.0) <= (mdp.probs > 0.0))

    def test_empirical_converges(self) -> None:
        mdp = SlipperyCliffWalk(slip=0.3).build().mdp
        emp = TransitionSampler(200_000, seed=1).empirical(mdp)
        assert np.max(np.abs(emp.probs - mdp.probs)) < 0.01

    def test_union_bound(self) -> None:
        mdp = SlipperyCliffWalk(slip=0.1).build().mdp
        bound = UnionBound.of(mdp)
        n = bound.samples_for(0.05)
        assert bound.coarse(n) >= 0.95 > bound.coarse(n - 1)
        assert bound.fine(n) >= bound.coarse(n)


class TestApproximation:
    def test_identity_aggregation_is_exact(self) -> None:
        mdp = SlipperyCliffWalk(slip=0.1).build().mdp
        model = DiscountedReturnModel.indicator(mdp, GAMMA)
        values = ExactValues.of(mdp, GAMMA, 5.0)
        agg = StateAggregation.identity(mdp.n_states)
        q_s = AggregatedRiskNeutral(model, agg).solve()
        np.testing.assert_allclose(q_s, values.risk_neutral, atol=1e-9)
        q_e = AggregatedLadder(model, agg, 0).solve(q_s)
        np.testing.assert_array_equal(q_e, q_s)

    def test_projection_with_unequal_blocks(self) -> None:
        agg = StateAggregation.consecutive(5, 2)
        q: FloatArray = np.array([[0.0, 2.0, 4.0, 8.0, 5.0]])
        np.testing.assert_allclose(agg.project(q), [[1.0, 1.0, 6.0, 6.0, 5.0]])

    def test_one_sample_gives_one_successor(self) -> None:
        mdp = SlipperyCliffWalk(slip=0.3).build().mdp
        emp = TransitionSampler(1, seed=0).empirical(mdp)
        assert np.all((emp.probs > 0.0).sum(axis=-1) == 1)

    def test_projection_averages_blocks(self) -> None:
        agg = StateAggregation.consecutive(4, 2)
        q: FloatArray = np.array([[0.0, 2.0, 4.0, 8.0]])
        np.testing.assert_allclose(agg.project(q), [[1.0, 1.0, 6.0, 6.0]])

    def test_tiles_cover_grid_and_sink(self) -> None:
        inst = SlipperyCliffWalk().build()
        assert inst.layout is not None
        agg = StateAggregation.tiles(inst.layout, inst.mdp.n_states + 1, 2)
        assert agg.block.size == inst.mdp.n_states + 1
        assert agg.n_blocks == 6 * 2 + 1

    def test_worst_noise_matches_prediction(self) -> None:
        values: FloatArray = np.array([[0.0, -1.0, -0.3, -3e-13]])
        nonviable = values < 0.0
        noise = BoundedNoise(0.2, NoiseMode.WORST)
        np.testing.assert_array_equal(
            noise.flag(values, nonviable), [[False, True, False, False]]
        )
        np.testing.assert_array_equal(
            noise.flag(values, nonviable), noise.predicted(values, nonviable)
        )

    def test_random_noise_is_bounded(self) -> None:
        values: FloatArray = np.zeros((3, 50))
        out = BoundedNoise(0.1, NoiseMode.RANDOM, seed=2).perturb(values, values < 0)
        assert np.max(np.abs(out)) <= 0.1

    def test_area_matches_brute_force(self) -> None:
        rng = np.random.default_rng(0)
        score: FloatArray = rng.integers(0, 4, size=40).astype(np.float64)
        labels = rng.random(40) < 0.4
        bad, good = score[labels], score[~labels]
        pairs = list(itertools.product(bad, good))
        brute = sum(1.0 if b < g else 0.5 if b == g else 0.0 for b, g in pairs) / len(
            pairs
        )
        assert ThresholdSweep(score, labels).area() == pytest.approx(brute)

    def test_curve_ends_at_one(self) -> None:
        sweep = ThresholdSweep(
            np.array([-3.0, -1.0, 0.0, 0.0]), np.array([True, True, False, False])
        )
        fa, det = sweep.curve()
        assert (fa[0], det[0]) == (0.0, 0.0) and (fa[-1], det[-1]) == (1.0, 1.0)
        assert sweep.area() == 1.0
