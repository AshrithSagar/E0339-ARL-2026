"""The crosscheck module: the reference scripts' model, schedule and classifier."""

# pyright: standard

from __future__ import annotations

import numpy as np
import pytest

from viability.core import BetaLadder
from viability.core.types import FloatArray
from viability.crosscheck import (
    DoubleIntegratorSystem,
    IntegerIntegratorExample,
    InverseRationalSchedule,
    RiverCrossing,
    ThreeWayClassifier,
    Verdict,
)
from viability.part1 import DiscountedReturnModel, NonViabilityDetector
from viability.part2 import MinMarginValue


class TestSchedule:
    @pytest.mark.parametrize("scale", [0.5, 4.0, 7.9])
    def test_inverse_rational_schedule(self, scale: float) -> None:
        f = InverseRationalSchedule(scale)
        for beta in (1e-3, 0.7, 5.0, 60.0, 3e3, -2.0):
            assert 0.0 < f.forward(beta) / beta < 1.0
            assert f.forward(f.inverse(beta)) == pytest.approx(beta, rel=1e-12)
        assert f.inverse(1e7) - 1e7 < 1e-5

    def test_ladder_length_matches_softmin_py(self) -> None:
        levels: FloatArray = BetaLadder(
            InverseRationalSchedule(4.0), 1.0, 200.0
        ).levels()
        assert levels.size == 4999

    def test_inverse_rational_rejects_scale_outside_0_8(self) -> None:
        with pytest.raises(ValueError):
            InverseRationalSchedule(8.0)


class TestExamples:
    def test_integrator_viable_counts_match_the_reference_scripts(self) -> None:
        for dt, viable in ((0.5, 505), (1.0, 536)):
            mdp = IntegerIntegratorExample(DoubleIntegratorSystem(dt=dt)).build().mdp
            assert mdp.n_states == 651
            assert int(MinMarginValue(mdp).solve().viable_states().sum()) == viable

    def test_integrator_dt_one_is_deterministic(self) -> None:
        mdp = IntegerIntegratorExample(DoubleIntegratorSystem(dt=1.0)).build().mdp
        assert np.all(np.isclose(mdp.probs, 0.0) | np.isclose(mdp.probs, 1.0))

    def test_river_viability_depends_only_on_support(self) -> None:
        kernels = [
            MinMarginValue(RiverCrossing(slip=q).build().mdp).solve().viable_states()
            for q in (0.0, 0.01, 0.5)
        ]
        assert int(kernels[0].sum()) == 932
        np.testing.assert_array_equal(kernels[1], kernels[2])
        assert int(kernels[1].sum()) < int(kernels[0].sum())

    def test_river_unsafe_cells_are_absorbing_with_negative_margin(self) -> None:
        river = RiverCrossing()
        mdp = river.build().mdp
        bad = np.flatnonzero(river.unsafe())
        assert np.all(mdp.margin[bad] < 0.0) and np.all(
            mdp.margin[~river.unsafe()] >= 0.0
        )
        assert np.all(mdp.successors[:, bad, 0] == bad[np.newaxis])


class TestClassifier:
    def test_labels_and_score(self) -> None:
        value: FloatArray = np.array([1.0, 0.1, -0.1, -1.0, 0.5])
        viable = np.array([True, True, False, False, False])
        clf = ThreeWayClassifier(0.25, 0.25)
        np.testing.assert_array_equal(
            clf.labels(value),
            [Verdict.SAFE, Verdict.GRAY, Verdict.GRAY, Verdict.UNSAFE, Verdict.SAFE],
        )
        score = clf.score(value, viable)
        assert (score.safe, score.gray, score.unsafe) == (2, 2, 1)
        assert score.safe_but_not_viable == 1 and score.unsafe_but_viable == 0
        assert score.gray_viable == 1 and score.gray_not_viable == 1

    def test_part_one_numbers_of_the_reference_script(self) -> None:
        inst = IntegerIntegratorExample().build()
        nonviable = ~MinMarginValue(inst.mdp).solve().viable_pairs()
        found = NonViabilityDetector(
            DiscountedReturnModel.indicator(inst.mdp, 0.9), 150
        ).run()
        assert int(nonviable.sum()) == 1248
        np.testing.assert_array_equal(found.flagged(), nonviable)
        assert int(found.first_flag[nonviable].max()) == 31
