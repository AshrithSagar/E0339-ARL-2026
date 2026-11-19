"""Section 1: checks against closed forms and against the exact viability reference."""

# pyright: standard

from __future__ import annotations

import numpy as np
import pytest

from viability.crosscheck import RiverCrossing
from viability.examples import (
    RandomMDP,
    RiskyShortcutToy,
    SlipperyGridworld,
)
from viability.part1 import (
    DiscountedReturnModel,
    EntropicReturnSolver,
    NonViabilityDetector,
    RiskNeutralQSolver,
    RobustReturnSolver,
    SignFlagRule,
)
from viability.part2 import MinMarginValue

GAMMA: float = 0.95


class TestRiskyShortcut:
    toy = RiskyShortcutToy(0.1)

    def model(self) -> DiscountedReturnModel:
        return DiscountedReturnModel.from_safety_margin(self.toy.build().mdp, GAMMA)

    def test_risk_neutral_and_robust(self) -> None:
        assert RiskNeutralQSolver(self.model()).solve()[1, 0] == pytest.approx(
            self.toy.risk_neutral(GAMMA)
        )
        assert RobustReturnSolver(self.model()).solve()[1, 0] == pytest.approx(
            self.toy.ess_inf(GAMMA)
        )

    @pytest.mark.parametrize("lam", [0.05, 1.0, 30.0, 300.0])
    def test_entropic_value_within_certified_error(self, lam: float) -> None:
        value = EntropicReturnSolver(self.model(), tol=1e-9).solve(lam)
        assert (
            abs(value.q[1, 0] - self.toy.entropic(lam, GAMMA))
            <= value.error_bound + 1e-12
        )

    def test_c_gamma(self) -> None:
        assert self.model().c_gamma == pytest.approx(GAMMA**2 / (8 * (1 - GAMMA) ** 2))


class TestPropositions:
    def test_rejects_positive_margin(self) -> None:
        with pytest.raises(ValueError):
            DiscountedReturnModel(SlipperyGridworld().build().mdp, GAMMA)

    @pytest.mark.parametrize("seed", range(6))
    def test_proposition_4_sign_of_w(self, seed: int) -> None:
        mdp = RandomMDP(seed=seed).build().mdp
        w = RobustReturnSolver(
            DiscountedReturnModel.from_safety_margin(mdp, GAMMA)
        ).solve()
        np.testing.assert_array_equal(
            w < 0.0, ~MinMarginValue(mdp).solve().viable_pairs()
        )

    @pytest.mark.parametrize("mask", [False, True])
    def test_proposition_7_flags_exactly_the_non_viable_pairs(self, mask: bool) -> None:
        mdp = SlipperyGridworld().build().mdp
        found = NonViabilityDetector(
            DiscountedReturnModel.from_safety_margin(mdp, GAMMA), 200, mask_flagged=mask
        ).run()
        np.testing.assert_array_equal(
            found.flagged(), ~MinMarginValue(mdp).solve().viable_pairs()
        )

    def test_risk_neutral_zero_set_is_the_viable_pairs(self) -> None:
        for example in (
            SlipperyGridworld(),
            RiverCrossing(slip=0.2),
            RandomMDP(seed=1),
        ):
            mdp = example.build().mdp
            q_p = RiskNeutralQSolver(
                DiscountedReturnModel.from_safety_margin(mdp, GAMMA)
            ).solve()
            viable = MinMarginValue(mdp).solve().viable_pairs()
            np.testing.assert_array_equal(q_p < 0.0, ~viable)
            assert np.all(q_p[viable] == 0.0)

    def test_sign_rule_false_flags_are_rounding(self) -> None:
        mdp = SlipperyGridworld().build().mdp
        model = DiscountedReturnModel.from_safety_margin(mdp, GAMMA)
        viable = MinMarginValue(mdp).solve().viable_pairs()
        exact_zero = NonViabilityDetector(model, 50, SignFlagRule()).run()
        assert np.any(exact_zero.flagged() & viable)
        assert np.max(np.abs(exact_zero.q[viable])) < 1e-14
        tolerant = NonViabilityDetector(model, 0, SignFlagRule(1e-12)).run()
        np.testing.assert_array_equal(tolerant.flagged(), ~viable)

    def test_tolerance_misses_rare_failures_but_prop_7_does_not(self) -> None:
        toy = RiskyShortcutToy(1e-14)  # |Q*_P| = 19 q < 1e-12
        model = DiscountedReturnModel.from_safety_margin(toy.build().mdp, GAMMA)
        assert (
            not NonViabilityDetector(model, 0, SignFlagRule(1e-12))
            .run()
            .flagged()[1, 0]
        )
        found = NonViabilityDetector(model, 200).run()
        assert found.flagged()[1, 0] and not found.flagged()[0, 0]

    def test_margin_scale_is_the_starting_level(self) -> None:
        mdp = RandomMDP(seed=2).build().mdp
        base = DiscountedReturnModel.indicator(mdp, GAMMA)
        scaled = DiscountedReturnModel.indicator(mdp, GAMMA, 7.0)
        lam = 0.3
        lhs = EntropicReturnSolver(scaled, 1e-10).solve(lam).q
        rhs = 7.0 * EntropicReturnSolver(base, 1e-10).solve(7.0 * lam).q
        np.testing.assert_allclose(lhs, rhs, atol=1e-8)
