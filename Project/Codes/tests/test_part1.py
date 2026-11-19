"""Section 1: checks against closed forms and against the exact viability reference."""

# pyright: standard

from __future__ import annotations

import numpy as np
import pytest

from viability.examples import RandomMDP, RiskyShortcutToy, SlipperyGridworld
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

    def test_naive_sign_rule_is_unsound_on_the_gridworld(self) -> None:
        mdp = SlipperyGridworld().build().mdp
        found = NonViabilityDetector(
            DiscountedReturnModel.from_safety_margin(mdp, GAMMA), 50, SignFlagRule()
        ).run()
        assert np.any(found.flagged() & MinMarginValue(mdp).solve().viable_pairs())
