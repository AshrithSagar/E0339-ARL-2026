"""Examples: grid builders, lookups, rollouts, and the experiments' plumbing."""

# pyright: standard

from __future__ import annotations

from pathlib import Path

import numpy as np

from viability.core.types import FloatArray
from viability.examples import (
    CarWallSystem,
    GreedyAdversary,
    LinearLookup,
    PendulumExample,
    RandomMDP,
    StateGrid,
)
from viability.experiments import ExperimentRegistry, ExperimentRunner


class TestGridBuilders:
    def test_linear_stencil_weights_and_affine_exactness(self) -> None:
        grid = StateGrid.uniform((0.0, 10.0), 11, (0.0, 5.0), 6)
        rng = np.random.default_rng(0)
        states: FloatArray = np.stack(
            [rng.uniform(0, 10, 200), rng.uniform(0, 5, 200)], -1
        )
        stencil = LinearLookup().stencil(grid, states)
        np.testing.assert_allclose(stencil.weights.sum(axis=0), 1.0)
        affine: FloatArray = 2.0 * grid.points()[:, 0] - grid.points()[:, 1]
        np.testing.assert_allclose(
            np.sum(stencil.weights * affine[stencil.nodes], axis=0),
            2.0 * states[:, 0] - states[:, 1],
        )

    def test_pendulum_sink_is_absorbing_and_unsafe(self) -> None:
        mdp = PendulumExample(n_theta=11, n_omega=11).build().mdp
        sink: int = mdp.n_states - 1
        assert mdp.margin[sink] < 0.0
        assert np.all(
            mdp.expectation((np.arange(mdp.n_states) == sink).astype(float))[:, sink]
            == 1.0
        )

    def test_random_mdp_has_structure(self) -> None:
        mdp = RandomMDP(seed=0).build().mdp
        assert 0 < int((mdp.margin < 0).sum()) < mdp.n_states


class TestRollouts:
    def test_greedy_adversary_picks_the_worst_next_margin(self) -> None:
        system = CarWallSystem()
        state: FloatArray = np.array([10.0, 5.0])
        w: float = GreedyAdversary(np.array([-1.0, 0.0, 1.5])).draw(
            np.random.default_rng(0), system, state, -4.0
        )
        assert w == 1.5


class TestExperiments:
    def test_keys_are_unique_and_ordered(self) -> None:
        keys = [e.key for e in ExperimentRegistry.ALL]
        assert keys == sorted(keys) and len(set(keys)) == len(keys)

    def test_quick_run_writes_report_and_figures(self, tmp_path: Path) -> None:
        results = ExperimentRunner(
            tmp_path, quick=True, only=("E01", "E03", "E09")
        ).run()
        assert all(r.passed == len(r.checks) for r in results)
        assert (tmp_path / "report.md").exists()
        assert any((tmp_path / "figures").glob("*.png"))
