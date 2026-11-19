# viability

Code for `viability_softmin.pdf`: Part I (entropic risk of the discounted return,
non-viability detection) and Part II (the softmin relaxation), with seven
examples, one experiment per claim, and a cross-check against an independent
implementation (`crosscheck/`, E14-E16).

## Run

From the `Codes` folder:

```bash
uv run python -m viability.experiments            # full run, writes results/report.md (~10 min)
uv run python -m viability.experiments --quick    # small sizes (~1 min)
uv run python -m viability.experiments --only E05 E08
uv run --group test pytest                        # 67 tests, ~5 s
```

## Layout

| Module              | What it holds                                                                                                                                                                                                                                                                                                                                         |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core/mdp.py`       | `FiniteMDP` (sparse transitions, margin l), `ActionSet`                                                                                                                                                                                                                                                                                               |
| `core/iteration.py` | `SweepRule` + `FixedPointIteration`: the one fixed-point loop every solver uses                                                                                                                                                                                                                                                                       |
| `core/risk.py`      | `EntropicRisk`, `ExpectedValue`, `EssentialInfimum` of a discrete random variable                                                                                                                                                                                                                                                                     |
| `core/schedules.py` | the map f (`PowerRationalSchedule`: f(b) = b\|b\|^p/(\|b\|^p + c^p)), `BetaLadder`, and `MonotoneInverse` (a schedule may define f or g = f^-1; the other is found by bisection)                                                                                                                                                                      |
| `part1/`            | `DiscountedReturnModel` (Assumption 1), `RiskNeutralQSolver` (Q*\_P), `RobustReturnSolver` (W = sup ess inf G), `EntropicReturnSolver` (Q*\_D(lambda) with a certified error), `NonViabilityDetector` (Prop 7, Approach A via `mask_flagged`; `CertifiedFlagRule` or `SignFlagRule(tolerance)`); `DiscountedReturnModel.indicator` is the 0/-1 margin |
| `part2/`            | `SoftminOperator` (T^beta, T^beta_Q), `SoftminIteration` (Thm 5A/5B), `AsyncSoftminIteration` (open question 2), `ExactSoftminValue` (V*(beta) with certified bounds), `MinMarginValue` (exact V*\_inf)                                                                                                                                               |
| `examples/`         | `CarWallExample`, `PendulumExample` (continuous systems on a grid), `SlipperyGridworld`, `RandomMDP`, `AbsorbingToy` and `RiskyShortcutToy` (closed forms); `CarWallEnv` (gymnasium)                                                                                                                                                                  |
| `experiments/`      | E01-E13, the figure style, the report writer, the CLI                                                                                                                                                                                                                                                                                                 |
| `crosscheck/`       | an independent implementation and everything built from it: `reference/` (the two original scripts, unchanged), `IntegerIntegratorExample`, `RiverCrossing`, `InverseRationalSchedule` (g(s) = s + cs/(1+s^2)), `ThreeWayClassifier` (safe / gray / unsafe), and E14-E16                                                                              |

## Where each claim is tested

| PDF                                                                           | Experiment | Test                               |
| ----------------------------------------------------------------------------- | ---------- | ---------------------------------- |
| Prop 1 (entropic risk -> ess inf)                                             | E01        | `test_core.py::TestRiskMeasures`   |
| Props 3, 4 (limit, sign of W)                                                 | E02        | `test_part1.py::TestPropositions`  |
| Prop 5 (Bellman, contraction)                                                 | E03        |                                    |
| Prop 6 (risk-neutral bound)                                                   | E04        | `test_part1.py::TestRiskyShortcut` |
| Prop 7, Approach A (detection)                                                | E05        | `test_part1.py::TestPropositions`  |
| Lemma 1, Thm 1 (fixed-policy limit)                                           | E06        | `test_part2.py::TestExactValues`   |
| Thms 2A/2B, Cor 1 (Bellman, Markov policies)                                  | E07        | `test_part2.py::TestOperators`     |
| Thm 3A, Cor 2, open question 4 (limit, squash)                                | E08        |                                    |
| Lemma 5 (contraction modulus)                                                 | E09        | `test_part2.py::TestOperators`     |
| Thms 5A/5B (iteration rate), choice of f                                      | E10        | `test_part2.py::TestIteration`     |
| Open question 1 (grids, continuous systems)                                   | E11        |                                    |
| Open question 2 (asynchronous DP)                                             | E12        | `test_part2.py::TestIteration`     |
| Approach B, control in practice                                               | E13        |                                    |
| Cross-check with `crosscheck/reference/`; error = iteration + relaxation bias | E14        | `test_crosscheck.py`               |
| Q\*\_P's zero set; what the ladder adds; margin scale (derived, see FINDINGS) | E15        | `test_part1.py::TestPropositions`  |
| River crossing: support-only viability, Parts I and II on one picture         | E16        | `test_crosscheck.py::TestExamples` |

## Design notes

- **Grids become finite MDPs.** A lookup's weights are transition probabilities:
  snap jumps to the nearest node, linear jumps to one of four corners with the
  bilinear weights. The theorems are about finite MDPs, so this keeps every
  computation inside them. Successors that leave the pendulum's grid go to an
  absorbing unsafe sink.
- **Exact references with certified error.** `EntropicReturnSolver` stacks Prop 5
  on top of Q\*\_P and uses Prop 6 for the start error. `ExactSoftminValue` runs
  Theorem 2A's finite-horizon recursion and brackets the tail as in its proof.
  `MinMarginValue` is exact (its values live in the finite set {l(x)}).
- **Forbidding, not multiplying.** Approaches A and B exclude flagged pairs from
  the max. Multiplying Q by an indicator, as the PDF writes it, would give
  forbidden pairs the value 0, which beats every genuinely unsafe value.
- **Two margins in Part I.** `from_safety_margin` keeps min(l, 0); `indicator`
  keeps only the sign (0 / -1, as in `crosscheck/reference/`). Part I only uses the
  sign, and the margin's scale acts as the ladder's starting level, so the
  indicator flags the same pairs sooner (E15).
- **A schedule can be defined by g = f^-1.** `InverseRationalSchedule` writes g
  in closed form; `SoftminSchedule` finds the other direction by bisection.
