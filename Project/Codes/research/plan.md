---
title: "When does risk sensitivity help detect unsafe actions? Research plan"
type: plan
created: 2026-11-20
updated: 2026-11-20
status: ready
design: "design.md"
---

# Research plan

**Research question.** Three detectors decide which state-action pairs are
non-viable:

- **K**, the exact support recursion;
- **S**, the risk-neutral sign test (Q*_P < -tau);
- **E**, Prop 7's certified entropic test.

The question is when they agree, what each one needs, and where E beats S, in
three regimes: the exact model, a model estimated from samples, and approximate
values.

**Method.** Run all three detectors on six environments, then compare their flags
against the exact answer of the true model. The environments are:

- two new ones: a slippery cliff walk and a delayed-risk chain;
- four existing ones: a river crossing with slip, a slippery gridworld, random
  MDPs, and an integer integrator with slip.

The predictions below were written before any of these experiments were run.
Results that contradict a prediction are reported as such. Any change of plan goes
into `log.md`, with the date and the reason.

**Output target.** A presentation; what goes in is decided later.

## Hypotheses and how each could fail

| ID | Prediction | It fails if |
|---|---|---|
| H1 | Exact model: S (tau = 0), E and K flag the same pairs on every environment | any environment has a pair where they differ |
| H2a | Estimated model (n samples per pair): S (tau = 0), E and K on the empirical model always agree | any (environment, n, seed) where they differ |
| H2b | The empirical model never flags a viable pair (no false alarms) | any false alarm |
| H2c | P(every non-viable pair found) >= 1 - |supp| (1 - p_min)^n (union bound) | the observed rate over 30 seeds falls below the bound by more than 2 Monte-Carlo standard errors |
| H2d | On the cliff walk, the samples needed to find 95% of non-viable pairs scale like 1/p | the log-log slope of n_95 against p lies outside [-1.3, -0.7] |
| H3a | Bounded noise of size eps, with the rule "flag if value < -eps": S finds exactly the pairs with Q*_P < -2 eps, and E those with Q*_D(lam) < -2 eps (worst-case noise) | any pair on the wrong side of its predicted threshold |
| H3b | State aggregation: on environments with rare failures (cliff p = 0.01, chain p = 0.01, river slip 0.2), E's detection-against-false-alarm curve (ROC) has a larger area than S's | E's area is at most S's on 2 or more of the 3 |

H1 and H3a follow from short proofs, so they are checks of the code. H2a and H2b
should also hold by construction. H2c, H2d and H3b are the real empirical
questions, and H3b is the one that could plausibly fail.

## Tasks

### T1: package skeleton and environments
**Files:** `riskdetect/__init__.py`, `riskdetect/environments.py`, `tests/test_riskdetect.py`
- [ ] `SlipperyCliffWalk(slip)`: a 4x12 grid with the cliff on the bottom row. After each move, a gust pushes the agent one cell toward the cliff with probability `slip`.
- [ ] `DelayedRiskChain(depth, p)`: a deterministic corridor of length `depth`; at its end the risky action fails with probability p. Closed forms: Q*_P = -p gamma^(depth+1)/(1-gamma) and W = -gamma^(depth+1)/(1-gamma), both for the risky pair at the start.
- [ ] `EnvironmentSuite`: the six environments with names, in one place.
- [ ] Tests: the closed forms of the chain, the cliff-walk structure, and that the margin is negative exactly on the unsafe cells.

### T2: detectors
**Files:** `riskdetect/detectors.py`
- [ ] `Detector` ABC with `flag(model) -> BoolArray` of shape (A, S).
- [ ] `SupportDetector` (K), `RiskNeutralSignDetector(tau)` (S) and `CertifiedEntropicDetector(n_iter)` (E), the last reusing `viability.part1`.
- [ ] Tests: on the river, all three agree with the exact answer.

### T3: estimated models
**Files:** `riskdetect/estimation.py`
- [ ] `TransitionSampler(n, seed)`: draws n successors per pair and returns the empirical `FiniteMDP`.
- [ ] `UnionBound`: the probability that every non-viable pair is found, and the n needed for confidence 1 - eta.
- [ ] Tests: as n grows the empirical model converges to the true one, and its support is always a subset of the true support.

### T4: approximate values
**Files:** `riskdetect/approximation.py`
- [ ] `BoundedNoise(eps, mode)`: `worst` pushes non-viable pairs toward 0 and viable pairs down; `random` is uniform on [-eps, eps].
- [ ] `StateAggregation(blocks)`: averages Q within blocks of states. It is applied after each backup for both T_P and T^lambda, which keeps both iterations gamma-contractions.
- [ ] `ThresholdSweep`: detection and false-alarm rates over a range of thresholds, and the area under the curve.
- [ ] Tests: aggregation into single-state blocks reproduces the exact values, and the noise bound holds.

### T5: experiments
**Files:** `riskdetect/experiments.py`, `riskdetect/__main__.py`. These reuse `viability.experiments.framework` for the report.
- [ ] R1 (H1): agreement table over the six environments.
- [ ] R2 (H2a-d): detection against n for n in {1, 2, 5, 10, 20, 50, 100, 200, 500}, 30 seeds, the bound overlaid, and n_95 against p on the cliff walk for p in {0.01, 0.03, 0.1, 0.3}.
- [ ] R3a (H3a): detection against eps for S and E on the chain (p in {0.1, 0.01, 0.001}) and the river, with the predicted thresholds marked.
- [ ] R3b (H3b): ROC curves of S and E under aggregation with block sizes 2 and 3 on the grid environments, and the area under each.

### T6: run and write up
**Files:** `results/report.md`, `results/figures/*.png`, `results/summary.md`
- [ ] Full run; every check is computed, none asserted.
- [ ] `summary.md`: each hypothesis marked confirmed, refuted or inconclusive, with numbers copied from the report.
- [ ] Shortlist the figures that could go in the talk.

## Verification

Done when all of the following hold:

- [ ] `pytest research/tests` passes, and planted bugs in the new code are caught (at least 5 tried).
- [ ] ruff and pyright are clean on `research/`.
- [ ] `python -m research.riskdetect` regenerates `results/report.md` without errors.
- [ ] `summary.md` gives each of H1, H2a-d, H3a and H3b a verdict, each tied to a check in the report.

## Deviations log

See `log.md`.
