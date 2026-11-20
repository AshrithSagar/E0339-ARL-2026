# Summary: when does risk sensitivity help detect unsafe actions?

Verdicts on the hypotheses of `../plan.md`, written before the runs. Every number
is copied from `report.md` (full run, 2026-11-20, `python -m research.riskdetect`).
The detectors are:

- **K**: the exact support recursion;
- **S**: the risk-neutral sign test;
- **E**: Prop 7's certified entropic test.

| ID | Verdict | Evidence |
|---|---|---|
| H1 | confirmed | R1: K = S = E on all 6 environments |
| H2a | confirmed | R2: 0 disagreements in 1620 estimated models |
| H2b | confirmed | R2: 0 false alarms in 1620 estimated models |
| H2c | confirmed | R2: the observed P(all found) is never below the union bound (within 2 Monte-Carlo SE) |
| H2d | confirmed | R2: the log-log slope of n_95 against the gust probability p is -0.990 (allowed range [-1.3, -0.7]) |
| H3a | confirmed | R3a: worst-case flags match the prediction exactly (4 environments x 36 values of eps x 2 detectors) |
| H3b | **refuted** | R3b: E has the larger area on 1 of 3 environments at block size 2, and on 1 of 3 at block size 3 |

## The story, in three regimes

**1. Exact model: risk sensitivity is not needed.**
The plain risk-neutral sign test already decides viability exactly. *Status:
proved* (FINDINGS.md of the main package, finding 1). Checked again on 6
environments.

**2. Estimated model: risk sensitivity cannot help.**
With n samples per pair, all three detectors agreed on every one of 1620 estimated
models, and none ever raised a false alarm. A failure is missed only until it has
been sampled, so what matters is how rare the rarest failure is:

- **Union bound.** The number of samples needed for 95% confidence is close to the
  observed one: 54 against 50 on the river, 198 against 200 on the gridworld.
- **Cliff walk.** The samples needed to find 95% of non-viable pairs scale like
  1/p. The observed n_95 is 255, 91, 26 and 9 for p = 0.01, 0.03, 0.1 and 0.3,
  against 298, 98, 28 and 8 from "see the gust once, with probability 0.95".
- *Status: numerical (6 environments, 30 seeds).* The equivalence itself follows
  from regime 1 applied to the estimated model.

**3. Approximate values: here E can win, but only for the right kind of error.**

- **Bounded noise (R3a).** If every value is off by at most eps, S finds every
  non-viable pair only while eps < min |Q*_P| / 2. E does so while
  eps < min |Q*_D(100)| / 2. The ratio of the two margins is 1/p on the
  delayed-risk chain: 10, 100 and 994 for p = 0.1, 0.01 and 0.001. On the river it
  is 2e13, because min |Q*_P| is 2.9e-13 there. *Status: proved (a short argument)
  and checked exactly.*
- **State aggregation (R3b).** Averaging values over blocks of states is a more
  realistic kind of approximation, and there **E's advantage did not survive**.
  - On the river, E was better: area 0.982 against 0.970 with blocks of 2.
  - On the cliff walk, S was slightly better: 0.920 against 0.906.
  - On the chain they tied, at 0.198, below chance.
  - The chain's failure is a property of aggregation itself. The safe exit's
    absorbing state shares a block with the corridor state one step from failure,
    so the safe action scores worse than the risky one (-1.38 against -1.05) for
    both detectors.
  - *Status: numerical, 3 environments x 2 block sizes.*

**One-line takeaway.** Risk sensitivity does not help you find failures you
haven't seen. It helps you keep them when your values carry a bounded error, by a
factor of 1/(failure probability). It does not reliably help when the error comes
from merging states.

## What would explain H3b's failure (conjecture, not tested)

- Under bounded noise, E wins because its values sit near |W|, far from 0.
- Aggregation does not add a small error to a good value. It mixes the values of
  different states, so viable states inherit the risk of their block-mates.
- E's ladder pushes values toward the worst case, so it amplifies that inherited
  risk as much as the real risk.

A test of this: compare per-pair errors |Q~ - Q| under aggregation for S and E.
The conjecture predicts that E's errors on viable pairs grow like its values do.

## Figures for the talk (shortlist)

| Figure | Shows | Suggested slide |
|---|---|---|
| `figures/r3a_noise.png` | E keeps finding failures at value errors 10-994 times larger than S | the main result |
| `figures/r2_scaling.png` | samples needed scale like 1/p | "you have to see the failure" |
| `figures/r2_samples.png` | detection against samples on all 6 environments, with the bound | backup or detail |
| `figures/r3b_aggregation.png` | under aggregation, E is not reliably better | the honest caveat |

## Limits

- Six small environments. Sampling is uniform over pairs, with no exploration
  strategy.
- One kind of structural approximation: block averaging.
- No literature search has been done yet. The facts that almost-sure properties
  depend only on the support, and that learned models need a bound on p_min, are
  probably known from probabilistic model checking. Check before claiming anything
  as new.
