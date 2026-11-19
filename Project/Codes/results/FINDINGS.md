# Findings: viability_softmin.pdf in practice

Read this with `report.md` in the same folder, which has every table and figure.
Every number below is copied from that run, `python -m viability.experiments`
(full sizes, 16 experiments, 2026-11-19). All computation is on finite MDPs. A
grid becomes an MDP by treating each lookup weight as a transition probability.

How each claim is known:

- **proved**: a written argument, in the PDF or here.
- **numerical**: measured on the instances named, with no guarantee beyond them.
- **heuristic**: a back-of-envelope estimate that the data happen to match.

## Correction to the previous version

The previous FINDINGS said that the rule "flag (x, a) when Q_k < 0" is **unsound**,
citing 16 wrong flags on the gridworld and 5 to 17 on each random MDP. **That was
wrong.** All of those flags sit on values of about 1e-16, which are floating-point
residues of the log-sum-exp (E15: |Q_60| <= 1e-14 on every viable pair). In exact
arithmetic, the rule is sound and complete already at k = 0. See finding 1. E05's
wording, its figure caption and the tests have been corrected.

## Cross-check with an independent implementation (E14)

`viability/crosscheck/reference/` holds two standalone scripts,
`entropic_viability_test.py` and `softmin.py`, written independently of the
package. They were run unchanged, and they model the same problem as
`IntegerIntegratorExample`.

- **Part I, numerical.** Every printed number is reproduced: 505 of 651 viable
  states, 1248 non-viable pairs, last flag at k = 31, and the flag counts at
  k = 0, 5, 10, 20, 30, 50. The same holds for slip 0.2 (1324 pairs) and for
  dt = 1 (536 viable states, 1191 pairs, last flag at k = 27).
- **Part II, numerical.** Also reproduced: 4999 levels to beta = 200; 505 states
  called safe, 146 called unsafe, 0 gray; max error 26.719, and 0.046 near the
  boundary. The worst state is (p, v) = (0, -10), with V_K = 2.781.
- **What softmin.py's error plot shows, numerical.** The "all states" error stays
  near 27 because of _relaxation bias_: ||V*(200) - V*\_inf|| = 26.9. The iterate
  itself is close to V*(beta): ||V_K - V*(200)|| = 0.157, against a Theorem 5A bound
  of 0.158. The bound is nearly attained at every checkpoint.

## The main findings

**1. Part I: the sign of Q\*\_P already decides viability (proved here; checked
numerically).**

The claim:

- Under Assumption 1, Q\*\_P(x, a) = 0 on every viable pair.
- On every non-viable pair, Q\*\_P(x, a) <= -delta (gamma p)^(N+1) < 0.
- For comparison, |W| >= delta gamma^(N+1).

Here delta = min over U of |l|, p is the smallest positive transition probability,
and N <= |X|.

The proof uses the argument of Prop 4 ((b) implies (a)):

1. Under every policy, a non-viable pair enters U within N + 1 steps with
   probability at least p^(N+1).
2. On that event, G <= -delta gamma^(N+1).
3. Since G <= 0 always, E[G] <= -delta (gamma p)^(N+1) for every policy.

Viable pairs have G = 0 almost surely under a safe policy.

The same reasoning shows that along Prop 7's iteration:

- On viable pairs, Q_k = 0 exactly. Every successor has an action with value 0,
  so the update returns -(1/lam) ln 1 = 0.
- On non-viable pairs, Q_k <= Q\*\_P < 0. By Jensen, T^lam <= T_P, and T_P is
  monotone.

So "flag when Q_k < 0" flags exactly the non-viable pairs at k = 0.

E15 confirms this on 9 instances:

- Q*\_P < 0 holds exactly on the non-viable pairs, and Q*\_P = 0 holds on every
  viable pair.
- With a rounding tolerance tau = 1e-12, the sign rule at k = 0 makes no false
  flags anywhere.

**What the entropic ladder adds** is that it removes the factor p^(N+1). |Q\*\_P|
shrinks with how likely failure is; |W| does not.

- On the risky-shortcut toy, |Q\*\_P| = 19 q, while W = -19 for every q from 0.1 to
  1e-12. Prop 7 still flags the risky action, at k = 18 to 27.
- On the river with slip 0.2, the smallest |Q\*\_P| on a non-viable pair is
  2.9e-13. The tolerance test therefore misses 8 pairs, while Prop 7 is exact.

So Part I's real value is robustness: for values that are only known up to an
error (rounding, estimation, function approximation), the entropic value keeps a
margin of order |W| however rare the failure. The PDF does not state this. This
is a derivation, not a novelty claim; no literature search was done.

**2. Part I: the margin's scale is the ladder's starting level (proved; measured).**

- The identity is Q*\_D(lam; s l) = s Q*_D(s lam; l), because E_lam(sX) = s E_{s lam}(X).
- So multiplying the margin on U by s only shifts the ladder, and Prop 7 needs
  about ln(s)/ln(1/gamma) more steps.
- Measured on the car wall: s = 20 and 400 delay the last flag by 58 and 117 steps,
  against a prediction of 58.4 and 116.8.
- On the integrator the delay is 20 and 49, against 28.4 and 56.9.

Our car wall used min(l, 0), whose span is 114.5, so detection finished at k = 320.
The 0/-1 margin of `entropic_viability_test.py` finishes the same detection at k = 92, with the same
flags. Since Part I only uses the sign of l, **use the 0/-1 margin**
(`DiscountedReturnModel.indicator`).

**3. Part II: the softmin value has a ceiling, so only its sign is informative
(heuristic, matched by the data).**

Because f^k(beta) -> 0, far-future terms count about gamma^k whatever the margin.

- **Our schedule.** With f(b) = b^3/(b^2 + c^2), the ceiling is
  V\*(beta) <~ beta ln(1/gamma)/(2c^2) - ln(1/(1-gamma))/beta. At beta = 300 the
  measured value was 0.299 on all three systems, against 0.298 predicted.
- **The reference scripts' schedule.** For g(s) = s + cs/(1+s^2), c takes the role of c^2.
  At beta = 200 the formula gives 2.623, and the exact max V\*(200) is 2.623.
- **Exact V*(beta) and V*\_inf.** Here, V*(beta) is the exact softmin value at
  level beta and V*\_inf is the exact viability value it should approach. The
  rigorous version is E08's bound by an absorbing state with margin max l. This is
  the PDF's open question 4 in concrete form: with 0 an attractor of f, the safe
  side converges only at impractically large beta.

**4. Part II: the sign is right at moderate beta (numerical).**

- Sign agreement with V\*\_inf reaches 100% by beta = 100 on the gridworld, the car
  wall and the pendulum (E08).
- On the integrator and the river, softmin.py's tol/eps = 0.25 classification
  has no errors and no gray states at beta = 200 (E14, E16).
- This rule is a heuristic, because no theorem ties a finite-beta value to a
  verdict. tol must stay below the ceiling, so with our c = 5 schedule (ceiling
  about 0.3 at beta = 300), tol = 0.25 would sit just under it.

**5. Part II: the choice of f changes the answer, not just the speed (numerical, E10).**

| f                     | sweeps to beta = 200 | first sweep with every sign right | wrong signs at the end                           |
| --------------------- | -------------------- | --------------------------------- | ------------------------------------------------ |
| c = 2, p = 2          | 5008                 | 1003                              | 0                                                |
| c = 5, p = 2          | 807                  | 220                               | 0                                                |
| c = 20, p = 2         | 55                   | never                             | 124 (all called viable, the dangerous direction) |
| c = 5, p = 1.5        | 175                  | 119                               | 0                                                |
| g(s) = s + 4s/(1+s^2) | 4999                 | 996                               | 0                                                |

The g-schedule behaves like c = 2, p = 2. That is expected, since
g(s) - s ~ c/s matches c^2 = 4: the final unsafe-side error is 0.574 for both. Of
those tried, **c = 5, p = 1.5 is the cheapest** with every sign right at the end.

**6. Theorem 5A's rate is tight (numerical).** The car-wall error equals the bound
(beta_0/beta_k) ||V_0 - V\*(beta_0)|| at every checkpoint (ratio 1.000, E10). It
also nearly equals it with the g-schedule (E14). Faster convergence
needs a different f or discounting (open question 3), not a sharper analysis.

**7. Almost-sure viability ignores probabilities (proved by definition; illustrated
in E16).**

- In the river, any slip > 0 (0.01, 0.2 or 0.5) gives the same kernel: 400 viable
  states, against 932 with no slip.
- That's because the current can win every step with positive probability.
- A "mostly safe" notion would need a different relaxation.

**8. Approach A and Approach B (numerical).**

- **Approach A** matched Prop 7 exactly on every instance (E05), although no
  theorem covers it.
- **Approach B** gave the safest controller. On the pendulum against a greedy
  adversary, from grid-viable starts, the robust first-maximiser policy failed 5.0%
  of 80 rollouts and the risk-neutral policy 3.8%. The softmin and Approach B
  policies failed 0%.
- On the car wall, all four policies behaved identically (1.2% under the
  adversary).
- **E13's failed check is this result.** It is a finding about the
  continuous-time system, not a broken theorem: viability on the grid is close
  to, but not the same as, viability of the continuous system.

## Grids and asynchronous updates (open questions 1 and 2, unchanged)

- **Snapping fails for the unstable pendulum.** Small angle changes snap back, so
  a falling pendulum looks frozen. Linear interpolation converges from the safe
  side: viable fraction 13% -> 18% -> 20%, and adversary failures 8.3% -> 6.7% ->
  1.7% (E11).
- **The car-wall grid must resolve one braking step.** With that, the snap kernel
  converges: 42.9% at 121x121, 42.8% at 241x241.
- **Linear interpolation behaves like an adversary under almost-sure viability.**
  It splits one successor into its corner nodes, and almost-sure viability must
  survive the worst corner every step, so the grid kernel is conservative (this
  follows from the definition and was not isolated in an experiment).
- **Asynchronous updates.** Gauss-Seidel and random-subset updates both end with
  every sign correct. Random subsets leave stale safe-side values (E12).

## Suggested next steps

1. **Part I.** Use the 0/-1 margin. Treat Prop 7 as a robustness device for
   approximate values, and test it that way: add noise to Q_0 and compare the
   certified rule against the tolerance sign test.
2. **Part II.** Study open question 4 directly: try schedules where f^k(beta) does
   not tend to 0, and measure the ceiling. Until then, read V\*(beta) as a sign
   test with c = 5, p = 1.5.
3. **The river.** The river figure's original script is not in `reference/`. If
   it is added, run E16 against it as E14 does for the integrator.
