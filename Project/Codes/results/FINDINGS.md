# Findings

Everything is computed on finite MDPs: grids become MDPs by treating lookup weights as transition probabilities.
"Exact" means certified: `V*_inf` exactly, `Q*_D(lambda)` and `V*(beta)` to within a proven error bound of about 1e-9.

## The claims hold

Every theorem-level check passes (27 of 28 checks; the one failure is a
practical rollout check in E13, discussed below).

| Claim                                             | Verdict                | Evidence                                                                          |
| ------------------------------------------------- | ---------------------- | --------------------------------------------------------------------------------- |
| Prop 1: E_beta -> ess inf, monotone               | holds                  | E01: bounds m <= E_beta <= m - ln(p)/beta hold on every beta tested               |
| Prop 3: lim Q\*\_D(lambda) = W                    | holds                  | E02: gap to W shrinks like 1/lambda (fitted slope -1.00 on the toy and gridworld) |
| Prop 4: non-viable iff W < 0                      | holds                  | E02: exact agreement on 22 of 22 instances                                        |
| Prop 5: Bellman + gamma-contraction               | holds                  | E03: residuals within the certified error; contraction ratio <= gamma             |
| Prop 6: Q*\_P - lambda c_gamma <= Q*\_D <= Q\*\_P | holds                  | E04                                                                               |
| Prop 7: detection is sound and complete           | holds                  | E05: 0 false flags, 0 misses on every instance                                    |
| Lemma 1, Theorem 1 (fixed policy)                 | holds                  | E06                                                                               |
| Thms 2A/2B (Bellman across levels)                | holds                  | E07: residuals at machine precision (<= 7e-15)                                    |
| Thm 3A (optimal limit)                            | holds, slowly          | E08: see "the squash" below                                                       |
| Lemma 5 (modulus f(beta)/beta)                    | holds, and is attained | E09: observed ratio reaches the bound to 4 digits                                 |
| Thm 5A/5B (rate beta_0/beta_k)                    | holds, and is attained | E10: on the car wall the error equals the bound at every checkpoint               |

## What happens in practice

**1. The softmin value has a ceiling; only its sign is informative at usable beta.**
At beta = 300, the largest `V*(beta)` on any viable state is **0.299 in all three
systems** (gridworld, car wall, pendulum), although the true `V*_inf` reaches 2,
80 and 0.48. The reason: `f^k(beta)` decreases by about `c^2 / f^k` per step and
collapses once it drops below `c`, so far-future terms contribute about `gamma^k`
whatever the margin. This gives `V*(beta) <~ beta ln(1/gamma)/(2 c^2) -
ln(1/(1-gamma))/beta` = 0.298 at beta = 300, c = 5, matching the data. A rigorous
version, checked in E08: `V*(beta)` is at most the value of an absorbing state
with margin `max l`. For a state safe forever with margin 40, `V*(beta)` reaches
40 only around beta = 2000 with c = 1, is 10 at beta = 10^4 with c = 5, and stays
below 1 with c = 20 (E08, squash figure). This is the PDF's open question 4 made
concrete: with 0 as an attractor of f, the safe side converges only at
impractically large beta.

**2. The sign is right once beta is large enough, and the boundary is exact.**
Sign agreement with `V*_inf` reaches 100% by beta = 100 on all three systems (E08).
The zero level of `V*(300)` lies on the exact viability boundary (E08 maps). The
error on the unsafe side shrinks as beta grows (car wall: 8.6 -> 0.38). So the
practical use of Part II is as a sign test, not as a margin estimate.

**3. The choice of f changes the answer at a given beta, not only the speed.**
All four schedules reach beta = 200, but with c = 20 the result still calls **124
non-viable states viable** (the dangerous direction), while c = 2, c = 5 and the
p = 1.5 schedule end with no sign errors (E10). The reason is that `V*(beta)`
itself depends on f through the inner levels `f^k(beta)`. Cost differs a lot: 5008
sweeps (c = 2), 807 (c = 5), 175 (c = 5, p = 1.5). Of those tried, c = 5, p = 1.5
is the cheapest schedule with every sign right at the end.

**4. Theorem 5A's rate is tight.** The contraction modulus `f(beta)/beta` is
attained (E09), and the car-wall error equals `(beta_0/beta_k) ||V_0 - V*(beta_0)||`
at every checkpoint (E10). Faster convergence needs a different f or different
discounting (open question 3), not a sharper analysis.

**5. Part I detection works, but it waits.** `c_gamma` is huge on the car wall
(5.9e5), and flags arrive at `k = ceil(ln(c_gamma/|W|)/ln(1/gamma))` almost
exactly (median error 0 steps), around k = 120-320. The bound in Prop 6 is nearly
tight at small lambda (up to 75% of lambda c_gamma) and very loose at large lambda
(<= 0.4%), which is why the certified threshold starts so high (E04). The naive
rule "flag when Q_k < 0" is **unsound**: 16 wrong flags on the gridworld and 5-17 on
each random MDP (E05).

**6. Approach A matched Prop 7 exactly** on every instance tested (E05), although
no theorem covers it.

**7. Approach B gives the safest controller.** In the continuous pendulum under a
greedy adversary, from grid-viable starts, the exact robust policy fails **5%** of
rollouts and the risk-neutral policy 3.8%, while the softmin and Approach B
policies fail **0%** (E13). The robust policy takes the first action that attains
`max Q*_inf`, and many actions tie there. Approach B, which restricts to Part I's
unflagged actions and ranks them by softmin value, breaks those ties sensibly.
On the car wall all four policies behave identically.

## Grids (open question 1)

- **The grid must resolve one step of control.** The car-wall snap kernel
  converges (42.9% at 121x121, 42.8% at 241x241). With coarse speed resolution it
  is meaningless (53.7% at 61x61).
- **Snapping fails for the unstable pendulum.** Small angle changes snap back to
  the same node, so a falling pendulum looks frozen and "viable". The robust policy
  then fails 52-100% of rollouts from grid-viable starts at every resolution tried.
- **Linear interpolation converges from the safe side.** Pendulum viable fraction
  rises 13% -> 18% -> 20% (61 -> 101 -> 151), and adversary failures fall 8.3% ->
  6.7% -> 1.7%.
- **From grid-viable car-wall starts at 121x121 and finer:** 0 failures under the
  true law and under the adversary in E11 (60 rollouts), and 1 of 80 under the
  adversary in E13. Grid viability is close to, but not exactly, continuous
  viability.
- **Non-viable really is non-viable.** From safe-but-non-viable car-wall starts
  the adversary crashes 100% of rollouts (E13).

## Asynchronous updates (open question 2)

All schemes end with every sign correct on the car wall and the gridworld (E12):
8-block Gauss-Seidel, and updating only a random 50% or 10% of states per level.
Gauss-Seidel gets the signs right in fewer levels than synchronous updates. Random
partial updates take longer, and their values on the safe side stay stale (up to 73
away from the synchronous values) even when the signs are right. Empirically,
asynchronous DP converges in sign; a proof would need to handle levels that some
states skip.

## Suggested next steps

1. Study open question 4 directly: try schedules where `f^k(beta)` does not tend
   to 0 (for example a floor on the level), measure the ceiling, and see which
   theorems survive.
2. Use c = 5, p = 1.5 as the default schedule, and grids that resolve one control
   step, with linear lookups for unstable systems.
3. Prefer Approach B for control: Part I flags first, then the softmin value
   restricted to unflagged actions.
