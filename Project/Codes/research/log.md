# Deviations log

- 2026-11-20: plan written before any R1-R3 experiment was run. The only data seen
  beforehand was a check that the sign test, Prop 7 and the support recursion agree
  on estimated models of the gridworld, the river with slip 0.2 and a random MDP,
  for n = 1, 3, 10 and 30. It motivated H2a.
- 2026-11-20, before running R1-R3, clarifications that do not change any prediction:
  - Detection rates count only non-viable pairs at safe states. Pairs at unsafe
    states are flagged trivially by every detector.
  - H3a: the rule is "flag if value < -(eps + 1e-12)". The extra 1e-12 absorbs
    floating-point residues on viable pairs, so the prediction becomes
    Q < -2 eps - 1e-12.
  - H3a uses lambda = 100 for Q*_D(lambda).
  - H3b is judged separately at block sizes 2 and 3. It counts as confirmed if E's
    area beats S's on at least 2 of the 3 environments at both sizes, refuted if
    that fails at both, and mixed otherwise.
  - The E score under aggregation is the projected ladder, run for the horizon
    that Prop 7 needs on the true model.
