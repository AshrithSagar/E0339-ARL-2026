# Design: when does risk sensitivity help detect unsafe actions?

Working copy of the design. The original is `research/risk-sensitivity-detection-design.md`
in the claude.ai Project.

- **Question.** In a finite MDP, three detectors decide which state-action pairs
  are non-viable:
  - K, the support recursion;
  - S, the risk-neutral sign test;
  - E, Prop 7's certified entropic test.

  When do they agree, what does each need, and when does E beat S?
- **Regime 1, exact model.** Q*_P = 0 on viable pairs and <= -delta (gamma p)^(N+1)
  on non-viable ones, so S is already exact. This is proved.
- **Regime 2, estimated model.** The empirical model is solved exactly, so K, S and
  E agree, and they only miss failures that have not been sampled. The samples
  needed are set by p_min.
- **Regime 3, approximate values.** With a bounded value error eps, S needs
  eps < |Q*_P| / 2, which shrinks with p. E needs eps < |Q*_D| / 2, which tends to
  |W| / 2 and does not depend on p. Whether this survives a structural
  approximation (state aggregation) was the open question.
- **Output.** A presentation.
- **Not studied.** Continuous states, model-free learning, Part II, mostly-safe
  viability, and active exploration.
