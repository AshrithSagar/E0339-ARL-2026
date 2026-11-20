# research/: when does risk sensitivity help detect unsafe actions?

A self-contained study built on the `viability` package. Everything for it lives
here: the design, the plan, the code, the tests and the results. Slides will be
added later.

| Path | What it is |
|---|---|
| `design.md` | the question and the three regimes (exact, estimated, approximate) |
| `plan.md` | the hypotheses H1-H3b, written down before any experiment ran, and how each could fail |
| `log.md` | every change or clarification to the plan, with its date |
| `riskdetect/environments.py` | `SlipperyCliffWalk`, `DelayedRiskChain` (new), and the `EnvironmentSuite` of six |
| `riskdetect/detectors.py` | K (support recursion), S (risk-neutral sign), E (Prop 7), and `DetectorPanel` |
| `riskdetect/estimation.py` | `TransitionSampler` (an empirical model from n samples per pair) and `UnionBound` |
| `riskdetect/approximation.py` | `BoundedNoise`, `StateAggregation`, the projected solvers, and `ThresholdSweep` (detection/false-alarm curve) |
| `riskdetect/experiments.py` | R1 (exact), R2 (estimated), R3a (noise), R3b (aggregation) |
| `results/report.md` | every table, check and figure from the last full run |
| `results/summary.md` | a verdict per hypothesis, the story, and a figure shortlist for the talk |

## Run

From the `Codes` folder:

```bash
uv run python -m research.riskdetect             # full run, about 3 min
uv run python -m research.riskdetect --quick     # about 15 s
uv run python -m research.riskdetect --only R3a
uv run --group test pytest research/tests        # 21 tests
```
