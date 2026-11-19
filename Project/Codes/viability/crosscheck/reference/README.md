# Reference scripts

Two standalone scripts, kept exactly as received. They are an independent
implementation of the PDF on one model, and E14 uses their printed output as
its expected values.

| Script                       | What it does                                                                                                                                         |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `entropic_viability_test.py` | Part I: Prop 7 on an integer double integrator (p in 0..30, v in -10..10, a in -3..3, barycentric splitting), against the exact viability kernel     |
| `softmin.py`                 | Part II: Theorem 5A with g(s) = s + cs/(1+s^2), margin 29.5 - p, and a safe / gray / unsafe classification (imports the model from the first script) |

Run them from this folder:

```bash
uv run python entropic_viability_test.py                         # default settings
uv run python entropic_viability_test.py --slip 0.2 --iters 300
uv run python entropic_viability_test.py --dt 1.0
uv run python softmin.py
```

They are plain scripts, not part of the package API, and are excluded from ruff
and basedpyright in `pyproject.toml`.
