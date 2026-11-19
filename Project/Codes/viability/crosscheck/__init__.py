"""An independent implementation of Parts I and II, and what the package learns from it.

`reference/` holds two standalone scripts, unchanged: entropic_viability_test.py
(Part I, Prop 7) and softmin.py (Part II, Theorem 5A), both on an integer double
integrator. The modules here rebuild what they compute with the package's classes:

- `integrator`: the scripts' double integrator (`IntegerIntegratorExample`);
- `river`: a river crossing rebuilt from a figure (`RiverCrossing`);
- `schedules`: the scripts' schedule, defined through g = f^-1;
- `classify`: the scripts' safe / gray / unsafe reading of a value table;
- `experiments`: E14 (cross-check), E15 (Part I's zero set), E16 (the river).

`experiments` is not imported here, so that the rest of the package can use this
module without importing the experiment framework.
"""

from viability.crosscheck.classify import (
    ClassificationScore,
    ThreeWayClassifier,
    Verdict,
)
from viability.crosscheck.integrator import (
    DoubleIntegratorSystem,
    IntegerIntegratorExample,
)
from viability.crosscheck.river import RiverCrossing
from viability.crosscheck.schedules import InverseRationalSchedule

__all__ = [
    "ClassificationScore",
    "DoubleIntegratorSystem",
    "IntegerIntegratorExample",
    "InverseRationalSchedule",
    "RiverCrossing",
    "ThreeWayClassifier",
    "Verdict",
]
