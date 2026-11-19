"""Section 1: entropic risk of the discounted return and non-viability detection."""

from viability.part1.detection import (
    CertifiedFlagRule,
    DetectionResult,
    FlagRule,
    NonViabilityDetector,
    SignFlagRule,
)
from viability.part1.model import DiscountedReturnModel
from viability.part1.solvers import (
    EntropicReturnOperator,
    EntropicReturnSolver,
    EntropicReturnValue,
    RiskNeutralQSolver,
    RobustReturnSolver,
)

__all__ = [
    "CertifiedFlagRule",
    "DetectionResult",
    "DiscountedReturnModel",
    "EntropicReturnOperator",
    "EntropicReturnSolver",
    "EntropicReturnValue",
    "FlagRule",
    "NonViabilityDetector",
    "RiskNeutralQSolver",
    "RobustReturnSolver",
    "SignFlagRule",
]
