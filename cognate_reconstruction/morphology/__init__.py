"""Morphology utilities: deterministic reduplication detection and opt-in paradigm IR."""

from cognate_reconstruction.morphology.internal_reconstruction import (
    InternalReconstructionSignal,
    LearnedCellAffix,
    ParadigmAnalysisReport,
    analyze_family_paradigms,
)
from cognate_reconstruction.morphology.reduplication import (
    ReduplicationAnalysis,
    detect_reduplication,
)

__all__ = [
    "InternalReconstructionSignal",
    "LearnedCellAffix",
    "ParadigmAnalysisReport",
    "ReduplicationAnalysis",
    "analyze_family_paradigms",
    "detect_reduplication",
]
