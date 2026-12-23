"""PatramShield: Verifiable, Conformal Zero-Silent-Error Document Intelligence for Patram 1.5."""

from patram_shield.schemas import (
    ABLATION_PRESETS,
    DocumentAuditResult,
    DocumentType,
    EscalationTrace,
    FIELD_SPECS,
    FieldDecision,
    FieldStatus,
    InvariantCheckResult,
    PipelineConfig,
    ScanQualityReport,
    TokenConfidence,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ABLATION_PRESETS",
    "DocumentAuditResult",
    "DocumentType",
    "EscalationTrace",
    "FIELD_SPECS",
    "FieldDecision",
    "FieldStatus",
    "InvariantCheckResult",
    "PipelineConfig",
    "ScanQualityReport",
    "TokenConfidence",
]
