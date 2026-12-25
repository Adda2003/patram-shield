"""Core schemas, domain field specifications, Track 3 statuses, and ablation configurations for PatramShield."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class DocumentType(str, Enum):
    AUTO = "auto"
    GST_INVOICE = "gst_invoice"
    ELECTRICITY_BILL = "electricity_bill"
    LAB_REPORT = "lab_report"
    CORD_RECEIPT = "cord_receipt"
    DOCVQA = "docvqa"


class FieldStatus(str, Enum):
    AUTO_ACCEPT = "AUTO_ACCEPT"
    SELF_CORRECTED = "SELF_CORRECTED"
    FLAG_REVIEW = "FLAG_REVIEW"
    ABSTAINED = "ABSTAINED"


class Track3Status(str, Enum):
    ACCEPT = "accept"
    SEND_FOR_REVIEW = "send_for_review"
    ABSTAIN = "abstain"


def field_status_to_track3(status: FieldStatus) -> Track3Status:
    """Map internal pipeline status to the official Track 3 status vocabulary."""
    if status in (FieldStatus.AUTO_ACCEPT, FieldStatus.SELF_CORRECTED):
        return Track3Status.ACCEPT
    if status == FieldStatus.ABSTAINED:
        return Track3Status.ABSTAIN
    return Track3Status.SEND_FOR_REVIEW


class FieldSpec(BaseModel):
    name: str
    field_type: str  # "str", "float", "int", "date", "gstin", "enum"
    description: str
    criticality: float = 1.0  # higher = stricter error penalty
    format_hint: str = ""
    allowed_values: Optional[List[str]] = None


FIELD_SPECS: Dict[DocumentType, List[FieldSpec]] = {
    DocumentType.AUTO: [],
    DocumentType.GST_INVOICE: [
        FieldSpec(name="invoice_number", field_type="str", description="Invoice identifier", criticality=1.2, format_hint="exact alphanumeric string"),
        FieldSpec(name="invoice_date", field_type="date", description="Invoice issue date", criticality=1.0, format_hint="YYYY-MM-DD"),
        FieldSpec(name="due_date", field_type="date", description="Payment due date", criticality=1.0, format_hint="YYYY-MM-DD"),
        FieldSpec(name="seller_gstin", field_type="gstin", description="15-character seller GSTIN", criticality=1.5, format_hint="15 uppercase alphanumeric chars"),
        FieldSpec(name="buyer_gstin", field_type="gstin", description="15-character buyer GSTIN", criticality=1.3, format_hint="15 uppercase alphanumeric chars"),
        FieldSpec(name="subtotal", field_type="float", description="Taxable subtotal before GST in INR", criticality=1.4, format_hint="numeric float without currency symbol"),
        FieldSpec(name="cgst_amount", field_type="float", description="Central GST amount in INR", criticality=1.3, format_hint="numeric float"),
        FieldSpec(name="sgst_amount", field_type="float", description="State GST amount in INR", criticality=1.3, format_hint="numeric float"),
        FieldSpec(name="grand_total", field_type="float", description="Final payable grand total in INR", criticality=1.6, format_hint="numeric float"),
        FieldSpec(name="line_item_count", field_type="int", description="Number of billed line items in the table", criticality=0.9, format_hint="positive integer"),
    ],
    DocumentType.ELECTRICITY_BILL: [
        FieldSpec(name="consumer_number", field_type="str", description="Consumer account number", criticality=1.3, format_hint="exact alphanumeric code"),
        FieldSpec(name="consumer_name", field_type="str", description="Name of consumer", criticality=0.9, format_hint="plain text name"),
        FieldSpec(name="bill_date", field_type="date", description="Bill generation date", criticality=1.0, format_hint="YYYY-MM-DD"),
        FieldSpec(name="due_date", field_type="date", description="Bill payment due date", criticality=1.1, format_hint="YYYY-MM-DD"),
        FieldSpec(name="previous_reading", field_type="float", description="Previous meter reading in kWh", criticality=1.4, format_hint="numeric float"),
        FieldSpec(name="present_reading", field_type="float", description="Present meter reading in kWh", criticality=1.4, format_hint="numeric float"),
        FieldSpec(name="units_consumed", field_type="float", description="Total units consumed in kWh", criticality=1.5, format_hint="numeric float"),
        FieldSpec(name="amount_payable", field_type="float", description="Total amount payable in INR", criticality=1.6, format_hint="numeric float"),
    ],
    DocumentType.LAB_REPORT: [
        FieldSpec(name="patient_code", field_type="str", description="Synthetic patient ID code", criticality=1.2, format_hint="exact alphanumeric code"),
        FieldSpec(name="sample_date", field_type="date", description="Sample collection date", criticality=1.0, format_hint="YYYY-MM-DD"),
        FieldSpec(name="report_date", field_type="date", description="Report release date", criticality=1.0, format_hint="YYYY-MM-DD"),
        FieldSpec(name="haemoglobin_g_dl", field_type="float", description="Haemoglobin value in g/dL", criticality=1.6, format_hint="numeric float"),
        FieldSpec(name="fasting_glucose_mg_dl", field_type="float", description="Fasting Blood Glucose in mg/dL", criticality=1.5, format_hint="numeric float"),
        FieldSpec(name="hba1c_pct", field_type="float", description="HbA1c percentage", criticality=1.5, format_hint="numeric float"),
        FieldSpec(
            name="haemoglobin_status",
            field_type="enum",
            description="Printed clinical flag for Haemoglobin",
            criticality=1.5,
            format_hint="one of LOW, NORMAL, HIGH",
            allowed_values=["LOW", "NORMAL", "HIGH"],
        ),
    ],
    DocumentType.CORD_RECEIPT: [
        FieldSpec(name="subtotal", field_type="float", description="Receipt subtotal before tax/service in IDR", criticality=1.3, format_hint="plain integer/numeric amount in IDR (Indonesian receipts use '.' as a thousands separator, e.g. 60.000 -> 60000; null if not printed)"),
        FieldSpec(name="tax", field_type="float", description="Tax amount printed on receipt in IDR", criticality=1.2, format_hint="plain integer/numeric amount in IDR (e.g. 5.000 -> 5000; null if not printed)"),
        FieldSpec(name="total", field_type="float", description="Grand total paid on receipt in IDR", criticality=1.6, format_hint="plain integer/numeric grand total in IDR (Indonesian receipts use '.' as a thousands separator, e.g. 60.000 -> 60000)"),
        FieldSpec(name="line_item_count", field_type="int", description="Number of distinct menu/product items", criticality=0.9, format_hint="positive integer"),
    ],
    DocumentType.DOCVQA: [
        FieldSpec(name="answer", field_type="str", description="Direct answer to the visual question", criticality=1.5, format_hint="concise verbatim answer or null if unanswerable"),
    ],
}


class ScanQualityReport(BaseModel):
    width: int
    height: int
    blur_score: float = Field(description="2D Laplacian variance; higher is sharper")
    contrast_score: float = Field(description="(p95 - p5) / 255.0 in [0, 1]")
    clipping_fraction: float = Field(description="Fraction of pixels saturated <=5 or >=250")
    ink_density: float = Field(description="Fraction of dark foreground ink pixels")
    estimated_skew_deg: float = Field(description="Coarse skew angle estimate in degrees")
    quality_score: float = Field(ge=0.0, le=1.0)
    is_unreadable: bool = False
    issues: List[str] = Field(default_factory=list)


class TokenConfidence(BaseModel):
    min_token_prob: float = Field(default=1.0, ge=0.0, le=1.0)
    geo_mean_prob: float = Field(default=1.0, ge=0.0, le=1.0)
    mean_entropy: float = Field(default=0.0, ge=0.0)
    min_top1_top2_margin: float = Field(default=1.0, ge=0.0, le=1.0)
    num_tokens: int = Field(default=0, ge=0)
    source: str = Field(default="whitebox_logprobs", description="whitebox_logprobs | fallback_uniform")


class InvariantCheckResult(BaseModel):
    rule_id: str
    passed: bool
    severity: str = "error"  # "error" | "warning"
    fields_involved: List[str]
    message: str
    model_hint: str = ""  # Strictly value-free hint for blind re-read (NEVER contains expected/computed values)
    expected_value: Optional[Any] = None
    observed_value: Optional[Any] = None


class EscalationTrace(BaseModel):
    triggered: bool = False
    trigger_reasons: List[str] = Field(default_factory=list)
    reread_value: Optional[Any] = None
    enhanced_value: Optional[Any] = None
    crop_region: Optional[str] = None
    markdown_value: Optional[Any] = None
    prompt_injection_detected: bool = False
    agreement_score: Optional[float] = None
    outcome: str = "not_needed"  # "not_needed" | "confirmed" | "self_corrected" | "disagreed" | "abstained"


class FieldDecision(BaseModel):
    field: str
    value: Optional[Any] = None
    raw_pass1_value: Optional[Any] = None
    status: FieldStatus
    track3_status: Optional[Track3Status] = None
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence: TokenConfidence = Field(default_factory=TokenConfidence)
    invariants: List[InvariantCheckResult] = Field(default_factory=list)
    escalation: EscalationTrace = Field(default_factory=EscalationTrace)
    cross_prompt_agreed: Optional[bool] = None
    bbox: Optional[List[float]] = None
    reason: str = ""

    @model_validator(mode="after")
    def _populate_track3_status(self) -> "FieldDecision":
        if self.track3_status is None:
            self.track3_status = field_status_to_track3(self.status)
        return self


class StageTimings(BaseModel):
    scan_ms: float = 0.0
    pass1_ms: float = 0.0
    verify_ms: float = 0.0
    escalation_ms: float = 0.0
    conformal_ms: float = 0.0
    total_ms: float = 0.0
    recorded_gpu_latency_ms: float = 0.0
    gpu_calls: int = 0


class DocumentAuditResult(BaseModel):
    doc_id: str
    doc_type: DocumentType
    backend_mode: str
    model_id: str
    target_ser_alpha: float
    conformal_threshold: float
    scan_quality: ScanQualityReport
    fields: List[FieldDecision]
    invariants: List[InvariantCheckResult]
    raw_pass1_text: str = ""
    markdown_text: str = ""
    summary: Dict[str, Any] = Field(default_factory=dict)
    timings: StageTimings = Field(default_factory=StageTimings)


class PipelineConfig(BaseModel):
    name: str = "full_patram_shield"
    enable_abstention_prompt: bool = True
    enable_scan_gate: bool = True
    enable_invariants: bool = True
    enable_token_confidence: bool = True
    enable_adaptive_reread: bool = True
    enable_cross_prompt_markdown: bool = True
    enable_injection_guard: bool = True
    enable_conformal_control: bool = True
    target_ser_alpha: float = 0.01
    conformal_threshold_override: Optional[float] = None
    escalation_confidence_cutoff: float = 0.78
    escalation_margin_cutoff: float = 0.35
    blur_hard_cutoff: float = 4.0
    blur_soft_cutoff: float = 50.0
    min_ink_density: float = 0.004
    max_ink_density: float = 0.85
    max_escalation_fields: int = 4


ABLATION_PRESETS: Dict[str, PipelineConfig] = {
    "baseline_vanilla": PipelineConfig(
        name="baseline_vanilla",
        enable_abstention_prompt=False,
        enable_scan_gate=False,
        enable_invariants=False,
        enable_token_confidence=False,
        enable_adaptive_reread=False,
        enable_cross_prompt_markdown=False,
        enable_injection_guard=False,
        enable_conformal_control=False,
    ),
    "native_abstention": PipelineConfig(
        name="native_abstention",
        enable_abstention_prompt=True,
        enable_scan_gate=False,
        enable_invariants=False,
        enable_token_confidence=False,
        enable_adaptive_reread=False,
        enable_cross_prompt_markdown=False,
        enable_injection_guard=False,
        enable_conformal_control=False,
    ),
    "baseline_logprob_threshold": PipelineConfig(
        name="baseline_logprob_threshold",
        enable_abstention_prompt=True,
        enable_scan_gate=False,
        enable_invariants=False,
        enable_token_confidence=True,
        enable_adaptive_reread=False,
        enable_cross_prompt_markdown=False,
        enable_injection_guard=False,
        enable_conformal_control=True,
    ),
    "ablation_no_scan_gate": PipelineConfig(
        name="ablation_no_scan_gate",
        enable_abstention_prompt=True,
        enable_scan_gate=False,
        enable_invariants=True,
        enable_token_confidence=True,
        enable_adaptive_reread=True,
        enable_cross_prompt_markdown=True,
        enable_injection_guard=True,
        enable_conformal_control=True,
    ),
    "ablation_no_invariants": PipelineConfig(
        name="ablation_no_invariants",
        enable_abstention_prompt=True,
        enable_scan_gate=True,
        enable_invariants=False,
        enable_token_confidence=True,
        enable_adaptive_reread=True,
        enable_cross_prompt_markdown=True,
        enable_injection_guard=False,
        enable_conformal_control=True,
    ),
    "ablation_no_logprobs": PipelineConfig(
        name="ablation_no_logprobs",
        enable_abstention_prompt=True,
        enable_scan_gate=True,
        enable_invariants=True,
        enable_token_confidence=False,
        enable_adaptive_reread=True,
        enable_cross_prompt_markdown=True,
        enable_injection_guard=True,
        enable_conformal_control=True,
    ),
    "ablation_no_reread": PipelineConfig(
        name="ablation_no_reread",
        enable_abstention_prompt=True,
        enable_scan_gate=True,
        enable_invariants=True,
        enable_token_confidence=True,
        enable_adaptive_reread=False,
        enable_cross_prompt_markdown=False,
        enable_injection_guard=True,
        enable_conformal_control=True,
    ),
    "full_patram_shield": PipelineConfig(
        name="full_patram_shield",
        enable_abstention_prompt=True,
        enable_scan_gate=True,
        enable_invariants=True,
        enable_token_confidence=True,
        enable_adaptive_reread=True,
        enable_cross_prompt_markdown=True,
        enable_injection_guard=True,
        enable_conformal_control=True,
    ),
}
