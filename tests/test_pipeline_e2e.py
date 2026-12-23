"""End-to-end tests of the 5-layer PatramShieldPipeline & all 5 ablations using an explicit test-only mock backend."""

from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from patram_shield.conformal import ConformalRiskController
from patram_shield.patram_backend import GenerationResult, PatramBackend
from patram_shield.pipeline import PatramShieldPipeline
from patram_shield.schemas import ABLATION_PRESETS, DocumentType, FieldStatus, PipelineConfig, TokenConfidence
from patram_shield.verifiers import compute_gstin_checksum


class _TestOnlyMockBackend(PatramBackend):
    """Explicit test-only mock backend (never used for real benchmark reporting)."""

    mode = "test_mock"
    model_id = "test-mock-patram"

    def __init__(self, responses_by_pass: Dict[str, GenerationResult]) -> None:
        self.responses_by_pass = responses_by_pass
        self.calls: List[str] = []

    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        self.calls.append(pass_tag)
        return self.responses_by_pass.get(pass_tag) or next(iter(self.responses_by_pass.values()))


def _crisp_img() -> Image.Image:
    img = Image.new("RGB", (900, 1100), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(100, 950, 40):
        draw.rectangle([60, y, 820, y + 10], fill=(20, 20, 25))
    return img


def _high_conf(fields: List[str], overrides: Optional[Dict[str, TokenConfidence]] = None) -> Dict[str, TokenConfidence]:
    base = {
        f: TokenConfidence(min_token_prob=0.98, geo_mean_prob=0.99, mean_entropy=0.05, min_top1_top2_margin=0.96, num_tokens=3)
        for f in fields
    }
    if overrides:
        base.update(overrides)
    return base


def test_self_correction_recovers_arithmetic_slip():
    s_gstin = "29ABCDE1234F1Z" + compute_gstin_checksum("29ABCDE1234F1Z")
    b_gstin = "29PQRST5678G1Z" + compute_gstin_checksum("29PQRST5678G1Z")
    fields = [
        "invoice_number", "invoice_date", "due_date", "seller_gstin", "buyer_gstin",
        "subtotal", "cgst_amount", "sgst_amount", "grand_total", "line_item_count",
    ]
    # Pass 1 misreads grand_total as 11900.0 instead of 11800.0 with low digit margin
    pass1_vals = {
        "invoice_number": "INV-2026-00001",
        "invoice_date": "2026-10-01",
        "due_date": "2026-10-31",
        "seller_gstin": s_gstin,
        "buyer_gstin": b_gstin,
        "subtotal": 10000.0,
        "cgst_amount": 900.0,
        "sgst_amount": 900.0,
        "grand_total": 11900.0,
        "line_item_count": 2,
    }
    pass1_confs = _high_conf(
        fields,
        {"grand_total": TokenConfidence(min_token_prob=0.58, geo_mean_prob=0.80, mean_entropy=0.85, min_top1_top2_margin=0.18, num_tokens=3)},
    )
    # Pass 2A and Pass 2B focused OCR 3.0 re-reads both recover 11800.0 cleanly!
    pass2_vals = {"subtotal": 10000.0, "cgst_amount": 900.0, "sgst_amount": 900.0, "grand_total": 11800.0}
    pass2_confs = _high_conf(list(pass2_vals.keys()))

    mock = _TestOnlyMockBackend(
        {
            "pass1_abstain": GenerationResult("{}", pass1_vals, {}, pass1_confs, 120.0, "test_mock", "test"),
            "pass2a_reread": GenerationResult("{}", pass2_vals, {}, pass2_confs, 45.0, "test_mock", "test"),
            "pass2b_enhanced": GenerationResult("{}", pass2_vals, {}, pass2_confs, 45.0, "test_mock", "test"),
        }
    )

    ctrl = ConformalRiskController(thresholds={"0.01": 0.25}, n_cal=100)
    pipe = PatramShieldPipeline(backend=mock, config=ABLATION_PRESETS["full_patram_shield"], conformal_controller=ctrl)
    res = pipe.audit_document(_crisp_img(), DocumentType.GST_INVOICE, doc_id="test_recover")

    by_field = {d.field: d for d in res.fields}
    assert by_field["grand_total"].value == 11800.0
    assert by_field["grand_total"].status == FieldStatus.SELF_CORRECTED
    assert by_field["subtotal"].status == FieldStatus.AUTO_ACCEPT
    # Pass 2A alone resolved gst_arithmetic_total cleanly -> NO pass2b needed (2 GPU calls total!)
    assert res.timings.gpu_calls == 2
    assert mock.calls == ["pass1_abstain", "pass2a_reread"]


def test_pass2a_self_correction_not_overwritten_by_broken_pass2b():
    s_gstin = "29ABCDE1234F1Z" + compute_gstin_checksum("29ABCDE1234F1Z")
    b_gstin = "29PQRST5678G1Z" + compute_gstin_checksum("29PQRST5678G1Z")
    fields = [
        "invoice_number", "invoice_date", "due_date", "seller_gstin", "buyer_gstin",
        "subtotal", "cgst_amount", "sgst_amount", "grand_total", "line_item_count",
    ]
    # Simulate gst_06_clean slip: pass1 reads 36881.88, pass2a fixes to 36681.88, broken pass2b would fail math!
    pass1_vals = {
        "invoice_number": "INV-2026-92986",
        "invoice_date": "2026-03-12",
        "due_date": "2026-04-26",
        "seller_gstin": s_gstin,
        "buyer_gstin": b_gstin,
        "subtotal": 31086.34,
        "cgst_amount": 2797.77,
        "sgst_amount": 2797.77,
        "grand_total": 36881.88,
        "line_item_count": 3,
    }
    pass2a_vals = {"subtotal": 31086.34, "cgst_amount": 2797.77, "sgst_amount": 2797.77, "grand_total": 36681.88}
    pass2b_bad = {"subtotal": 31086.34, "cgst_amount": 2797.77, "sgst_amount": 2797.77, "grand_total": 39999.99}

    mock = _TestOnlyMockBackend(
        {
            "pass1_abstain": GenerationResult("{}", pass1_vals, {}, _high_conf(fields), 100.0, "test_mock", "test"),
            "pass2a_reread": GenerationResult("{}", pass2a_vals, {}, _high_conf(list(pass2a_vals)), 40.0, "test_mock", "test"),
            "pass2b_enhanced": GenerationResult("{}", pass2b_bad, {}, _high_conf(list(pass2b_bad)), 40.0, "test_mock", "test"),
        }
    )
    # Even on a skewed (degraded) scan, pass2a resolved the hard invariant so pass2b is NOT invoked and cannot corrupt it
    skewed_img = _crisp_img().rotate(5.0, expand=False, fillcolor=(255, 255, 255))
    ctrl = ConformalRiskController(thresholds={"0.01": 0.25}, n_cal=250)
    pipe = PatramShieldPipeline(backend=mock, config=ABLATION_PRESETS["full_patram_shield"], conformal_controller=ctrl)
    res = pipe.audit_document(skewed_img, DocumentType.GST_INVOICE, doc_id="gst_06_clean")

    by_field = {d.field: d for d in res.fields}
    assert by_field["grand_total"].value == 36681.88
    assert by_field["grand_total"].status == FieldStatus.SELF_CORRECTED
    assert "pass2b_enhanced" not in mock.calls
    assert res.timings.gpu_calls == 2


def test_select_suspect_fields_skips_clean_strong_invariant_field():
    s_gstin = "29ABCDE1234F1Z" + compute_gstin_checksum("29ABCDE1234F1Z")
    b_gstin = "29PQRST5678G1Z" + compute_gstin_checksum("29PQRST5678G1Z")
    fields = [
        "invoice_number", "invoice_date", "due_date", "seller_gstin", "buyer_gstin",
        "subtotal", "cgst_amount", "sgst_amount", "grand_total", "line_item_count",
    ]
    vals = {
        "invoice_number": "INV-2026-00001",
        "invoice_date": "2026-10-01",
        "due_date": "2026-10-31",
        "seller_gstin": s_gstin,
        "buyer_gstin": b_gstin,
        "subtotal": 10000.0,
        "cgst_amount": 900.0,
        "sgst_amount": 900.0,
        "grand_total": 11800.0,
        "line_item_count": 2,
    }
    # seller_gstin has low token prob BUT already passed seller_gstin_mod36 cleanly -> must NOT trigger escalation!
    confs = _high_conf(
        fields,
        {"seller_gstin": TokenConfidence(min_token_prob=0.55, geo_mean_prob=0.88, mean_entropy=0.4, min_top1_top2_margin=0.20, num_tokens=8)},
    )
    mock = _TestOnlyMockBackend(
        {"pass1_abstain": GenerationResult("{}", vals, {}, confs, 100.0, "test_mock", "test")}
    )
    ctrl = ConformalRiskController(thresholds={"0.01": 0.25}, n_cal=250)
    pipe = PatramShieldPipeline(backend=mock, config=ABLATION_PRESETS["full_patram_shield"], conformal_controller=ctrl)
    res = pipe.audit_document(_crisp_img(), DocumentType.GST_INVOICE, doc_id="gst_mod36_skip")
    assert res.timings.gpu_calls == 1
    by_field = {d.field: d for d in res.fields}
    assert by_field["seller_gstin"].escalation.triggered is False
    assert by_field["seller_gstin"].status == FieldStatus.AUTO_ACCEPT


def test_unresolvable_tampered_document_flags_review_instead_of_silent_error():
    fields = ["consumer_number", "consumer_name", "bill_date", "due_date", "previous_reading", "present_reading", "units_consumed", "amount_payable"]
    # Meter math genuinely broken on the document itself: 12500 - 12000 = 500 != 620
    vals = {
        "consumer_number": "CA-12345678",
        "consumer_name": "Aarav Deshmukh",
        "bill_date": "2026-07-01",
        "due_date": "2026-07-20",
        "previous_reading": 12000.0,
        "present_reading": 12500.0,
        "units_consumed": 620.0,
        "amount_payable": 4500.0,
    }
    confs = _high_conf(fields)
    mock = _TestOnlyMockBackend(
        {
            "pass1_abstain": GenerationResult("{}", vals, {}, confs, 100.0, "test_mock", "test"),
            "pass2a_reread": GenerationResult("{}", vals, {}, confs, 40.0, "test_mock", "test"),
            "pass2b_enhanced": GenerationResult("{}", vals, {}, confs, 40.0, "test_mock", "test"),
        }
    )
    pipe = PatramShieldPipeline(backend=mock, config=ABLATION_PRESETS["full_patram_shield"])
    res = pipe.audit_document(_crisp_img(), DocumentType.ELECTRICITY_BILL, doc_id="test_trap")
    by_field = {d.field: d for d in res.fields}
    assert by_field["units_consumed"].status == FieldStatus.FLAG_REVIEW
    assert by_field["consumer_name"].status == FieldStatus.AUTO_ACCEPT


def test_blank_page_rejected_by_layer0_with_zero_gpu_calls():
    mock = _TestOnlyMockBackend({})
    pipe = PatramShieldPipeline(backend=mock, config=PipelineConfig(enable_scan_gate=True))
    blank = Image.new("RGB", (900, 1100), (255, 255, 255))
    res = pipe.audit_document(blank, DocumentType.LAB_REPORT, doc_id="blank_01")
    assert res.timings.gpu_calls == 0
    assert all(d.status == FieldStatus.ABSTAINED for d in res.fields)
