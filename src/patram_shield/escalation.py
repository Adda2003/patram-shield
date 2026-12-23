"""Layer 3: Adaptive OCR 3.0 targeted re-read and image-perturbation self-consistency escalation."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from patram_shield.patram_backend import PatramBackend, build_targeted_reread_prompt
from patram_shield.scan_quality import enhance_document_image
from patram_shield.schemas import (
    DocumentType,
    EscalationTrace,
    InvariantCheckResult,
    PipelineConfig,
    ScanQualityReport,
    TokenConfidence,
)
from patram_shield.verifiers import has_passed_strong_invariant_clean, run_deterministic_verifiers


def values_agree(a: Any, b: Any, field_type: str = "str") -> bool:
    """Compare two extracted field values with type-aware normalization."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False

    if field_type in {"float", "int"}:
        try:
            fa = float(re.sub(r"[₹$,\s]|INR|Rs\.?", "", str(a), flags=re.IGNORECASE))
            fb = float(re.sub(r"[₹$,\s]|INR|Rs\.?", "", str(b), flags=re.IGNORECASE))
            tol = 1e-3 if field_type == "int" else max(0.02, 0.001 * max(abs(fa), abs(fb), 1.0))
            return abs(fa - fb) <= tol
        except ValueError:
            pass

    sa = re.sub(r"\s+", " ", str(a).strip()).upper()
    sb = re.sub(r"\s+", " ", str(b).strip()).upper()
    return sa == sb


def _has_reasonable_confidence(tc: Optional[TokenConfidence], min_prob_floor: float = 0.50) -> bool:
    if tc is None or tc.source != "whitebox_logprobs":
        return True
    return tc.min_token_prob >= min_prob_floor


def select_suspect_fields(
    field_names: List[str],
    parsed_fields: Dict[str, Any],
    abstention_reasons: Dict[str, str],
    token_confs: Dict[str, TokenConfidence],
    invariants: List[InvariantCheckResult],
    config: PipelineConfig,
) -> Dict[str, List[str]]:
    """Identify only the subset of fields requiring Layer 3 adaptive escalation."""
    reasons_by_field: Dict[str, List[str]] = {}

    failed_invariants = [inv for inv in invariants if not inv.passed and inv.severity == "error"]
    for inv in failed_invariants:
        for f in inv.fields_involved:
            if f in field_names:
                reasons_by_field.setdefault(f, []).append(f"Invariant failed: {inv.rule_id}")

    for f in field_names:
        val = parsed_fields.get(f)
        if val is None or f in abstention_reasons:
            # Already abstained; only escalate if no explicit abstention reason was given
            if f not in abstention_reasons:
                reasons_by_field.setdefault(f, []).append("Null extraction without explicit abstention")
            continue

        # Skip low-confidence-only escalation if field already passed a strong hard invariant cleanly
        if has_passed_strong_invariant_clean(f, invariants):
            continue

        if config.enable_token_confidence:
            tc = token_confs.get(f)
            if tc and tc.source == "whitebox_logprobs":
                if tc.min_token_prob < config.escalation_confidence_cutoff:
                    reasons_by_field.setdefault(f, []).append(
                        f"Low min token prob ({tc.min_token_prob:.2f} < {config.escalation_confidence_cutoff:.2f})"
                    )
                if tc.min_top1_top2_margin < config.escalation_margin_cutoff:
                    reasons_by_field.setdefault(f, []).append(
                        f"Narrow top1-top2 margin ({tc.min_top1_top2_margin:.2f} < {config.escalation_margin_cutoff:.2f})"
                    )

    # Cap escalation fields to protect latency budget (prioritize invariant failures first)
    if len(reasons_by_field) > config.max_escalation_fields:
        ordered = sorted(
            reasons_by_field.items(),
            key=lambda kv: (
                0 if any("Invariant" in r for r in kv[1]) else 1,
                token_confs.get(kv[0], TokenConfidence()).min_token_prob,
            ),
        )
        reasons_by_field = dict(ordered[: config.max_escalation_fields])

    return reasons_by_field


def run_adaptive_escalation(
    backend: PatramBackend,
    image: Image.Image,
    doc_type: DocumentType,
    field_types: Dict[str, str],
    pass1_values: Dict[str, Any],
    suspect_reasons: Dict[str, List[str]],
    invariants: List[InvariantCheckResult],
    scan_report: ScanQualityReport,
    doc_id: str,
    question: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, EscalationTrace], Dict[str, TokenConfidence], List[InvariantCheckResult], int]:
    """Run Pass 2A (focused OCR 3.0) first; invoke Pass 2B (enhanced image) only on degraded scans when needed."""
    suspect_fields = list(suspect_reasons.keys())
    if not suspect_fields:
        return dict(pass1_values), {}, {}, invariants, 0

    failed_hints = [inv.message for inv in invariants if not inv.passed]
    prompt = build_targeted_reread_prompt(doc_type, suspect_fields, failed_hints, question=question)

    # Pass 2A: focused OCR 3.0 prompt on original image (1 GPU call)
    res_2a = backend.generate_structured(
        image=image,
        prompt=prompt,
        field_names=suspect_fields,
        max_new_tokens=256,
        doc_id=doc_id,
        pass_tag="pass2a_reread",
    )
    gpu_calls = 1

    # Re-run deterministic verifiers on Pass 2A candidate values
    candidate_2a = dict(pass1_values)
    for f in suspect_fields:
        v2a = res_2a.parsed_fields.get(f)
        if v2a is not None and f not in res_2a.abstention_reasons:
            candidate_2a[f] = v2a

    invs_2a = run_deterministic_verifiers(doc_type, candidate_2a)
    failed_err_before_fields = {
        fld
        for inv in invariants
        if not inv.passed and inv.severity == "error"
        for fld in inv.fields_involved
    }
    failed_err_2a_fields = {
        fld
        for inv in invs_2a
        if not inv.passed and inv.severity == "error"
        for fld in inv.fields_involved
    }

    def _pass2a_resolved_hard_invariant(field_name: str) -> bool:
        v2a = res_2a.parsed_fields.get(field_name)
        if v2a is None or field_name in res_2a.abstention_reasons:
            return False
        if field_name not in failed_err_before_fields or field_name in failed_err_2a_fields:
            return False
        field_invs_2a = [inv for inv in invs_2a if field_name in inv.fields_involved]
        if not field_invs_2a or any(not inv.passed for inv in field_invs_2a):
            return False
        return _has_reasonable_confidence(res_2a.token_confidences.get(field_name))

    resolved_2a_fields = {f for f in suspect_fields if _pass2a_resolved_hard_invariant(f)}
    any_hard_inv_resolved_by_2a = bool(resolved_2a_fields)

    # Decide whether Pass 2B (enhanced image) is genuinely needed
    scan_is_degraded = (
        scan_report.quality_score < 0.95
        or abs(scan_report.estimated_skew_deg) >= 2.0
        or scan_report.blur_score < 120.0
    )
    non_abstained_2a = [
        f
        for f in suspect_fields
        if res_2a.parsed_fields.get(f) is not None and f not in res_2a.abstention_reasons
    ]
    run_pass2b = scan_is_degraded and (not any_hard_inv_resolved_by_2a) and bool(non_abstained_2a)

    res_2b = None
    if run_pass2b:
        enhanced_img = enhance_document_image(image, scan_report)
        res_2b = backend.generate_structured(
            image=enhanced_img,
            prompt=prompt,
            field_names=suspect_fields,
            max_new_tokens=256,
            doc_id=doc_id,
            pass_tag="pass2b_enhanced",
        )
        gpu_calls += 1

    updated_values = dict(pass1_values)
    updated_confs: Dict[str, TokenConfidence] = {}
    traces: Dict[str, EscalationTrace] = {}

    if res_2b is None:
        # Pass 2A only path (crisp scan OR Pass 2A already resolved a hard invariant)
        for f in suspect_fields:
            v1 = pass1_values.get(f)
            v2a = res_2a.parsed_fields.get(f)
            ft = field_types.get(f, "str")
            abstained_2a = (v2a is None) or (f in res_2a.abstention_reasons)

            if abstained_2a:
                updated_values[f] = None
                traces[f] = EscalationTrace(
                    triggered=True,
                    trigger_reasons=suspect_reasons[f],
                    reread_value=None,
                    enhanced_value=None,
                    agreement_score=0.0,
                    outcome="abstained",
                )
                continue

            agree_1_2a = values_agree(v1, v2a, ft)
            if f in resolved_2a_fields:
                if agree_1_2a:
                    updated_values[f] = v1
                    outcome = "confirmed"
                    agreement = 1.0
                else:
                    updated_values[f] = v2a
                    outcome = "self_corrected"
                    agreement = 0.85
                tc_2a = res_2a.token_confidences.get(f)
                if tc_2a is not None and tc_2a.source == "whitebox_logprobs":
                    updated_confs[f] = tc_2a
            elif agree_1_2a:
                outcome = "confirmed"
                agreement = 1.0
                tc_2a = res_2a.token_confidences.get(f)
                if tc_2a is not None and tc_2a.source == "whitebox_logprobs":
                    updated_confs[f] = tc_2a
            elif (
                has_passed_strong_invariant_clean(f, invs_2a)
                and _has_reasonable_confidence(res_2a.token_confidences.get(f))
            ):
                updated_values[f] = v2a
                outcome = "self_corrected"
                agreement = 0.85
                tc_2a = res_2a.token_confidences.get(f)
                if tc_2a is not None and tc_2a.source == "whitebox_logprobs":
                    updated_confs[f] = tc_2a
            else:
                outcome = "disagreed"
                agreement = 0.0

            traces[f] = EscalationTrace(
                triggered=True,
                trigger_reasons=suspect_reasons[f],
                reread_value=v2a,
                enhanced_value=None,
                agreement_score=agreement,
                outcome=outcome,
            )

        final_invariants = run_deterministic_verifiers(doc_type, updated_values)
        return updated_values, traces, updated_confs, final_invariants, gpu_calls

    # Pass 2A + Pass 2B path (degraded scan where Pass 2A did not resolve a hard invariant)
    candidate_values = dict(pass1_values)
    for f in suspect_fields:
        v2a = res_2a.parsed_fields.get(f)
        v2b = res_2b.parsed_fields.get(f)
        ft = field_types.get(f, "str")
        if v2a is not None and v2b is not None and values_agree(v2a, v2b, ft):
            candidate_values[f] = v2a
        elif v2a is not None and has_passed_strong_invariant_clean(f, invs_2a):
            # Never let Pass 2B overwrite a Pass 2A value that passed a strong hard invariant
            candidate_values[f] = v2a

    invariants_before_fail = sum(1 for i in invariants if not i.passed and i.severity == "error")
    rechecked_invariants = run_deterministic_verifiers(doc_type, candidate_values)
    invariants_after_fail = sum(1 for i in rechecked_invariants if not i.passed and i.severity == "error")
    candidate_improves_invariants = invariants_after_fail < invariants_before_fail

    # Also test Pass 2B alone to detect whether Pass 2B would fail an invariant that Pass 2A passed
    candidate_2b = dict(pass1_values)
    for f in suspect_fields:
        v2b = res_2b.parsed_fields.get(f)
        if v2b is not None and f not in res_2b.abstention_reasons:
            candidate_2b[f] = v2b
    invs_2b = run_deterministic_verifiers(doc_type, candidate_2b)
    failed_err_2b_fields = {
        fld
        for inv in invs_2b
        if not inv.passed and inv.severity == "error"
        for fld in inv.fields_involved
    }

    for f in suspect_fields:
        v1 = pass1_values.get(f)
        v2a = res_2a.parsed_fields.get(f)
        v2b = res_2b.parsed_fields.get(f)
        ft = field_types.get(f, "str")
        abstained_2a = (v2a is None) or (f in res_2a.abstention_reasons)
        abstained_2b = (v2b is None) or (f in res_2b.abstention_reasons)

        # Protect a Pass 2A value that cleanly passed a strong hard invariant against a broken Pass 2B
        pass2a_protected = (
            not abstained_2a
            and has_passed_strong_invariant_clean(f, invs_2a)
            and (abstained_2b or f in failed_err_2b_fields or not values_agree(v2a, v2b, ft))
            and _has_reasonable_confidence(res_2a.token_confidences.get(f))
        )
        if pass2a_protected:
            agree_1_2a = values_agree(v1, v2a, ft)
            if agree_1_2a:
                updated_values[f] = v1
                outcome = "confirmed"
            else:
                updated_values[f] = v2a
                outcome = "self_corrected"
            tc_2a = res_2a.token_confidences.get(f)
            if tc_2a is not None and tc_2a.source == "whitebox_logprobs":
                updated_confs[f] = tc_2a
            traces[f] = EscalationTrace(
                triggered=True,
                trigger_reasons=suspect_reasons[f],
                reread_value=v2a,
                enhanced_value=v2b,
                agreement_score=0.67,
                outcome=outcome,
            )
            continue

        if abstained_2a or abstained_2b:
            updated_values[f] = None
            traces[f] = EscalationTrace(
                triggered=True,
                trigger_reasons=suspect_reasons[f],
                reread_value=v2a,
                enhanced_value=v2b,
                agreement_score=0.0,
                outcome="abstained",
            )
            continue

        agree_1_2a = values_agree(v1, v2a, ft)
        agree_1_2b = values_agree(v1, v2b, ft)
        agree_2a_2b = values_agree(v2a, v2b, ft)

        if agree_1_2a and agree_1_2b:
            agreement = 1.0
            outcome = "confirmed"
            if f in res_2a.token_confidences and res_2a.token_confidences[f].source == "whitebox_logprobs":
                updated_confs[f] = res_2a.token_confidences[f]
        elif agree_2a_2b and not agree_1_2a:
            agreement = 0.67
            field_still_failing = any(
                (not inv.passed and inv.severity == "error" and f in inv.fields_involved)
                for inv in rechecked_invariants
            )
            if not field_still_failing and (candidate_improves_invariants or invariants_after_fail == 0):
                updated_values[f] = v2a
                outcome = "self_corrected"
                if f in res_2a.token_confidences:
                    updated_confs[f] = res_2a.token_confidences[f]
            else:
                outcome = "disagreed"
        else:
            agreement = 0.33 if (agree_1_2a or agree_1_2b) else 0.0
            outcome = "disagreed"

        traces[f] = EscalationTrace(
            triggered=True,
            trigger_reasons=suspect_reasons[f],
            reread_value=v2a,
            enhanced_value=v2b,
            agreement_score=agreement,
            outcome=outcome,
        )

    final_invariants = run_deterministic_verifiers(doc_type, updated_values)
    return updated_values, traces, updated_confs, final_invariants, gpu_calls
