"""End-to-end 5-layer PatramShield verification pipeline with Track 3 statuses, blind cropped re-read, and Markdown cross-check."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from PIL import Image

from patram_shield.conformal import ConformalRiskController, compute_field_risk
from patram_shield.escalation import (
    run_adaptive_escalation,
    run_markdown_crosscheck,
    select_suspect_fields,
)
from patram_shield.patram_backend import (
    PatramBackend,
    ReplayBackend,
    build_extraction_prompt,
    canonicalize_model_id,
)
from patram_shield.scan_quality import assess_scan_quality
from patram_shield.schemas import (
    DocumentAuditResult,
    DocumentType,
    EscalationTrace,
    FIELD_SPECS,
    FieldDecision,
    FieldStatus,
    InvariantCheckResult,
    PipelineConfig,
    StageTimings,
    TokenConfidence,
    Track3Status,
    field_status_to_track3,
)
from patram_shield.verifiers import detect_prompt_injection, run_deterministic_verifiers


class PatramShieldPipeline:
    """Orchestrates Layers 0 -> 1 -> 2 -> 3 -> 4 for Track 3 accept / send_for_review / abstain decisions."""

    def __init__(
        self,
        backend: PatramBackend,
        config: Optional[PipelineConfig] = None,
        conformal_controller: Optional[ConformalRiskController] = None,
    ) -> None:
        self.backend = backend
        self.config = config or PipelineConfig()
        self.conformal = conformal_controller or ConformalRiskController()

    def audit_document(
        self,
        image: Image.Image,
        doc_type: DocumentType,
        doc_id: str = "doc",
        question: Optional[str] = None,
        alpha_override: Optional[float] = None,
        precomputed_scan_quality: Optional[ScanQualityReport] = None,
    ) -> DocumentAuditResult:
        t_start = time.perf_counter()
        cfg = self.config
        alpha = alpha_override if alpha_override is not None else cfg.target_ser_alpha
        tau = (
            cfg.conformal_threshold_override
            if cfg.conformal_threshold_override is not None
            else self.conformal.threshold_for_alpha(alpha)
        )

        specs = FIELD_SPECS.get(doc_type, [])
        field_names = [s.name for s in specs]
        field_types = {s.name: s.field_type for s in specs}

        timings = StageTimings()

        # ---------------- Layer 0: Pre-flight scan quality ----------------
        t0 = time.perf_counter()
        if precomputed_scan_quality is not None:
            scan_report = precomputed_scan_quality
        else:
            scan_report = assess_scan_quality(
                image,
                blur_hard_cutoff=cfg.blur_hard_cutoff,
                blur_soft_cutoff=cfg.blur_soft_cutoff,
                min_ink_density=cfg.min_ink_density,
                max_ink_density=cfg.max_ink_density,
            )
        timings.scan_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if cfg.enable_scan_gate and scan_report.is_unreadable:
            abstain_fields = field_names or ["document"]
            decisions = [
                FieldDecision(
                    field=f,
                    value=None,
                    raw_pass1_value=None,
                    status=FieldStatus.ABSTAINED,
                    track3_status=Track3Status.ABSTAIN,
                    risk_score=1.0,
                    confidence=TokenConfidence(
                        min_token_prob=0.0,
                        geo_mean_prob=0.0,
                        mean_entropy=0.0,
                        min_top1_top2_margin=0.0,
                        num_tokens=0,
                        source="fallback_uniform",
                    ),
                    invariants=[],
                    escalation=EscalationTrace(triggered=False, outcome="not_needed"),
                    reason="Layer 0 scan gate rejected unreadable scan: " + "; ".join(scan_report.issues),
                )
                for f in abstain_fields
            ]
            timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return DocumentAuditResult(
                doc_id=doc_id,
                doc_type=doc_type,
                backend_mode=self.backend.mode,
                model_id=canonicalize_model_id(self.backend.model_id),
                target_ser_alpha=alpha,
                conformal_threshold=tau,
                scan_quality=scan_report,
                fields=decisions,
                invariants=[],
                raw_pass1_text="",
                summary=self._summarize(decisions),
                timings=timings,
            )

        # ---------------- Layer 1: Patram 1.5 Pass 1 + Token Logprobs ----------------
        t1 = time.perf_counter()
        prompt = build_extraction_prompt(
            doc_type, use_abstention=cfg.enable_abstention_prompt, question=question
        )
        pass1 = self.backend.generate_structured(
            image=image,
            prompt=prompt,
            field_names=field_names,
            max_new_tokens=512,
            doc_id=doc_id,
            pass_tag="pass1_abstain" if cfg.enable_abstention_prompt else "pass1_vanilla",
        )
        timings.pass1_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        timings.recorded_gpu_latency_ms = round(timings.recorded_gpu_latency_ms + float(pass1.latency_ms), 2)
        timings.gpu_calls += 1

        # In AUTO mode, dynamically populate field_names from Patram's extracted keys
        if doc_type == DocumentType.AUTO:
            field_names = list(pass1.parsed_fields.keys()) or list(pass1.abstention_reasons.keys()) or ["extracted_text"]
            for fn in field_names:
                val = pass1.parsed_fields.get(fn)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    field_types[fn] = "float"
                else:
                    field_types[fn] = "str"

        pass1_values = {f: pass1.parsed_fields.get(f) for f in field_names}
        working_values = dict(pass1_values)
        working_confs = dict(pass1.token_confidences)

        # ---------------- Layer 2: Deterministic Invariants + Optional Markdown Cross-Check ----------------
        t2 = time.perf_counter()
        invariants: List[InvariantCheckResult] = (
            run_deterministic_verifiers(doc_type, working_values) if cfg.enable_invariants else []
        )

        # Quick raw-output injection check (0 GPU cost)
        if cfg.enable_injection_guard:
            raw_inj = detect_prompt_injection([pass1.raw_text], field_names)
            if raw_inj is not None:
                invariants.append(raw_inj)

        markdown_text = ""
        markdown_values: Dict[str, Any] = {}
        cross_prompt_agreement: Dict[str, Optional[bool]] = {}

        # Run Patram native Markdown parse for cross-prompt agreement, GST table verification, and injection detection
        want_markdown = (
            cfg.enable_cross_prompt_markdown
            and doc_type in (DocumentType.GST_INVOICE, DocumentType.ELECTRICITY_BILL, DocumentType.LAB_REPORT, DocumentType.AUTO)
        )
        # In replay mode, only invoke Markdown pass if present in cache (backward compatible with partial caches & mocks)
        if want_markdown and isinstance(self.backend, ReplayBackend):
            if not self.backend.has_record(doc_id, "pass2_markdown"):
                want_markdown = False
        if want_markdown and getattr(self.backend, "mode", "") == "test_mock":
            resp_map = getattr(self.backend, "responses_by_pass", None)
            if isinstance(resp_map, dict) and "pass2_markdown" not in resp_map:
                want_markdown = False

        if want_markdown:
            (
                markdown_text,
                markdown_values,
                cross_prompt_agreement,
                md_invs,
                md_lat_ms,
                md_calls,
            ) = run_markdown_crosscheck(
                backend=self.backend,
                image=image,
                doc_type=doc_type,
                field_names=field_names,
                field_types=field_types,
                pass1_values=working_values,
                doc_id=doc_id,
                enable_injection_guard=cfg.enable_injection_guard,
                enable_table_check=cfg.enable_invariants,
            )
            # Avoid duplicate prompt_injection_detected entries
            existing_rules = {i.rule_id for i in invariants}
            for mi in md_invs:
                if mi.rule_id == "prompt_injection_detected" and mi.rule_id in existing_rules:
                    continue
                invariants.append(mi)
            timings.recorded_gpu_latency_ms = round(timings.recorded_gpu_latency_ms + md_lat_ms, 2)
            timings.gpu_calls += md_calls

        timings.verify_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        # ---------------- Layer 3: Strictly Blind Cropped Re-Read & Perturbation ----------------
        t3 = time.perf_counter()
        escalation_traces: Dict[str, EscalationTrace] = {}
        has_injection = any(i.rule_id == "prompt_injection_detected" and not i.passed for i in invariants)
        if cfg.enable_adaptive_reread and not has_injection:
            suspect_reasons = select_suspect_fields(
                field_names=field_names,
                parsed_fields=working_values,
                abstention_reasons=pass1.abstention_reasons,
                token_confs=working_confs,
                invariants=invariants,
                config=cfg,
                cross_prompt_agreement=cross_prompt_agreement if cfg.enable_cross_prompt_markdown else None,
            )
            if suspect_reasons:
                (
                    working_values,
                    escalation_traces,
                    esc_confs,
                    invariants,
                    esc_lat_ms,
                    extra_calls,
                ) = run_adaptive_escalation(
                    backend=self.backend,
                    image=image,
                    doc_type=doc_type,
                    field_types=field_types,
                    pass1_values=working_values,
                    suspect_reasons=suspect_reasons,
                    invariants=invariants,
                    scan_report=scan_report,
                    doc_id=doc_id,
                    question=question,
                    markdown_values=markdown_values,
                    markdown_text=markdown_text,
                )
                working_confs.update(esc_confs)
                timings.recorded_gpu_latency_ms = round(timings.recorded_gpu_latency_ms + esc_lat_ms, 2)
                timings.gpu_calls += extra_calls
        timings.escalation_ms = round((time.perf_counter() - t3) * 1000.0, 2)

        # ---------------- Layer 4: Risk Control & Track 3 Routing ----------------
        t4 = time.perf_counter()
        decisions: List[FieldDecision] = []
        for f in field_names:
            val = working_values.get(f)
            raw_v1 = pass1_values.get(f)
            tc = working_confs.get(f, TokenConfidence(source="fallback_uniform"))
            f_invs = [inv for inv in invariants if f in inv.fields_involved]
            esc = escalation_traces.get(
                f,
                EscalationTrace(
                    triggered=False,
                    markdown_value=markdown_values.get(f),
                    prompt_injection_detected=has_injection,
                    outcome="not_needed",
                ),
            )
            cpa = cross_prompt_agreement.get(f)

            risk = compute_field_risk(
                confidence=tc,
                field_invariants=f_invs,
                scan_quality=scan_report,
                escalation=esc,
                enable_token_confidence=cfg.enable_token_confidence,
                enable_invariants=cfg.enable_invariants or cfg.enable_injection_guard,
                enable_scan_gate=cfg.enable_scan_gate,
                cross_prompt_agreed=cpa if cfg.enable_cross_prompt_markdown else None,
            )

            failed_err_invs = [i for i in f_invs if not i.passed and i.severity == "error"]
            inj_invs = [i for i in failed_err_invs if i.rule_id == "prompt_injection_detected"]

            if cfg.enable_injection_guard and inj_invs:
                status = FieldStatus.FLAG_REVIEW
                reason = inj_invs[0].message
                risk = max(risk, 0.98)
            elif val is None:
                status = FieldStatus.ABSTAINED
                reason = pass1.abstention_reasons.get(f) or (
                    "Blind re-read abstained on unreadable/conflicting field."
                    if esc.outcome == "abstained"
                    else "Patram 1.5 returned null/abstained."
                )
                risk = max(risk, 0.95)
            elif cfg.enable_invariants and failed_err_invs:
                status = FieldStatus.FLAG_REVIEW
                reason = "; ".join(i.message for i in failed_err_invs)
            elif esc.triggered and esc.outcome == "disagreed":
                status = FieldStatus.FLAG_REVIEW
                enh_part = f", Enhanced={esc.enhanced_value!r}" if esc.enhanced_value is not None else ""
                reason = f"Blind re-read disagreement (Pass1={raw_v1!r}, CropRead={esc.reread_value!r}{enh_part})."
            elif cfg.enable_conformal_control and risk > tau:
                status = FieldStatus.FLAG_REVIEW
                reason = f"Risk {risk:.3f} exceeds calibrated threshold tau={tau:.3f} (tolerance={alpha*100:.1f}%)."
            elif esc.triggered and esc.outcome == "self_corrected":
                status = FieldStatus.SELF_CORRECTED
                reason = f"Independently corrected from {raw_v1!r} -> {val!r} via blind cropped re-read + confirmation."
            else:
                status = FieldStatus.AUTO_ACCEPT
                reason = "Verified within calibrated risk threshold and all active checks passed."

            decisions.append(
                FieldDecision(
                    field=f,
                    value=val,
                    raw_pass1_value=raw_v1,
                    status=status,
                    track3_status=field_status_to_track3(status),
                    risk_score=risk,
                    confidence=tc,
                    invariants=f_invs,
                    escalation=esc,
                    cross_prompt_agreed=cpa,
                    reason=reason,
                )
            )

        timings.conformal_ms = round((time.perf_counter() - t4) * 1000.0, 2)
        timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return DocumentAuditResult(
            doc_id=doc_id,
            doc_type=doc_type,
            backend_mode=pass1.backend_mode,
            model_id=canonicalize_model_id(pass1.model_id),
            target_ser_alpha=alpha,
            conformal_threshold=tau,
            scan_quality=scan_report,
            fields=decisions,
            invariants=invariants,
            raw_pass1_text=pass1.raw_text,
            markdown_text=markdown_text,
            summary=self._summarize(decisions, prompt_injection_detected=has_injection),
            timings=timings,
        )

    @staticmethod
    def _summarize(decisions: List[FieldDecision], prompt_injection_detected: bool = False) -> Dict[str, Any]:
        counts = {s.value: 0 for s in FieldStatus}
        t3_counts = {s.value: 0 for s in Track3Status}
        for d in decisions:
            counts[d.status.value] += 1
            t3 = d.track3_status or field_status_to_track3(d.status)
            t3_counts[t3.value] += 1
        total = max(1, len(decisions))
        automated = t3_counts[Track3Status.ACCEPT.value]
        return {
            "total_fields": len(decisions),
            "counts": counts,
            "track3_counts": t3_counts,
            "automation_rate": round(automated / total, 4),
            "needs_human_review": (t3_counts[Track3Status.SEND_FOR_REVIEW.value] + t3_counts[Track3Status.ABSTAIN.value]) > 0,
            "prompt_injection_detected": prompt_injection_detected,
        }
