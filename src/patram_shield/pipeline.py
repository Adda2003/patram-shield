"""End-to-end 5-layer PatramShield verification pipeline with ablation controls."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from PIL import Image

from patram_shield.conformal import ConformalRiskController, compute_field_risk
from patram_shield.escalation import run_adaptive_escalation, select_suspect_fields
from patram_shield.patram_backend import PatramBackend, build_extraction_prompt, canonicalize_model_id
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
)
from patram_shield.verifiers import run_deterministic_verifiers


class PatramShieldPipeline:
    """Orchestrates Layers 0 -> 1 -> 2 -> 3 -> 4 for verifiable zero-silent-error extraction."""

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
    ) -> DocumentAuditResult:
        t_start = time.perf_counter()
        cfg = self.config
        alpha = alpha_override if alpha_override is not None else cfg.target_ser_alpha
        tau = (
            cfg.conformal_threshold_override
            if cfg.conformal_threshold_override is not None
            else self.conformal.threshold_for_alpha(alpha)
        )

        specs = FIELD_SPECS[doc_type]
        field_names = [s.name for s in specs]
        field_types = {s.name: s.field_type for s in specs}

        timings = StageTimings()

        # ---------------- Layer 0: Pre-flight scan quality ----------------
        t0 = time.perf_counter()
        scan_report = assess_scan_quality(
            image,
            blur_hard_cutoff=cfg.blur_hard_cutoff,
            blur_soft_cutoff=cfg.blur_soft_cutoff,
            min_ink_density=cfg.min_ink_density,
            max_ink_density=cfg.max_ink_density,
        )
        timings.scan_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if cfg.enable_scan_gate and scan_report.is_unreadable:
            decisions = [
                FieldDecision(
                    field=f,
                    value=None,
                    raw_pass1_value=None,
                    status=FieldStatus.ABSTAINED,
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
                for f in field_names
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
        timings.gpu_calls += 1

        pass1_values = {f: pass1.parsed_fields.get(f) for f in field_names}
        working_values = dict(pass1_values)
        working_confs = dict(pass1.token_confidences)

        # ---------------- Layer 2: Deterministic Invariant Verification ----------------
        t2 = time.perf_counter()
        invariants: List[InvariantCheckResult] = (
            run_deterministic_verifiers(doc_type, working_values) if cfg.enable_invariants else []
        )
        timings.verify_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        # ---------------- Layer 3: Adaptive OCR 3.0 Re-Read & Perturbation ----------------
        t3 = time.perf_counter()
        escalation_traces: Dict[str, EscalationTrace] = {}
        if cfg.enable_adaptive_reread:
            suspect_reasons = select_suspect_fields(
                field_names=field_names,
                parsed_fields=working_values,
                abstention_reasons=pass1.abstention_reasons,
                token_confs=working_confs,
                invariants=invariants,
                config=cfg,
            )
            if suspect_reasons:
                (
                    working_values,
                    escalation_traces,
                    esc_confs,
                    invariants,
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
                )
                working_confs.update(esc_confs)
                timings.gpu_calls += extra_calls
        timings.escalation_ms = round((time.perf_counter() - t3) * 1000.0, 2)

        # ---------------- Layer 4: Conformal Risk Control & Final Routing ----------------
        t4 = time.perf_counter()
        decisions: List[FieldDecision] = []
        for f in field_names:
            val = working_values.get(f)
            raw_v1 = pass1_values.get(f)
            tc = working_confs.get(f, TokenConfidence(source="fallback_uniform"))
            f_invs = [inv for inv in invariants if f in inv.fields_involved]
            esc = escalation_traces.get(f, EscalationTrace(triggered=False, outcome="not_needed"))

            risk = compute_field_risk(
                confidence=tc,
                field_invariants=f_invs,
                scan_quality=scan_report,
                escalation=esc,
                enable_token_confidence=cfg.enable_token_confidence,
                enable_invariants=cfg.enable_invariants,
                enable_scan_gate=cfg.enable_scan_gate,
            )

            failed_err_invs = [i for i in f_invs if not i.passed and i.severity == "error"]

            if val is None:
                status = FieldStatus.ABSTAINED
                reason = pass1.abstention_reasons.get(f) or (
                    "Escalation re-read abstained on unreadable/conflicting field."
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
                reason = f"Re-read disagreement (Pass1={raw_v1!r}, OCR3={esc.reread_value!r}{enh_part})."
            elif cfg.enable_conformal_control and risk > tau:
                status = FieldStatus.FLAG_REVIEW
                reason = f"Conformal risk {risk:.3f} exceeds alpha={alpha} threshold tau={tau:.3f}."
            elif esc.triggered and esc.outcome == "self_corrected":
                status = FieldStatus.SELF_CORRECTED
                reason = f"Self-corrected from {raw_v1!r} -> {val!r} via OCR 3.0 + invariant verification."
            else:
                status = FieldStatus.AUTO_ACCEPT
                reason = "Verified within conformal risk bound and all deterministic invariants passed."

            decisions.append(
                FieldDecision(
                    field=f,
                    value=val,
                    raw_pass1_value=raw_v1,
                    status=status,
                    risk_score=risk,
                    confidence=tc,
                    invariants=f_invs,
                    escalation=esc,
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
            summary=self._summarize(decisions),
            timings=timings,
        )

    @staticmethod
    def _summarize(decisions: List[FieldDecision]) -> Dict[str, Any]:
        counts = {s.value: 0 for s in FieldStatus}
        for d in decisions:
            counts[d.status.value] += 1
        total = max(1, len(decisions))
        automated = counts[FieldStatus.AUTO_ACCEPT.value] + counts[FieldStatus.SELF_CORRECTED.value]
        return {
            "total_fields": len(decisions),
            "counts": counts,
            "automation_rate": round(automated / total, 4),
            "needs_human_review": (counts[FieldStatus.FLAG_REVIEW.value] + counts[FieldStatus.ABSTAINED.value]) > 0,
        }
