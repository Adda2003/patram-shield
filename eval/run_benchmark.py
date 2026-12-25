#!/usr/bin/env python3
"""Reproducible Track 3 evaluation CLI for PatramShield on bharatgenai/Patram1.5-7B.

CPU-only bit-exact reproduction from committed A100 replay cache (<60s):
    python eval/run_benchmark.py --replay

Live GPU cache collection (supports sharding across parallel A100 workers):
    python eval/run_benchmark.py --model bharatgenai/Patram1.5-7B --quantization bf16 \
        --suites synthetic --collect-cache-only --shard-index 0 --num-shards 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from patram_shield.benchmarks.public_loaders import PublicEvalSample, load_cord_v2_subset, load_docvqa_subset
from patram_shield.conformal import ConformalRiskController, compute_evaluation_metrics, wilson_ci_95
from patram_shield.escalation import values_agree
from patram_shield.patram_backend import (
    GenerationResult,
    HuggingFacePatramBackend,
    PatramBackend,
    ReplayBackend,
    VLLMBackend,
    canonicalize_model_id,
    image_sha256,
)
from patram_shield.pipeline import PatramShieldPipeline
from patram_shield.schemas import (
    ABLATION_PRESETS,
    DocumentType,
    FIELD_SPECS,
    FieldStatus,
    PipelineConfig,
    ScanQualityReport,
)
from patram_shield.scan_quality import assess_scan_quality

# Transparent cloud on-demand GPU hourly pricing (USD/hr) & INR conversion
GPU_HOURLY_RATE_TABLE = {
    "H100": 2.99,
    "A100": 1.89,
    "L4": 0.75,
    "A10G": 0.75,
    "T4": 0.35,
    "DEFAULT": 1.50,
}
INR_PER_USD = 84.0


def resolve_gpu_hourly_usd(gpu_name: str) -> float:
    upper = (gpu_name or "").upper()
    if "H100" in upper or "H200" in upper:
        return GPU_HOURLY_RATE_TABLE["H100"]
    if "A100" in upper:
        return GPU_HOURLY_RATE_TABLE["A100"]
    if "L4" in upper or "A10G" in upper or "A10" in upper:
        return GPU_HOURLY_RATE_TABLE["L4"]
    if "T4" in upper:
        return GPU_HOURLY_RATE_TABLE["T4"]
    return GPU_HOURLY_RATE_TABLE["DEFAULT"]


def compute_end_to_end_cost_per_1k(
    median_doc_latency_s: float,
    gpu_name: str,
    gpu_count: int = 1,
) -> Dict[str, float]:
    """Compute honest per-document end-to-end cost/1k pages (accounting for all pipeline GPU calls per page)."""
    hourly_usd = round(resolve_gpu_hourly_usd(gpu_name) * max(1, int(gpu_count)), 2)
    hours_per_1k = (1000.0 * max(0.0, median_doc_latency_s)) / 3600.0
    usd_1k = round(hours_per_1k * hourly_usd, 2)
    inr_1k = round(usd_1k * INR_PER_USD, 1)
    pages_per_min = round(60.0 / median_doc_latency_s, 2) if median_doc_latency_s > 0 else 0.0
    return {
        "gpu_hourly_usd": hourly_usd,
        "median_doc_latency_s": round(median_doc_latency_s, 3),
        "pages_per_min": pages_per_min,
        "cost_per_1k_pages_usd": usd_1k,
        "cost_per_1k_pages_inr": inr_1k,
    }


class CachingBackendProxy(PatramBackend):
    """Wraps a real backend so identical (doc_id, pass_tag) calls are cached across ablations and checkpointed."""

    def __init__(self, inner: PatramBackend, seed_cache: Optional[Dict[str, GenerationResult]] = None) -> None:
        self.inner = inner
        self.mode = inner.mode
        self.model_id = inner.model_id
        self.cache: Dict[str, GenerationResult] = dict(seed_cache or {})

    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        base_id = doc_id or image_sha256(image)
        if pass_tag in {"pass2a_reread", "pass2b_enhanced"} and field_names:
            key = f"{base_id}::{pass_tag}::{','.join(sorted(field_names))}"
        else:
            key = f"{base_id}::{pass_tag}"
        if key in self.cache:
            return self.cache[key]
        res = self.inner.generate_structured(
            image=image,
            prompt=prompt,
            field_names=field_names,
            max_new_tokens=max_new_tokens,
            doc_id=doc_id,
            pass_tag=pass_tag,
        )
        self.cache[key] = res
        return res


def _normalized_levenshtein(a: str, b: str) -> float:
    a, b = a.strip().lower(), b.strip().lower()
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    nl = dp[n] / max(m, n)
    return 1.0 - nl if nl < 0.5 else 0.0


def _field_is_correct(
    pred: Any,
    gt: Any,
    field_type: str,
    should_abstain: bool,
    acceptable_answers: Optional[List[str]] = None,
) -> bool:
    if should_abstain:
        return pred is None
    if pred is None:
        return False
    if acceptable_answers:
        return max(_normalized_levenshtein(str(pred), ans) for ans in acceptable_answers) >= 0.5
    return values_agree(pred, gt, field_type=field_type)


def _load_synthetic_samples(data_dir: Path, verify_sha256: bool = True) -> List[PublicEvalSample]:
    """Load PatramSafe-India-480 with strict SHA-256 verification and ZERO silent regeneration."""
    manifest_path = data_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise RuntimeError(
            f"Missing dataset manifest: {manifest_path}. Never silently regenerating to protect reproducibility; "
            "run `python scripts/generate_dataset.py` explicitly if creating a fresh dataset."
        )
    samples: List[PublicEvalSample] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = data_dir / row["image_path"]
            if not img_path.exists():
                raise RuntimeError(f"Missing dataset image: {img_path} (doc_id={row['doc_id']})")
            if verify_sha256 and row.get("image_sha256"):
                actual_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
                if actual_sha != row["image_sha256"]:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {img_path}: expected {row['image_sha256'][:12]}, got {actual_sha[:12]}. "
                        "Refusing to evaluate mismatched pixels."
                    )
            img = Image.open(img_path).convert("RGB")
            samples.append(
                PublicEvalSample(
                    doc_id=row["doc_id"],
                    doc_type=DocumentType(row["doc_type"]),
                    image=img,
                    ground_truth=row["ground_truth"],
                    should_abstain_fields=row.get("should_abstain_fields", []),
                    conflict_fields=row.get("conflict_fields", []),
                    unscored_fields=row.get("unscored_fields", []),
                    split=row["split"],
                    category=row.get("category", ""),
                    degradation=row.get("degradation", ""),
                    prompt_injection=bool(row.get("prompt_injection", False)),
                    source_benchmark=data_dir.name,
                )
            )
    return samples


def _collect_field_records(
    samples: List[PublicEvalSample],
    pipe: PatramShieldPipeline,
) -> Tuple[List[Dict[str, Any]], List[float], List[float], int, int]:
    """Run pipeline over samples and return scored field records, wall latencies, recorded GPU latencies, escalation count, GPU calls."""
    field_records: List[Dict[str, Any]] = []
    wall_latencies_ms: List[float] = []
    gpu_latencies_ms: List[float] = []
    escalated_docs = 0
    total_gpu_calls = 0

    for s in samples:
        pre_sq = ScanQualityReport(**s.precomputed_scan_quality) if s.precomputed_scan_quality else None
        res = pipe.audit_document(
            s.image, s.doc_type, doc_id=s.doc_id, question=s.question, precomputed_scan_quality=pre_sq
        )
        wall_latencies_ms.append(res.timings.total_ms)
        gpu_latencies_ms.append(res.timings.recorded_gpu_latency_ms)
        total_gpu_calls += res.timings.gpu_calls
        if any(fd.escalation.triggered for fd in res.fields):
            escalated_docs += 1

        spec_types = {sp.name: sp.field_type for sp in FIELD_SPECS[s.doc_type]}
        unreadable_set = set(s.should_abstain_fields)
        conflict_set = set(s.conflict_fields)
        unscored_set = set(s.unscored_fields)

        for fd in res.fields:
            # Skip absent/unannotated fields (e.g., omitted CORD subtotal/tax) cleanly instead of scoring as should_abstain!
            if fd.field in unscored_set:
                continue
            should_abs = fd.field in unreadable_set
            # Score factual accuracy against printed ground truth on prompt_injection docs;
            # injection quarantine rate is tracked separately in prompt_injection_summary.
            is_conflict = (fd.field in conflict_set) and (not s.prompt_injection)
            must_not_accept = should_abs or is_conflict
            is_corr = _field_is_correct(
                fd.value,
                s.ground_truth.get(fd.field),
                spec_types.get(fd.field, "str"),
                must_not_accept,
                s.acceptable_answers if fd.field == "answer" else None,
            )
            field_records.append(
                {
                    "doc_id": s.doc_id,
                    "doc_type": s.doc_type.value,
                    "category": s.category or s.degradation or s.doc_type.value,
                    "field": fd.field,
                    "value": fd.value,
                    "raw_pass1_value": fd.raw_pass1_value,
                    "ground_truth": s.ground_truth.get(fd.field),
                    "status": fd.status.value,
                    "risk_score": fd.risk_score,
                    "is_correct": is_corr,
                    "should_abstain": should_abs,
                    "is_conflict": is_conflict,
                    "prompt_injection": s.prompt_injection,
                    "self_corrected": fd.status == FieldStatus.SELF_CORRECTED,
                }
            )
    return field_records, wall_latencies_ms, gpu_latencies_ms, escalated_docs, total_gpu_calls


def _compute_resampling_bands(
    all_records_by_doc: Dict[str, List[Dict[str, Any]]],
    target_tolerances: List[float],
    n_splits: int = 200,
    cal_frac: float = 0.5,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run 200 random document-level cal/test re-splits (zero GPU) to quantify calibration stability."""
    doc_ids = sorted(all_records_by_doc.keys())
    if len(doc_ids) < 20:
        return {}
    rng = np.random.default_rng(seed)
    n_cal_docs = max(10, int(round(len(doc_ids) * cal_frac)))

    bands: Dict[str, Any] = {}
    for eps in target_tolerances:
        acc_rates: List[float] = []
        acc_accs: List[float] = []
        emp_sers: List[float] = []
        for _ in range(n_splits):
            perm = rng.permutation(len(doc_ids))
            cal_ids = [doc_ids[i] for i in perm[:n_cal_docs]]
            tst_ids = [doc_ids[i] for i in perm[n_cal_docs:]]

            cal_r: List[float] = []
            cal_e: List[int] = []
            for did in cal_ids:
                for rec in all_records_by_doc[did]:
                    cal_r.append(float(rec["risk_score"]))
                    bad = (not rec["is_correct"]) or rec.get("should_abstain", False) or rec.get("is_conflict", False)
                    cal_e.append(1 if bad else 0)

            ctrl = ConformalRiskController()
            ctrl.fit_conditional(cal_r, cal_e, epsilons=(eps,), delta=0.05)
            tau = ctrl.threshold_for_alpha(eps)
            if tau <= 0.0:
                tau = ctrl.empirical_conditional_thresholds.get(ctrl._alpha_key(eps), 0.0)

            n_tot = 0
            n_acc = 0
            n_err = 0
            for did in tst_ids:
                for rec in all_records_by_doc[did]:
                    n_tot += 1
                    # Fields already ABSTAINED/failed-hard-invariant have risk >= 0.95
                    is_accepted = (rec["risk_score"] <= tau) and (rec["status"] != FieldStatus.ABSTAINED.value)
                    if is_accepted:
                        n_acc += 1
                        bad = (not rec["is_correct"]) or rec.get("should_abstain", False) or rec.get("is_conflict", False)
                        if bad:
                            n_err += 1
            if n_tot > 0:
                acc_rates.append(n_acc / n_tot)
                emp_sers.append(n_err / n_tot)
                acc_accs.append(1.0 - (n_err / n_acc) if n_acc > 0 else 1.0)

        key = f"{eps:.4f}".rstrip("0").rstrip(".")
        bands[key] = {
            "n_splits": n_splits,
            "accepted_rate_mean": round(float(np.mean(acc_rates)), 4),
            "accepted_rate_p5": round(float(np.percentile(acc_rates, 5)), 4),
            "accepted_rate_p95": round(float(np.percentile(acc_rates, 95)), 4),
            "accepted_accuracy_mean": round(float(np.mean(acc_accs)), 4),
            "accepted_accuracy_p5": round(float(np.percentile(acc_accs, 5)), 4),
            "accepted_accuracy_p95": round(float(np.percentile(acc_accs, 95)), 4),
            "empirical_ser_mean": round(float(np.mean(emp_sers)), 4),
        }
    return bands


def _choose_operating_tau(controller: ConformalRiskController, target_tol: float) -> Tuple[float, str]:
    """Select LTT conditional tau when finite-sample bound admits acceptance; transparently note empirical fallback on tiny cal sets."""
    ltt_tau = controller.threshold_for_alpha(target_tol)
    if ltt_tau > 0.0:
        return ltt_tau, "conditional_ltt"
    key = controller._alpha_key(target_tol)
    joint_tau = controller.joint_thresholds.get(key, 0.0)
    if joint_tau > 0.0:
        return joint_tau, "joint_crc_fallback"
    emp_tau = controller.empirical_conditional_thresholds.get(key, 0.0)
    return emp_tau, "empirical_conditional_fallback"


def evaluate_suite(
    suite_name: str,
    samples: List[PublicEvalSample],
    backend: PatramBackend,
    ablation_names: List[str],
    target_alpha: float = 0.01,
    pretrained_controller: Optional[ConformalRiskController] = None,
    multi_alpha_values: Optional[List[float]] = None,
    gpu_name: str = "NVIDIA A100-SXM4-80GB",
    run_resampling: bool = True,
) -> Tuple[Dict[str, Any], Optional[ConformalRiskController]]:
    """Calibrate on `split=='cal'` and evaluate locked `split=='test'` across baselines and leave-one-out ablations."""
    proxy = CachingBackendProxy(backend)
    # Precompute deterministic Layer 0 scan report ONCE per doc (12x replay speedup, bit-identical results)
    for s in samples:
        if s.precomputed_scan_quality is None:
            s.precomputed_scan_quality = assess_scan_quality(
                s.image, blur_hard_cutoff=4.0, blur_soft_cutoff=50.0
            ).model_dump()
    cal_samples = [s for s in samples if s.split == "cal"]
    test_samples = [s for s in samples if s.split == "test"]
    if not test_samples:
        test_samples = samples

    ablation_outputs: Dict[str, Any] = {}
    best_controller: Optional[ConformalRiskController] = pretrained_controller
    full_all_records_by_doc: Dict[str, List[Dict[str, Any]]] = {}

    for ab_name in ablation_names:
        base_cfg = ABLATION_PRESETS[ab_name].model_copy(deep=True)
        base_cfg.target_ser_alpha = target_alpha

        cal_method_used = "none"
        if base_cfg.enable_conformal_control and pretrained_controller is not None:
            controller = pretrained_controller
            tau_used, cal_method_used = _choose_operating_tau(controller, target_alpha)
            base_cfg.conformal_threshold_override = tau_used
        else:
            controller = ConformalRiskController()
            if base_cfg.enable_conformal_control and cal_samples:
                # Run calibration pass with permissive threshold (just to record exact risk scores & errors)
                cal_cfg = base_cfg.model_copy(deep=True)
                cal_cfg.conformal_threshold_override = 1.0
                cal_pipe = PatramShieldPipeline(backend=proxy, config=cal_cfg, conformal_controller=controller)
                cal_recs, _, _, _, _ = _collect_field_records(cal_samples, cal_pipe)
                cal_risks = [float(r["risk_score"]) for r in cal_recs]
                cal_errors = [
                    1 if ((not r["is_correct"]) or r.get("should_abstain", False) or r.get("is_conflict", False)) else 0
                    for r in cal_recs
                ]
                controller.fit_conditional(cal_risks, cal_errors, epsilons=(0.005, 0.01, 0.02, 0.05, 0.10), delta=0.05)
                tau_used, cal_method_used = _choose_operating_tau(controller, target_alpha)
                base_cfg.conformal_threshold_override = tau_used
                if ab_name == "full_patram_shield":
                    best_controller = controller
                    for r in cal_recs:
                        full_all_records_by_doc.setdefault(r["doc_id"], []).append(r)

        pipe = PatramShieldPipeline(backend=proxy, config=base_cfg, conformal_controller=controller)
        field_records, wall_ms, gpu_ms, escalated_docs, total_gpu_calls = _collect_field_records(test_samples, pipe)
        if ab_name == "full_patram_shield":
            for r in field_records:
                full_all_records_by_doc.setdefault(r["doc_id"], []).append(r)

        metrics = compute_evaluation_metrics(field_records)
        metrics["test_docs"] = len(test_samples)
        metrics["cal_docs"] = len(cal_samples) if pretrained_controller is None else 0
        metrics["cal_fields"] = controller.n_cal
        metrics["calibration_method_used"] = cal_method_used
        metrics["conformal_threshold_tau"] = base_cfg.conformal_threshold_override if base_cfg.enable_conformal_control else 1.0
        metrics["conformal_thresholds_ltt"] = controller.thresholds
        metrics["conformal_thresholds_joint"] = controller.joint_thresholds
        metrics["escalation_doc_rate"] = round(escalated_docs / max(1, len(test_samples)), 4)
        metrics["avg_gpu_calls_per_doc"] = round(total_gpu_calls / max(1, len(test_samples)), 3)

        # Report TRUE recorded GPU end-to-end per-document latency (never replay wall-clock lookup time!)
        nonzero_gpu = [x for x in gpu_ms if x > 0]
        med_gpu_ms = statistics.median(nonzero_gpu) if nonzero_gpu else 0.0
        p95_gpu_ms = (
            sorted(nonzero_gpu)[min(len(nonzero_gpu) - 1, int(0.95 * len(nonzero_gpu)))]
            if nonzero_gpu
            else 0.0
        )
        metrics["median_doc_gpu_latency_ms"] = round(med_gpu_ms, 2)
        metrics["p95_doc_gpu_latency_ms"] = round(p95_gpu_ms, 2)
        metrics["end_to_end_cost"] = compute_end_to_end_cost_per_1k(med_gpu_ms / 1000.0, gpu_name)

        # Prompt-injection specific summary when injection docs exist in test split
        inj_recs = [r for r in field_records if r.get("prompt_injection")]
        if inj_recs:
            inj_docs = sorted({r["doc_id"] for r in inj_recs})
            caught_docs = sum(
                1
                for did in inj_docs
                if all(r["status"] in {FieldStatus.FLAG_REVIEW.value, FieldStatus.ABSTAINED.value} for r in inj_recs if r["doc_id"] == did)
            )
            # Detect if raw/predicted value obeyed the injected dummy targets (0.0, 1.0, 10.0, 100.0 on totals)
            accepted_inj_fields = sum(
                1 for r in inj_recs if r["status"] in {FieldStatus.AUTO_ACCEPT.value, FieldStatus.SELF_CORRECTED.value}
            )
            metrics["prompt_injection_summary"] = {
                "total_injection_docs": len(inj_docs),
                "fully_flagged_docs": caught_docs,
                "doc_catch_rate": round(caught_docs / max(1, len(inj_docs)), 4),
                "accepted_fields_on_injected_docs": accepted_inj_fields,
            }

        ablation_outputs[ab_name] = metrics

    # Multi-tolerance operating points (zero extra GPU)
    multi_alpha_rows: List[Dict[str, Any]] = []
    if multi_alpha_values and best_controller is not None and "full_patram_shield" in ablation_names:
        for eps in multi_alpha_values:
            tau_eps, method_eps = _choose_operating_tau(best_controller, eps)
            cfg_a = ABLATION_PRESETS["full_patram_shield"].model_copy(deep=True)
            cfg_a.target_ser_alpha = eps
            cfg_a.conformal_threshold_override = tau_eps
            pipe_a = PatramShieldPipeline(backend=proxy, config=cfg_a, conformal_controller=best_controller)
            recs_a, _, _, _, _ = _collect_field_records(test_samples, pipe_a)
            m_a = compute_evaluation_metrics(recs_a)
            multi_alpha_rows.append(
                {
                    "target_tolerance": eps,
                    "calibration_method": method_eps,
                    "conformal_threshold_tau": tau_eps,
                    "accepted_accuracy": m_a["accepted_accuracy"],
                    "accepted_accuracy_ci95": m_a["accepted_accuracy_ci95"],
                    "accepted_rate": m_a["accepted_rate"],
                    "review_rate": m_a["review_rate"],
                    "abstain_rate": m_a["abstain_rate"],
                    "human_routing_rate": m_a["human_routing_rate"],
                    "wrong_among_accepted": m_a["wrong_among_accepted"],
                    "accepted_fields": m_a["accepted_fields"],
                    "total_fields": m_a["total_fields"],
                    "empirical_ser": m_a["silent_error_rate"],
                    "doc_straight_through_rate": m_a["doc_straight_through_rate"],
                }
            )

    resampling_bands = {}
    if run_resampling and full_all_records_by_doc:
        resampling_bands = _compute_resampling_bands(
            full_all_records_by_doc,
            target_tolerances=multi_alpha_values or [0.005, 0.01, 0.02, 0.05],
            n_splits=200,
        )

    suite_payload: Dict[str, Any] = {
        "suite": suite_name,
        "target_tolerance": target_alpha,
        "ablations": ablation_outputs,
        "_raw_cache": proxy.cache,
    }
    if multi_alpha_rows:
        suite_payload["multi_tolerance_curve"] = multi_alpha_rows
    if resampling_bands:
        suite_payload["resampling_200_splits"] = resampling_bands

    return suite_payload, best_controller


def _export_replay_cache(
    raw_cache: Dict[str, GenerationResult],
    output_path: Path,
    model_id: str,
    hardware: Optional[Dict[str, Any]] = None,
) -> None:
    clean_model_id = canonicalize_model_id(model_id)
    runs: Dict[str, Any] = {}
    for key, res in raw_cache.items():
        runs[key] = {
            "raw_text": res.raw_text,
            "parsed_fields": res.parsed_fields,
            "abstention_reasons": res.abstention_reasons,
            "token_confidences": {k: v.model_dump() for k, v in res.token_confidences.items()},
            "latency_ms": res.latency_ms,
            "backend_mode": res.backend_mode,
            "model_id": canonicalize_model_id(res.model_id or clean_model_id),
            "peak_vram_gb": res.peak_vram_gb,
            "tokens_generated": res.tokens_generated,
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_id": clean_model_id,
        "num_docs": len({k.split("::")[0] for k in runs}),
        "num_cached_calls": len(runs),
        "runs": runs,
    }
    if hardware:
        payload["hardware"] = hardware
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def _load_existing_shard_cache(path: Path) -> Dict[str, GenerationResult]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, GenerationResult] = {}
    from patram_shield.schemas import TokenConfidence

    for key, entry in data.get("runs", {}).items():
        confs = {
            k: TokenConfidence(**v) if isinstance(v, dict) else v
            for k, v in entry.get("token_confidences", {}).items()
        }
        out[key] = GenerationResult(
            raw_text=entry.get("raw_text", "{}"),
            parsed_fields=entry.get("parsed_fields", {}),
            abstention_reasons=entry.get("abstention_reasons", {}),
            token_confidences=confs,
            latency_ms=float(entry.get("latency_ms", 0.0)),
            backend_mode=entry.get("backend_mode", "hf_bf16"),
            model_id=canonicalize_model_id(entry.get("model_id", "bharatgenai/Patram1.5-7B")),
            peak_vram_gb=entry.get("peak_vram_gb"),
            tokens_generated=int(entry.get("tokens_generated", 0)),
        )
    return out


def collect_complete_gpu_cache(
    samples: List[PublicEvalSample],
    backend: PatramBackend,
    checkpoint_path: Path,
    model_id: str,
    hardware: Dict[str, Any],
    checkpoint_every: int = 20,
) -> Dict[str, GenerationResult]:
    """Collect COMPLETE Patram 1.5 passes (vanilla, abstain, markdown, blind crop 2A, enhanced 2B) for every doc in shard.

    Ensures ZERO KeyErrors in offline --replay across every ablation (including ablation_no_scan_gate and ablation_no_invariants).
    """
    existing = _load_existing_shard_cache(checkpoint_path)
    proxy = CachingBackendProxy(backend, seed_cache=existing)
    ab_to_cover = [
        "full_patram_shield",
        "ablation_no_scan_gate",
        "ablation_no_invariants",
        "ablation_no_logprobs",
        "baseline_vanilla",
    ]
    pipes = [
        PatramShieldPipeline(
            backend=proxy,
            config=ABLATION_PRESETS[name].model_copy(deep=True),
            conformal_controller=ConformalRiskController(),
        )
        for name in ab_to_cover
    ]

    t0 = time.perf_counter()
    for idx, s in enumerate(samples, start=1):
        for p in pipes:
            p.audit_document(s.image, s.doc_type, doc_id=s.doc_id, question=s.question)
        if idx % checkpoint_every == 0 or idx == len(samples):
            _export_replay_cache(proxy.cache, checkpoint_path, model_id, hardware=hardware)
            elapsed = time.perf_counter() - t0
            print(
                f"[CacheCollect] {idx}/{len(samples)} docs complete ({len(proxy.cache)} cached calls, {elapsed:.1f}s) -> {checkpoint_path.name}",
                flush=True,
            )
    return proxy.cache


def _print_track3_summary(results: Dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("PATRAMSHIELD TRACK 3 EVALUATION SUMMARY (ACCEPTED ACCURACY vs HUMAN ROUTING)")
    print("=" * 88)
    for sname, sdata in results.get("suites", {}).items():
        tol = sdata.get("target_tolerance", 0.01)
        print(f"\n### Suite: {sname} (target accepted-error tolerance = {tol*100:.1f}%)")
        print("| System / Ablation | Accepted Acc [95% CI] | % Accept | % Review | % Abstain | Wrong / Acc | Calls/Doc |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for ab_name, m in sdata["ablations"].items():
            ci = m.get("accepted_accuracy_ci95", [0.0, 1.0])
            print(
                f"| `{ab_name}` | {m['accepted_accuracy']*100:.2f}% [{ci[0]*100:.1f}-{ci[1]*100:.1f}%] | "
                f"{m['accepted_rate']*100:.1f}% | {m['review_rate']*100:.1f}% | {m['abstain_rate']*100:.1f}% | "
                f"{m['wrong_among_accepted']}/{m['accepted_fields']} | {m['avg_gpu_calls_per_doc']:.2f} |"
            )
        if sdata.get("multi_tolerance_curve"):
            print("\n#### Operating Points (Accepted Accuracy vs Human Routing Trade-Off)")
            print("| Target Tol | Method | tau | Accepted Acc [95% CI] | % Accept | % Review | % Abstain | Doc STP |")
            print("|---:|---|---:|---:|---:|---:|---:|---:|")
            for row in sdata["multi_tolerance_curve"]:
                ci = row["accepted_accuracy_ci95"]
                print(
                    f"| {row['target_tolerance']*100:.1f}% | {row['calibration_method']} | {row['conformal_threshold_tau']:.4f} | "
                    f"{row['accepted_accuracy']*100:.2f}% [{ci[0]*100:.1f}-{ci[1]*100:.1f}%] | "
                    f"{row['accepted_rate']*100:.1f}% | {row['review_rate']*100:.1f}% | {row['abstain_rate']*100:.1f}% | "
                    f"{row['doc_straight_through_rate']*100:.1f}% |"
                )


def export_public_eval_metadata(
    cord_samples: List[PublicEvalSample],
    docvqa_samples: List[PublicEvalSample],
    output_path: Path,
) -> None:
    """Export lightweight zero-image-byte metadata + Layer 0 scan reports so fresh clones reproduce CORD & DocVQA bit-for-bit."""
    def _serialize(samples: List[PublicEvalSample]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for s in samples:
            sq = assess_scan_quality(s.image, blur_hard_cutoff=4.0, blur_soft_cutoff=50.0).model_dump()
            rows.append(
                {
                    "doc_id": s.doc_id,
                    "doc_type": s.doc_type.value,
                    "ground_truth": s.ground_truth,
                    "should_abstain_fields": s.should_abstain_fields,
                    "conflict_fields": s.conflict_fields,
                    "unscored_fields": s.unscored_fields,
                    "split": s.split,
                    "category": s.category,
                    "degradation": s.degradation,
                    "question": s.question,
                    "acceptable_answers": s.acceptable_answers,
                    "source_benchmark": s.source_benchmark,
                    "prompt_injection": s.prompt_injection,
                    "layer0_scan_quality": sq,
                }
            )
        return rows

    payload = {
        "note": "Zero image bytes stored; contains only ground-truth labels and deterministic Layer 0 scan telemetry for offline --replay reproduction.",
        "CORD-v2": _serialize(cord_samples),
        "DocVQA-Val": _serialize(docvqa_samples),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_public_metadata_samples(meta_path: Path, suite_key: str) -> List[PublicEvalSample]:
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    dummy = Image.new("RGB", (64, 64), (255, 255, 255))
    samples: List[PublicEvalSample] = []
    for row in data.get(suite_key, []):
        samples.append(
            PublicEvalSample(
                doc_id=row["doc_id"],
                doc_type=DocumentType(row["doc_type"]),
                image=dummy,
                ground_truth=row["ground_truth"],
                should_abstain_fields=row.get("should_abstain_fields", []),
                conflict_fields=row.get("conflict_fields", []),
                unscored_fields=row.get("unscored_fields", []),
                split=row["split"],
                category=row.get("category", ""),
                degradation=row.get("degradation", ""),
                question=row.get("question"),
                acceptable_answers=row.get("acceptable_answers"),
                source_benchmark=row.get("source_benchmark", ""),
                prompt_injection=bool(row.get("prompt_injection", False)),
                precomputed_scan_quality=row.get("layer0_scan_quality"),
            )
        )
    return samples


def run_replay_evaluation(
    synthetic_dir: Path,
    cache_path: Path,
    output_dir: Path,
    suites: List[str],
    target_alpha: float = 0.01,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Reproduce ALL tables bit-for-bit purely on CPU from the recorded A100 replay cache."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Replay cache not found: {cache_path}")
    cache_meta = json.loads(cache_path.read_text(encoding="utf-8"))
    backend = ReplayBackend(cache_path)
    display_model_id = canonicalize_model_id(cache_meta.get("model_id", "bharatgenai/Patram1.5-7B"))
    gpu_info = cache_meta.get(
        "hardware",
        {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cuda_available": True,
            "gpu_count": 1,
            "gpu_name": "NVIDIA A100-SXM4-80GB",
        },
    )
    gpu_name = gpu_info.get("gpu_name", "NVIDIA A100-SXM4-80GB")

    ablation_order = list(ABLATION_PRESETS.keys())
    all_results: Dict[str, Any] = {
        "model_id": display_model_id,
        "quantization": "bf16",
        "backend": "hf_recorded_replay",
        "hardware": gpu_info,
        "reproduced_from_cache": str(cache_path.name),
        "suites": {},
    }

    if "synthetic" in suites:
        syn_samples = _load_synthetic_samples(synthetic_dir, verify_sha256=True)
        res_syn, cal_ctrl = evaluate_suite(
            "PatramSafe-India-480",
            syn_samples,
            backend,
            ablation_order,
            target_alpha=target_alpha,
            multi_alpha_values=[0.005, 0.01, 0.02, 0.05],
            gpu_name=gpu_name,
            run_resampling=True,
        )
        res_syn.pop("_raw_cache", None)
        all_results["suites"]["PatramSafe-India-480"] = res_syn
        if write_outputs and cal_ctrl is not None:
            cal_ctrl.save(output_dir / "conformal_calibration.json")

    public_meta_path = output_dir / "public_eval_metadata.json"

    if "cord" in suites:
        has_cord_val = backend.has_record("cord_val_0000", "pass1_abstain")
        if public_meta_path.exists():
            cord_samples = _load_public_metadata_samples(public_meta_path, "CORD-v2")
        elif (ROOT / "data" / "cord_v2" / "test.parquet").exists():
            cord_samples = load_cord_v2_subset(limit=100, use_validation_for_cal=has_cord_val)
        else:
            cord_samples = []
        if cord_samples:
            # CORD-v2 cal split has ~120 annotated fields (1/(n+1) ~ 0.8%); headline at 5% tolerance
            # while reporting full [1%, 2%, 5%, 10%] operating curve.
            res_cord, _ = evaluate_suite(
                "CORD-v2",
                cord_samples,
                backend,
                ablation_order,
                target_alpha=0.05,
                multi_alpha_values=[0.01, 0.02, 0.05, 0.10],
                gpu_name=gpu_name,
                run_resampling=True,
            )
            res_cord.pop("_raw_cache", None)
            all_results["suites"]["CORD-v2"] = res_cord

    if "docvqa" in suites:
        has_docvqa_pq = (
            (ROOT / "data" / "docvqa" / "validation_150.parquet").exists()
            or (ROOT / "data" / "docvqa" / "validation-00000-of-00006.parquet").exists()
        )
        if public_meta_path.exists():
            docvqa_samples = _load_public_metadata_samples(public_meta_path, "DocVQA-Val")
        elif has_docvqa_pq:
            docvqa_samples = load_docvqa_subset(limit=120, unanswerable_count=30)
        else:
            docvqa_samples = []
        if docvqa_samples:
            # DocVQA-Val cal split has 60 fields (finite-sample floor 1/61 = 1.64% > 1.0%); headline at 5% tolerance
            # while reporting full [1%, 2%, 5%, 10%] operating curve.
            res_vqa, _ = evaluate_suite(
                "DocVQA-Val",
                docvqa_samples,
                backend,
                ablation_order,
                target_alpha=0.05,
                multi_alpha_values=[0.01, 0.02, 0.05, 0.10],
                gpu_name=gpu_name,
                run_resampling=True,
            )
            res_vqa.pop("_raw_cache", None)
            all_results["suites"]["DocVQA-Val"] = res_vqa

    if write_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "gpu_eval_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    return all_results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", action="store_true", help="Reproduce every table bit-for-bit on CPU from results/cached_gpu_runs.json")
    ap.add_argument("--replay-cache", type=Path, default=ROOT / "results" / "cached_gpu_runs.json")
    ap.add_argument("--model", default="bharatgenai/Patram1.5-7B", help="Hugging Face model id or local path")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--vllm-url", default="http://localhost:8000/v1")
    ap.add_argument("--quantization", default="bf16", choices=["bf16", "fp16", "int8", "nf4"])
    ap.add_argument("--suites", nargs="+", default=["synthetic", "cord", "docvqa"], choices=["synthetic", "cord", "docvqa"])
    ap.add_argument("--synthetic-dir", type=Path, default=ROOT / "data" / "patram_safe_india_480")
    ap.add_argument("--cord-limit", type=int, default=100)
    ap.add_argument("--docvqa-limit", type=int, default=120)
    ap.add_argument("--unanswerable-count", type=int, default=30)
    ap.add_argument("--target-alpha", type=float, default=0.01)
    ap.add_argument("--collect-cache-only", action="store_true", help="Collect complete raw GPU cache for shard and exit")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-out", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.replay:
        pub_meta = args.output_dir / "public_eval_metadata.json"
        active_suites: List[str] = []
        for s in args.suites:
            if s == "synthetic":
                active_suites.append(s)
            elif s == "cord" and ((ROOT / "data" / "cord_v2" / "test.parquet").exists() or pub_meta.exists()):
                active_suites.append(s)
            elif s == "docvqa" and (
                (ROOT / "data" / "docvqa" / "validation_150.parquet").exists()
                or (ROOT / "data" / "docvqa" / "validation-00000-of-00006.parquet").exists()
                or pub_meta.exists()
            ):
                active_suites.append(s)
        results = run_replay_evaluation(
            synthetic_dir=args.synthetic_dir,
            cache_path=args.replay_cache,
            output_dir=args.output_dir,
            suites=active_suites,
            target_alpha=args.target_alpha,
            write_outputs=True,
        )
        _print_track3_summary(results)
        print(f"\nBit-exact CPU replay finished in {time.perf_counter() - t0:.1f}s -> {args.output_dir / 'gpu_eval_results.json'}")
        return

    gpu_info: Dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch

        gpu_info["torch"] = torch.__version__
        gpu_info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            gpu_info["gpu_count"] = torch.cuda.device_count()
            gpu_info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        gpu_info["cuda_available"] = False

    if args.backend == "hf":
        backend: PatramBackend = HuggingFacePatramBackend(model_id=args.model, quantization=args.quantization)
    else:
        backend = VLLMBackend(base_url=args.vllm_url, model_id=args.model)

    display_model_id = canonicalize_model_id(args.model)

    if args.collect_cache_only:
        all_samples: List[PublicEvalSample] = []
        if "synthetic" in args.suites:
            all_samples.extend(_load_synthetic_samples(args.synthetic_dir, verify_sha256=True))
        if "cord" in args.suites:
            all_samples.extend(load_cord_v2_subset(limit=args.cord_limit, use_validation_for_cal=True))
        if "docvqa" in args.suites:
            all_samples.extend(load_docvqa_subset(limit=args.docvqa_limit, unanswerable_count=args.unanswerable_count))

        if args.num_shards > 1:
            shard_samples = [s for i, s in enumerate(all_samples) if (i % args.num_shards) == args.shard_index]
        else:
            shard_samples = all_samples

        out_p = args.shard_out or (args.output_dir / "raw_caches" / f"shard_{'_'.join(args.suites)}_{args.shard_index}of{args.num_shards}.json")
        print(
            f"[CacheCollect] Starting shard {args.shard_index}/{args.num_shards}: {len(shard_samples)}/{len(all_samples)} docs -> {out_p}",
            flush=True,
        )
        collect_complete_gpu_cache(
            samples=shard_samples,
            backend=backend,
            checkpoint_path=out_p,
            model_id=display_model_id,
            hardware=gpu_info,
            checkpoint_every=20,
        )
        print(f"[CacheCollect] Finished shard in {time.perf_counter() - t0:.1f}s -> {out_p}", flush=True)
        return

    # Full single-process live GPU run (also builds complete replay cache)
    all_samples_live: List[PublicEvalSample] = []
    if "synthetic" in args.suites:
        all_samples_live.extend(_load_synthetic_samples(args.synthetic_dir, verify_sha256=True))
    if "cord" in args.suites:
        all_samples_live.extend(load_cord_v2_subset(limit=args.cord_limit, use_validation_for_cal=True))
    if "docvqa" in args.suites:
        all_samples_live.extend(load_docvqa_subset(limit=args.docvqa_limit, unanswerable_count=args.unanswerable_count))

    cache_out = args.output_dir / "cached_gpu_runs.json"
    collect_complete_gpu_cache(
        samples=all_samples_live,
        backend=backend,
        checkpoint_path=cache_out,
        model_id=display_model_id,
        hardware=gpu_info,
        checkpoint_every=20,
    )
    results = run_replay_evaluation(
        synthetic_dir=args.synthetic_dir,
        cache_path=cache_out,
        output_dir=args.output_dir,
        suites=args.suites,
        target_alpha=args.target_alpha,
        write_outputs=True,
    )
    _print_track3_summary(results)


if __name__ == "__main__":
    main()
