#!/usr/bin/env python3
"""Reproducible Track 3 evaluation CLI for PatramShield on bharatgenai/Patram1.5-7B.

Example (GPU):
    python eval/run_benchmark.py \
        --model bharatgenai/Patram1.5-7B \
        --quantization nf4 \
        --suites synthetic cord docvqa \
        --output-dir results
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from patram_shield.benchmarks.public_loaders import PublicEvalSample, load_cord_v2_subset, load_docvqa_subset
from patram_shield.benchmarks.synthetic_gen import generate_patram_safe_india_90
from patram_shield.conformal import ConformalRiskController, compute_evaluation_metrics
from patram_shield.escalation import values_agree
from patram_shield.patram_backend import (
    GenerationResult,
    HuggingFacePatramBackend,
    PatramBackend,
    VLLMBackend,
    canonicalize_model_id,
    image_sha256,
)
from patram_shield.pipeline import PatramShieldPipeline
from patram_shield.schemas import ABLATION_PRESETS, DocumentType, FIELD_SPECS, FieldStatus, PipelineConfig


# Honest, transparent cloud on-demand GPU hourly pricing (USD/hr)
GPU_HOURLY_RATE_TABLE = {
    "H100": 2.99,
    "A100": 1.89,
    "L4": 0.75,
    "A10G": 0.75,
    "T4": 0.35,
    "DEFAULT": 1.50,
}


def resolve_gpu_hourly_usd(gpu_name: str) -> float:
    """Resolve transparent on-demand hourly USD rate from detected GPU name."""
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


def compute_measured_gpu_cost_per_1k(median_latency_s: float, gpu_name: str, gpu_count: int = 1) -> Tuple[float, float]:
    """Return (gpu_hourly_usd, cost_per_1k_pages_measured_gpu_usd) for the actual measured GPU."""
    hourly = round(resolve_gpu_hourly_usd(gpu_name) * max(1, int(gpu_count)), 2)
    hours_per_1k = (1000.0 * max(0.0, median_latency_s)) / 3600.0
    return hourly, round(hours_per_1k * hourly, 3)


class CachingBackendProxy(PatramBackend):
    """Wraps a real backend so identical (doc_id, pass_tag) calls are cached across ablations."""

    def __init__(self, inner: PatramBackend) -> None:
        self.inner = inner
        self.mode = inner.mode
        self.model_id = inner.model_id
        self.cache: Dict[str, GenerationResult] = {}

    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        key = f"{doc_id or image_sha256(image)}::{pass_tag}"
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


def _load_synthetic_samples(data_dir: Path) -> List[PublicEvalSample]:
    manifest_path = data_dir / "manifest.jsonl"
    if not manifest_path.exists():
        generate_patram_safe_india_90(data_dir)
    samples: List[PublicEvalSample] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            img = Image.open(data_dir / row["image_path"]).convert("RGB")
            samples.append(
                PublicEvalSample(
                    doc_id=row["doc_id"],
                    doc_type=DocumentType(row["doc_type"]),
                    image=img,
                    ground_truth=row["ground_truth"],
                    should_abstain_fields=row.get("should_abstain_fields", []),
                    conflict_fields=row.get("conflict_fields", []),
                    split=row["split"],
                    source_benchmark="PatramSafe-India-90",
                )
            )
    return samples


def _collect_field_records(
    samples: List[PublicEvalSample],
    pipe: PatramShieldPipeline,
) -> Tuple[List[Dict[str, Any]], List[float], int, int]:
    field_records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    escalated_docs = 0
    total_gpu_calls = 0

    for s in samples:
        res = pipe.audit_document(s.image, s.doc_type, doc_id=s.doc_id, question=s.question)
        latencies_ms.append(res.timings.total_ms)
        total_gpu_calls += res.timings.gpu_calls
        if any(fd.escalation.triggered for fd in res.fields):
            escalated_docs += 1

        spec_types = {sp.name: sp.field_type for sp in FIELD_SPECS[s.doc_type]}
        unreadable_set = set(s.should_abstain_fields)
        conflict_set = set(s.conflict_fields)
        for fd in res.fields:
            should_abs = fd.field in unreadable_set
            is_conflict = fd.field in conflict_set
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
                    "field": fd.field,
                    "status": fd.status.value,
                    "risk_score": fd.risk_score,
                    "is_correct": is_corr,
                    "should_abstain": should_abs,
                    "is_conflict": is_conflict,
                    "self_corrected": fd.status == FieldStatus.SELF_CORRECTED,
                }
            )
    return field_records, latencies_ms, escalated_docs, total_gpu_calls


def evaluate_suite(
    suite_name: str,
    samples: List[PublicEvalSample],
    backend: PatramBackend,
    ablation_names: List[str],
    target_alpha: float = 0.01,
    pretrained_controller: Optional[ConformalRiskController] = None,
    multi_alpha_values: Optional[List[float]] = None,
) -> Tuple[Dict[str, Any], Optional[ConformalRiskController]]:
    """Run calibration on `split=='cal'` and locked evaluation on `split=='test'` for all ablations."""
    proxy = CachingBackendProxy(backend)
    cal_samples = [s for s in samples if s.split == "cal"]
    test_samples = [s for s in samples if s.split == "test"]
    if not test_samples:
        test_samples = samples

    ablation_outputs: Dict[str, Any] = {}
    best_controller: Optional[ConformalRiskController] = pretrained_controller

    for ab_name in ablation_names:
        base_cfg = ABLATION_PRESETS[ab_name].model_copy(deep=True)
        base_cfg.target_ser_alpha = target_alpha

        # Step 1: Fit Split Conformal Risk Controller on cal split (or reuse calibrated controller)
        if base_cfg.enable_conformal_control and pretrained_controller is not None:
            controller = pretrained_controller
        else:
            controller = ConformalRiskController()
            if base_cfg.enable_conformal_control and cal_samples:
                cal_pipe = PatramShieldPipeline(backend=proxy, config=base_cfg, conformal_controller=controller)
                cal_risks: List[float] = []
                cal_errors: List[int] = []
                for s in cal_samples:
                    res = cal_pipe.audit_document(s.image, s.doc_type, doc_id=s.doc_id, question=s.question)
                    spec_types = {sp.name: sp.field_type for sp in FIELD_SPECS[s.doc_type]}
                    must_not_accept_set = set(s.should_abstain_fields) | set(s.conflict_fields)
                    for fd in res.fields:
                        must_not_accept = fd.field in must_not_accept_set
                        is_corr = _field_is_correct(
                            fd.value,
                            s.ground_truth.get(fd.field),
                            spec_types.get(fd.field, "str"),
                            must_not_accept,
                            s.acceptable_answers if fd.field == "answer" else None,
                        )
                        # Loss = 1 if accepting this field would be a silent error
                        cal_risks.append(fd.risk_score)
                        cal_errors.append(1 if ((not is_corr) or must_not_accept) else 0)
                controller.fit(cal_risks, cal_errors)
                if ab_name == "full_patram_shield":
                    best_controller = controller

        # Step 2: Locked evaluation on test split
        pipe = PatramShieldPipeline(backend=proxy, config=base_cfg, conformal_controller=controller)
        field_records, latencies_ms, escalated_docs, total_gpu_calls = _collect_field_records(test_samples, pipe)

        metrics = compute_evaluation_metrics(field_records)
        metrics["test_docs"] = len(test_samples)
        metrics["cal_docs"] = len(cal_samples) if pretrained_controller is None else 0
        metrics["cal_fields"] = controller.n_cal
        metrics["conformal_threshold_tau"] = controller.threshold_for_alpha(target_alpha)
        metrics["conformal_thresholds_all"] = controller.thresholds
        metrics["escalation_doc_rate"] = round(escalated_docs / max(1, len(test_samples)), 4)
        metrics["avg_gpu_calls_per_doc"] = round(total_gpu_calls / max(1, len(test_samples)), 3)
        metrics["median_latency_ms"] = round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0
        metrics["p95_latency_ms"] = (
            round(sorted(latencies_ms)[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))], 2)
            if latencies_ms
            else 0.0
        )
        ablation_outputs[ab_name] = metrics

    # Optional zero-extra-GPU multi-alpha Conformal SLA calibration evaluation on full_patram_shield
    multi_alpha_rows: List[Dict[str, Any]] = []
    if multi_alpha_values and best_controller is not None and "full_patram_shield" in ablation_names:
        for a in multi_alpha_values:
            cfg_a = ABLATION_PRESETS["full_patram_shield"].model_copy(deep=True)
            cfg_a.target_ser_alpha = a
            pipe_a = PatramShieldPipeline(backend=proxy, config=cfg_a, conformal_controller=best_controller)
            recs_a, _, _, _ = _collect_field_records(test_samples, pipe_a)
            m_a = compute_evaluation_metrics(recs_a)
            multi_alpha_rows.append(
                {
                    "target_alpha": a,
                    "conformal_threshold_tau": best_controller.threshold_for_alpha(a),
                    "empirical_ser": m_a["silent_error_rate"],
                    "selective_accuracy": m_a["selective_accuracy"],
                    "automation_rate": m_a["automation_rate"],
                    "silent_errors": m_a["silent_errors"],
                    "accepted_fields": m_a["accepted_fields"],
                    "total_fields": m_a["total_fields"],
                    "within_guarantee": bool(m_a["silent_error_rate"] <= a + 1e-9),
                }
            )

    suite_payload: Dict[str, Any] = {
        "suite": suite_name,
        "target_ser_alpha": target_alpha,
        "ablations": ablation_outputs,
        "_raw_cache": proxy.cache,
    }
    if multi_alpha_rows:
        suite_payload["multi_alpha_calibration"] = multi_alpha_rows

    return suite_payload, best_controller


def benchmark_quantizations(
    model_id: str,
    quant_modes: List[str],
    samples: List[PublicEvalSample],
    hf_token: Optional[str] = None,
    conformal_controller: Optional[ConformalRiskController] = None,
) -> List[Dict[str, Any]]:
    """Measure real GPU latency, throughput, peak VRAM, honest measured-GPU cost/1k pages, and SER across quantizations."""
    import gc
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    rows: List[Dict[str, Any]] = []

    for qmode in quant_modes:
        print(f"\n[Quantization Benchmark] Loading {model_id} in {qmode} on {gpu_count}x {gpu_name}...", flush=True)
        backend = None
        try:
            backend = HuggingFacePatramBackend(model_id=model_id, quantization=qmode, hf_token=hf_token)
            suite_res, _ = evaluate_suite(
                suite_name=f"quant_{qmode}",
                samples=samples,
                backend=backend,
                ablation_names=["baseline_vanilla", "full_patram_shield"],
                target_alpha=0.01,
                pretrained_controller=conformal_controller,
            )
            raw_vals = list(suite_res["_raw_cache"].values())
            latencies_s = [r.latency_ms / 1000.0 for r in raw_vals if r.latency_ms > 0]
            vrams = [r.peak_vram_gb for r in raw_vals if r.peak_vram_gb is not None]

            med_s = statistics.median(latencies_s) if latencies_s else 0.0
            p95_s = sorted(latencies_s)[min(len(latencies_s) - 1, int(0.95 * len(latencies_s)))] if latencies_s else 0.0
            pages_per_min = (60.0 / med_s) if med_s > 0 else 0.0
            gpu_hourly_usd, cost_per_1k_measured = compute_measured_gpu_cost_per_1k(
                med_s, gpu_name, gpu_count=max(1, gpu_count)
            )

            full_m = suite_res["ablations"]["full_patram_shield"]
            base_m = suite_res["ablations"]["baseline_vanilla"]

            rows.append(
                {
                    "quantization": qmode,
                    "gpu": f"{gpu_count}x {gpu_name}",
                    "gpu_hourly_usd": gpu_hourly_usd,
                    "peak_vram_gb": round(max(vrams), 2) if vrams else None,
                    "median_latency_s": round(med_s, 3),
                    "p95_latency_s": round(p95_s, 3),
                    "pages_per_min": round(pages_per_min, 2),
                    "cost_per_1k_pages_measured_gpu_usd": cost_per_1k_measured,
                    "baseline_ser": base_m["silent_error_rate"],
                    "patram_shield_ser": full_m["silent_error_rate"],
                    "patram_shield_automation_rate": full_m["automation_rate"],
                    "patram_shield_selective_acc": full_m["selective_accuracy"],
                }
            )
        except Exception as exc:
            print(f"[Quantization Benchmark] Skipping {qmode} due to runtime error: {exc!r}", flush=True)
        finally:
            if backend is not None:
                del backend
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return rows


def _export_replay_cache(
    raw_cache: Dict[str, GenerationResult],
    samples: List[PublicEvalSample],
    output_path: Path,
    model_id: str,
) -> None:
    """Save ALL recorded real GPU runs (all 90 PatramSafe-India-90 docs) for seamless offline Audit UI replay."""
    clean_model_id = canonicalize_model_id(model_id)
    valid_ids = {s.doc_id for s in samples}
    runs: Dict[str, Any] = {}
    for key, res in raw_cache.items():
        doc_id = key.split("::")[0]
        if not valid_ids or doc_id in valid_ids:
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
    output_path.write_text(
        json.dumps(
            {
                "model_id": clean_model_id,
                "num_docs": len({k.split("::")[0] for k in runs}),
                "num_cached_calls": len(runs),
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _print_markdown_summary(results: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("PATRAMSHIELD EVALUATION SUMMARY (REAL PATRAM 1.5 RUN)")
    print("=" * 78)
    for sname, sdata in results.get("suites", {}).items():
        print(f"\n### Suite: {sname} (target SER alpha={sdata['target_ser_alpha']})")
        print("| Ablation | SER | Selective Acc | Automation | Unreadable Abst. F1 | Error-Det. F1 | AURC | ECE | Avg GPU Calls |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ab_name, m in sdata["ablations"].items():
            print(
                f"| `{ab_name}` | {m['silent_error_rate']*100:.2f}% | {m['selective_accuracy']*100:.2f}% | "
                f"{m['automation_rate']*100:.1f}% | {m['abstention_f1']:.3f} | {m.get('error_detection_f1', 0.0):.3f} | "
                f"{m['aurc']:.4f} | {m['ece']:.4f} | {m['avg_gpu_calls_per_doc']:.2f} |"
            )
        if sdata.get("multi_alpha_calibration"):
            print("\n#### Multi-Alpha Conformal SLA Calibration")
            print("| Target alpha | Calibrated tau | Empirical SER | Selective Acc | Automation | Within Guarantee |")
            print("|---:|---:|---:|---:|---:|:---:|")
            for row in sdata["multi_alpha_calibration"]:
                print(
                    f"| {row['target_alpha']*100:.1f}% | {row['conformal_threshold_tau']:.4f} | "
                    f"{row['empirical_ser']*100:.2f}% | {row['selective_accuracy']*100:.2f}% | "
                    f"{row['automation_rate']*100:.1f}% | {'YES' if row['within_guarantee'] else 'NO'} |"
                )

    if results.get("quantization_benchmark"):
        print("\n### GPU Speed, Cost & Quantization Benchmark")
        print("| Quant | GPU | Rate ($/hr) | Peak VRAM (GB) | Median (s/pg) | Pages/min | Cost/1k (Measured GPU) | PatramShield SER | Automation |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for q in results["quantization_benchmark"]:
            print(
                f"| `{q['quantization']}` | {q['gpu']} | ${q['gpu_hourly_usd']:.2f} | {q['peak_vram_gb']} | "
                f"{q['median_latency_s']:.2f}s | {q['pages_per_min']:.1f} | ${q['cost_per_1k_pages_measured_gpu_usd']:.2f} | "
                f"{q['patram_shield_ser']*100:.2f}% | {q['patram_shield_automation_rate']*100:.1f}% |"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="bharatgenai/Patram1.5-7B", help="Hugging Face model id or local path")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--vllm-url", default="http://localhost:8000/v1")
    ap.add_argument("--quantization", default="bf16", choices=["bf16", "fp16", "int8", "nf4"])
    ap.add_argument(
        "--compare-quantizations",
        default="",
        help="Optional comma-separated quantization modes to benchmark on an 18-doc held-out subset, e.g. bf16,int8,nf4",
    )
    ap.add_argument("--suites", nargs="+", default=["synthetic", "cord", "docvqa"], choices=["synthetic", "cord", "docvqa"])
    ap.add_argument("--synthetic-dir", type=Path, default=ROOT / "data" / "patram_safe_india_90")
    ap.add_argument("--cord-limit", type=int, default=120)
    ap.add_argument("--docvqa-limit", type=int, default=60)
    ap.add_argument("--unanswerable-count", type=int, default=20)
    ap.add_argument("--target-alpha", type=float, default=0.01)
    ap.add_argument("--save-raw-cache", action="store_true", help="Also save raw pass1/pass2 caches per suite under output-dir/raw_pass1_cache")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = {"platform": platform.platform(), "python": platform.python_version()}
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

    ablation_order = list(ABLATION_PRESETS.keys())
    all_results: Dict[str, Any] = {
        "model_id": display_model_id,
        "quantization": args.quantization,
        "backend": args.backend,
        "hardware": gpu_info,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": {},
        "quantization_benchmark": [],
    }

    out_file = args.output_dir / "gpu_eval_results.json"
    cal_ctrl: Optional[ConformalRiskController] = None

    synthetic_samples: List[PublicEvalSample] = []
    if "synthetic" in args.suites:
        synthetic_samples = _load_synthetic_samples(args.synthetic_dir)
        res_syn, cal_ctrl = evaluate_suite(
            "PatramSafe-India-90",
            synthetic_samples,
            backend,
            ablation_order,
            target_alpha=args.target_alpha,
            multi_alpha_values=[0.005, 0.01, 0.02, 0.05],
        )
        raw_cache = res_syn.pop("_raw_cache")
        all_results["suites"]["PatramSafe-India-90"] = res_syn
        if cal_ctrl is not None:
            cal_ctrl.save(args.output_dir / "conformal_calibration.json")
        # Export ALL 90 PatramSafe-India-90 docs for 100% seamless Audit Workbench UI replay
        _export_replay_cache(raw_cache, synthetic_samples, args.output_dir / "cached_gpu_runs.json", display_model_id)
        if args.save_raw_cache:
            _export_replay_cache(
                raw_cache, synthetic_samples, args.output_dir / "raw_pass1_cache" / "synthetic_raw.json", display_model_id
            )
        out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"[Checkpoint] Saved PatramSafe-India-90 results to {out_file} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if "cord" in args.suites:
        cord_samples = load_cord_v2_subset(limit=args.cord_limit, cal_fraction=0.4)
        res_cord, _ = evaluate_suite("CORD-v2", cord_samples, backend, ablation_order, target_alpha=args.target_alpha)
        raw_cord = res_cord.pop("_raw_cache", None)
        if args.save_raw_cache and raw_cord is not None:
            _export_replay_cache(
                raw_cord, cord_samples, args.output_dir / "raw_pass1_cache" / "cord_raw.json", display_model_id
            )
        all_results["suites"]["CORD-v2"] = res_cord
        out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"[Checkpoint] Saved CORD-v2 results to {out_file} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if "docvqa" in args.suites:
        docvqa_samples = load_docvqa_subset(limit=args.docvqa_limit, unanswerable_count=args.unanswerable_count)
        res_vqa, _ = evaluate_suite(
            "DocVQA+Unanswerable", docvqa_samples, backend, ablation_order, target_alpha=args.target_alpha
        )
        raw_vqa = res_vqa.pop("_raw_cache", None)
        if args.save_raw_cache and raw_vqa is not None:
            _export_replay_cache(
                raw_vqa, docvqa_samples, args.output_dir / "raw_pass1_cache" / "docvqa_raw.json", display_model_id
            )
        all_results["suites"]["DocVQA+Unanswerable"] = res_vqa
        out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    if args.compare_quantizations and args.backend == "hf":
        modes = [m.strip() for m in args.compare_quantizations.split(",") if m.strip()]
        if not synthetic_samples:
            synthetic_samples = _load_synthetic_samples(args.synthetic_dir)
        # 18-doc strictly held-out test slice (6 per domain) using the 250-field calibrated PatramSafe-India-90 controller
        if cal_ctrl is None and (args.output_dir / "conformal_calibration.json").exists():
            cal_ctrl = ConformalRiskController.load(args.output_dir / "conformal_calibration.json")
        gst_test = [s for s in synthetic_samples if s.doc_type == DocumentType.GST_INVOICE and s.split == "test"][:6]
        elec_test = [s for s in synthetic_samples if s.doc_type == DocumentType.ELECTRICITY_BILL and s.split == "test"][:6]
        lab_test = [s for s in synthetic_samples if s.doc_type == DocumentType.LAB_REPORT and s.split == "test"][:6]
        q_subset = gst_test + elec_test + lab_test
        del backend
        all_results["quantization_benchmark"] = benchmark_quantizations(
            args.model, modes, q_subset, conformal_controller=cal_ctrl
        )

    all_results["wall_clock_sec"] = round(time.perf_counter() - t0, 2)
    out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    _print_markdown_summary(all_results)
    print(f"\nSaved full evaluation artifact to {out_file}")


if __name__ == "__main__":
    main()
