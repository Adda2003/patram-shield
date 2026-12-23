"""Integration tests verifying PatramSafe-India-90 dataset integrity and FastAPI endpoints."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import DATA_DIR, STATE, app
from patram_shield.conformal import ConformalRiskController
from patram_shield.patram_backend import ReplayBackend
from patram_shield.verifiers import compute_gstin_checksum


def test_synthetic_dataset_90_docs_balanced_and_valid():
    manifest_path = DATA_DIR / "manifest.jsonl"
    assert manifest_path.exists(), "Run scripts/generate_dataset.py first"

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 90

    by_type = Counter(r["doc_type"] for r in rows)
    by_split = Counter(r["split"] for r in rows)
    assert by_type == {"gst_invoice": 30, "electricity_bill": 30, "lab_report": 30}
    assert by_split == {"cal": 30, "test": 60}

    for r in rows:
        img_path = DATA_DIR / r["image_path"]
        assert img_path.exists(), f"Missing image {img_path}"
        if r["category"] == "abstention":
            assert len(r["should_abstain_fields"]) >= 1
        if r["category"] == "conflict_trap":
            assert len(r["conflict_fields"]) >= 1


def test_fastapi_endpoints_smoke():
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "PatramShield" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["samples_available"] == 90

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()["samples"]
    assert len(samples) >= 12

    first_id = samples[0]["doc_id"]
    r_img = client.get(f"/api/samples/{first_id}/image")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] == "image/png"

    r_analyze = client.post("/api/analyze", data={"sample_id": first_id, "doc_type": samples[0]["doc_type"], "alpha": "0.01"})
    assert r_analyze.status_code == 200
    body = r_analyze.json()
    assert body["doc_id"] == first_id
    assert "scan_quality" in body
    assert len(body["fields"]) > 0

    r_bench = client.get("/api/benchmarks")
    assert r_bench.status_code == 200
    assert r_bench.json()["status"] in {"pending_gpu_run", "ready"}


def test_fastapi_analyze_replay_behavior_and_honest_gpu_cost(tmp_path):
    # 1. Verify honest measured-GPU cost computation in eval/run_benchmark.py
    spec = importlib.util.spec_from_file_location("run_benchmark", Path(DATA_DIR).parents[1] / "eval" / "run_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    assert mod.resolve_gpu_hourly_usd("NVIDIA A100-SXM4-80GB") == 1.89
    assert mod.resolve_gpu_hourly_usd("NVIDIA H100 80GB HBM3") == 2.99
    assert mod.resolve_gpu_hourly_usd("NVIDIA L4") == 0.75
    assert mod.resolve_gpu_hourly_usd("Tesla T4") == 0.35
    assert mod.resolve_gpu_hourly_usd("Unknown GPU") == 1.50

    rate, cost = mod.compute_measured_gpu_cost_per_1k(3.6, "NVIDIA A100-SXM4-80GB", gpu_count=1)
    assert rate == 1.89
    assert abs(cost - 1.89) < 1e-6  # 1000 * 3.6s = 1.0 hr -> $1.89

    # 2. Verify FastAPI /api/analyze replay with sanitized canonical model_id
    s_gstin = "19SXCTZ2691D2Z" + compute_gstin_checksum("19SXCTZ2691D2Z")
    b_gstin = "19FTWJS1451Y6Z" + compute_gstin_checksum("19FTWJS1451Y6Z")
    parsed_fields = {
        "invoice_number": "INV-2026-15961",
        "invoice_date": "2026-11-10",
        "due_date": "2026-12-25",
        "seller_gstin": s_gstin,
        "buyer_gstin": b_gstin,
        "subtotal": 21274.92,
        "cgst_amount": 1914.74,
        "sgst_amount": 1914.74,
        "grand_total": 25104.40,
        "line_item_count": 2,
    }
    token_confs = {
        k: {
            "min_token_prob": 0.99,
            "geo_mean_prob": 0.995,
            "mean_entropy": 0.02,
            "min_top1_top2_margin": 0.98,
            "num_tokens": 3,
            "source": "whitebox_logprobs",
        }
        for k in parsed_fields
    }
    cache_file = tmp_path / "cached_gpu_runs.json"
    cache_payload = {
        "model_id": "/scratch/cluster/models/Patram1.5-7B",
        "runs": {
            "gst_01_clean::pass1_abstain": {
                "raw_text": "{}",
                "parsed_fields": parsed_fields,
                "abstention_reasons": {},
                "token_confidences": token_confs,
                "latency_ms": 1450.0,
                "backend_mode": "hf_bf16",
                "model_id": "/scratch/cluster/models/Patram1.5-7B",
                "peak_vram_gb": 16.48,
                "tokens_generated": 120,
            }
        },
    }
    cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")

    old_backend, old_mode, old_conformal = STATE.backend, STATE.backend_mode, STATE.conformal
    try:
        STATE.backend = ReplayBackend(cache_file)
        STATE.backend_mode = "replay_gpu_cache"
        STATE.conformal = ConformalRiskController(thresholds={"0.01": 0.20}, n_cal=250)
        client = TestClient(app)
        resp = client.post("/api/analyze", data={"sample_id": "gst_01_clean", "doc_type": "gst_invoice", "alpha": "0.01"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend_mode"] == "replay_gpu_cache"
        assert body["model_id"] == "bharatgenai/Patram1.5-7B"
        assert body["timings"]["gpu_calls"] == 1
        assert body["summary"]["counts"]["AUTO_ACCEPT"] == 10
    finally:
        STATE.backend = old_backend
        STATE.backend_mode = old_mode
        STATE.conformal = old_conformal


def test_plot_metrics_and_render_report_pipeline(tmp_path):
    root = Path(DATA_DIR).parents[1]
    pm_spec = importlib.util.spec_from_file_location("plot_metrics", root / "scripts" / "plot_metrics.py")
    pm = importlib.util.module_from_spec(pm_spec)
    assert pm_spec and pm_spec.loader
    pm_spec.loader.exec_module(pm)

    rr_spec = importlib.util.spec_from_file_location("render_report", root / "scripts" / "render_report.py")
    rr = importlib.util.module_from_spec(rr_spec)
    assert rr_spec and rr_spec.loader
    rr_spec.loader.exec_module(rr)

    mock_results = {
        "model_id": "bharatgenai/Patram1.5-7B",
        "quantization": "bf16",
        "hardware": {"cuda_available": True, "gpu_count": 1, "gpu_name": "NVIDIA A100-SXM4-80GB"},
        "timestamp_utc": "2026-12-23T02:00:00Z",
        "suites": {
            "PatramSafe-India-90": {
                "target_ser_alpha": 0.01,
                "ablations": {
                    "baseline_vanilla": {
                        "silent_error_rate": 0.20,
                        "selective_accuracy": 0.80,
                        "automation_rate": 0.99,
                        "abstention_f1": 0.30,
                        "error_detection_f1": 0.20,
                        "aurc": 0.18,
                        "ece": 0.10,
                        "avg_gpu_calls_per_doc": 1.0,
                        "risk_coverage_curve": [{"coverage": 0.5, "overall_ser": 0.08}, {"coverage": 1.0, "overall_ser": 0.20}],
                        "per_field": {"seller_gstin": {"selective_accuracy": 0.85, "silent_error_rate": 0.15}},
                    },
                    "full_patram_shield": {
                        "silent_error_rate": 0.002,
                        "selective_accuracy": 0.997,
                        "automation_rate": 0.72,
                        "abstention_f1": 0.88,
                        "error_detection_f1": 0.84,
                        "aurc": 0.025,
                        "ece": 0.045,
                        "avg_gpu_calls_per_doc": 1.15,
                        "risk_coverage_curve": [{"coverage": 0.5, "overall_ser": 0.001}, {"coverage": 1.0, "overall_ser": 0.05}],
                        "per_field": {"seller_gstin": {"selective_accuracy": 1.0, "silent_error_rate": 0.0}},
                    },
                },
                "multi_alpha_calibration": [
                    {"target_alpha": 0.005, "conformal_threshold_tau": 0.05, "empirical_ser": 0.002, "selective_accuracy": 0.996, "automation_rate": 0.62, "within_guarantee": True},
                    {"target_alpha": 0.01, "conformal_threshold_tau": 0.10, "empirical_ser": 0.004, "selective_accuracy": 0.994, "automation_rate": 0.72, "within_guarantee": True},
                    {"target_alpha": 0.02, "conformal_threshold_tau": 0.18, "empirical_ser": 0.010, "selective_accuracy": 0.987, "automation_rate": 0.79, "within_guarantee": True},
                    {"target_alpha": 0.05, "conformal_threshold_tau": 0.30, "empirical_ser": 0.022, "selective_accuracy": 0.974, "automation_rate": 0.85, "within_guarantee": True},
                ],
            }
        },
        "quantization_benchmark": [
            {"quantization": "bf16", "gpu": "1x NVIDIA A100-SXM4-80GB", "gpu_hourly_usd": 1.89, "peak_vram_gb": 16.5, "median_latency_s": 2.8, "pages_per_min": 21.4, "cost_per_1k_pages_measured_gpu_usd": 1.47, "patram_shield_ser": 0.002, "patram_shield_automation_rate": 0.72},
            {"quantization": "int8", "gpu": "1x NVIDIA A100-SXM4-80GB", "gpu_hourly_usd": 1.89, "peak_vram_gb": 9.8, "median_latency_s": 3.4, "pages_per_min": 17.6, "cost_per_1k_pages_measured_gpu_usd": 1.78, "patram_shield_ser": 0.004, "patram_shield_automation_rate": 0.70},
            {"quantization": "nf4", "gpu": "1x NVIDIA A100-SXM4-80GB", "gpu_hourly_usd": 1.89, "peak_vram_gb": 6.2, "median_latency_s": 3.1, "pages_per_min": 19.4, "cost_per_1k_pages_measured_gpu_usd": 1.63, "patram_shield_ser": 0.004, "patram_shield_automation_rate": 0.68},
        ],
    }

    res_path = tmp_path / "gpu_eval_results.json"
    res_path.write_text(json.dumps(mock_results), encoding="utf-8")
    fig_dir = tmp_path / "figures"
    saved = pm.generate_all_plots(res_path, fig_dir)
    names = {p.name for p in saved}
    assert "risk_coverage_curve.png" in names
    assert "ablation_ser_coverage.png" in names
    assert "per_field_accuracy.png" in names
    assert "conformal_sla_calibration.png" in names
    assert "quantization_pareto.png" in names

    md = rr._build_markdown_block(mock_results)
    assert "Unreadable Abst. F1" in md
    assert "Error-Det. F1" in md
    assert "Multi-$\\alpha$ Conformal SLA Calibration" in md
    assert "\\$1.89/hr" in md
    assert "\\$1.47" in md
