"""Integration tests verifying PatramSafe-India-480 dataset integrity, SHA-256 manifest, and FastAPI v3 endpoints."""

import hashlib
import importlib.util
import io
import json
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from api.server import DATA_DIR, STATE, app
from patram_shield.conformal import ConformalRiskController
from patram_shield.patram_backend import ReplayBackend
from patram_shield.verifiers import compute_gstin_checksum


def test_synthetic_dataset_480_docs_balanced_and_sha256_valid():
    manifest_path = DATA_DIR / "manifest.jsonl"
    assert manifest_path.exists(), "Run scripts/generate_dataset.py first"

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 480

    by_type = Counter(r["doc_type"] for r in rows)
    by_split = Counter(r["split"] for r in rows)
    assert by_type == {"gst_invoice": 160, "electricity_bill": 160, "lab_report": 160}
    assert by_split == {"cal": 240, "test": 240}

    # Verify all 11 Track 3 categories are present and spot-check SHA-256 + field_bboxes
    cats = Counter(r["category"] for r in rows)
    for required_cat in (
        "clean", "blur", "skew", "photocopy", "phone_photo",
        "handwritten", "bilingual_hindi", "stamp_over_amount",
        "abstention", "conflict_trap", "prompt_injection",
    ):
        assert cats[required_cat] >= 30, f"Missing/underrepresented category: {required_cat}"

    for r in rows[:25]:
        img_path = DATA_DIR / r["image_path"]
        assert img_path.exists(), f"Missing image {img_path}"
        assert hashlib.sha256(img_path.read_bytes()).hexdigest() == r["image_sha256"]
        assert isinstance(r.get("field_bboxes"), dict) and len(r["field_bboxes"]) >= 7


def test_fastapi_v3_endpoints_smoke():
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "PatramShield" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["samples_available"] == 480

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()["samples"]
    assert len(samples) >= 18
    assert all("display_title" in s for s in samples)

    first_id = samples[0]["doc_id"]
    r_img = client.get(f"/api/samples/{first_id}/image")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] in {"image/jpeg", "image/png"}

    r_analyze = client.post("/api/analyze", data={"sample_id": first_id, "doc_type": samples[0]["doc_type"], "alpha": "0.01"})
    assert r_analyze.status_code == 200
    body = r_analyze.json()
    assert body["doc_id"] == first_id
    assert "scan_quality" in body
    assert "field_bboxes" in body
    assert "all_thresholds" in body

    # Verify custom upload in replay mode returns friendly Go Live card instead of null table
    buf = io.BytesIO()
    Image.new("RGB", (600, 800), (245, 245, 245)).save(buf, format="PNG")
    r_up = client.post(
        "/api/analyze",
        data={"doc_type": "auto", "alpha": "0.01"},
        files={"file": ("judge_doc.png", buf.getvalue(), "image/png")},
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    if STATE.backend_mode in {"replay_gpu_cache", "scan_and_verify_only"}:
        assert up_body.get("upload_needs_live_gpu") is True
        assert "colab_url" in up_body

    r_batch = client.get("/api/batch?alpha=0.01")
    assert r_batch.status_code == 200

    r_bench = client.get("/api/benchmarks")
    assert r_bench.status_code == 200
    assert r_bench.json()["status"] in {"pending_gpu_run", "ready"}


def test_fastapi_analyze_replay_behavior_and_end_to_end_cost(tmp_path):
    spec = importlib.util.spec_from_file_location("run_benchmark", Path(DATA_DIR).parents[1] / "eval" / "run_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    assert mod.resolve_gpu_hourly_usd("NVIDIA A100-SXM4-80GB") == 1.89
    cost_info = mod.compute_end_to_end_cost_per_1k(3.6, "NVIDIA A100-SXM4-80GB", gpu_count=1)
    assert cost_info["gpu_hourly_usd"] == 1.89
    assert abs(cost_info["cost_per_1k_pages_usd"] - 1.89) < 1e-6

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
            "gst_001_clean::pass1_abstain": {
                "raw_text": "{}",
                "parsed_fields": parsed_fields,
                "abstention_reasons": {},
                "token_confidences": token_confs,
                "latency_ms": 2450.0,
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
        STATE.conformal = ConformalRiskController(thresholds={"0.01": 0.20}, n_cal=2000)
        client = TestClient(app)
        resp = client.post("/api/analyze", data={"sample_id": "gst_001_clean", "doc_type": "gst_invoice", "alpha": "0.01"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend_mode"] == "replay_gpu_cache"
        assert body["model_id"] == "bharatgenai/Patram1.5-7B"
        assert body["timings"]["recorded_gpu_latency_ms"] == 2450.0
        assert body["summary"]["track3_counts"]["accept"] == 10
    finally:
        STATE.backend = old_backend
        STATE.backend_mode = old_mode
        STATE.conformal = old_conformal
