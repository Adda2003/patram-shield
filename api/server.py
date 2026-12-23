"""FastAPI backend for the PatramShield Zero-Silent-Error Audit Workbench."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from patram_shield.conformal import ConformalRiskController
from patram_shield.patram_backend import (
    HuggingFacePatramBackend,
    PatramBackend,
    ReplayBackend,
    VLLMBackend,
    canonicalize_model_id,
)
from patram_shield.pipeline import PatramShieldPipeline
from patram_shield.scan_quality import assess_scan_quality
from patram_shield.schemas import DocumentType, FIELD_SPECS, PipelineConfig
from patram_shield.verifiers import run_deterministic_verifiers

DATA_DIR = ROOT / "data" / "patram_safe_india_90"
RESULTS_DIR = ROOT / "results"
WEB_DIR = ROOT / "web"

app = FastAPI(
    title="PatramShield Audit Workbench",
    description="Track 3 Zero-Silent-Error Document Intelligence powered by BharatGen Patram 1.5 (7B)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class _AppState:
    def __init__(self) -> None:
        self.backend: Optional[PatramBackend] = None
        self.backend_mode: str = "scan_and_verify_only"
        self.model_id: str = canonicalize_model_id(os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B"))
        self.conformal: ConformalRiskController = ConformalRiskController()
        self.manifest: Dict[str, Dict[str, Any]] = {}
        self._init_resources()

    def _init_resources(self) -> None:
        manifest_path = DATA_DIR / "manifest.jsonl"
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    self.manifest[row["doc_id"]] = row

        cal_path = RESULTS_DIR / "conformal_calibration.json"
        if cal_path.exists():
            self.conformal = ConformalRiskController.load(cal_path)

        requested = os.environ.get("PATRAM_BACKEND", "auto").strip().lower()
        cache_path = RESULTS_DIR / "cached_gpu_runs.json"

        if requested == "hf":
            quant = os.environ.get("PATRAM_QUANT", "nf4")
            self.backend = HuggingFacePatramBackend(model_id=self.model_id, quantization=quant)
            self.backend_mode = f"hf_{quant}"
        elif requested == "vllm":
            vllm_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
            self.backend = VLLMBackend(base_url=vllm_url, model_id=self.model_id)
            self.backend_mode = "vllm"
        elif requested in {"replay", "auto"} and cache_path.exists():
            rb = ReplayBackend(cache_path)
            if rb.has_cache():
                self.backend = rb
                self.backend_mode = "replay_gpu_cache"
                self.model_id = rb.model_id
        else:
            self.backend = None
            self.backend_mode = "scan_and_verify_only"


STATE = _AppState()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "backend_mode": STATE.backend_mode,
        "model_id": STATE.model_id,
        "conformal_calibrated": STATE.conformal.is_calibrated,
        "conformal_n_cal": STATE.conformal.n_cal,
        "conformal_thresholds": STATE.conformal.thresholds,
        "samples_available": len(STATE.manifest),
        "gpu_results_available": (RESULTS_DIR / "gpu_eval_results.json").exists(),
    }


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    """Return a curated gallery of 24 safe synthetic samples across all domains and failure modes."""
    curated: List[Dict[str, Any]] = []
    # Prioritize gst_06_clean in the (gst_invoice, clean) bucket so live SELF_CORRECTED is in the dropdown
    priority_ids = ["gst_06_clean", "gst_02_clean"]
    ordered_items = [
        (did, STATE.manifest[did]) for did in priority_ids if did in STATE.manifest
    ] + [
        (did, row) for did, row in STATE.manifest.items() if did not in priority_ids
    ]
    seen_buckets: Dict[tuple, int] = {}
    for doc_id, row in ordered_items:
        bucket = (row["doc_type"], row["category"])
        if seen_buckets.get(bucket, 0) >= 2:
            continue
        seen_buckets[bucket] = seen_buckets.get(bucket, 0) + 1
        curated.append(
            {
                "doc_id": doc_id,
                "doc_type": row["doc_type"],
                "category": row["category"],
                "degradation": row["degradation"],
                "split": row["split"],
                "notes": row.get("notes", ""),
                "image_url": f"/api/samples/{doc_id}/image",
                "should_abstain_fields": row.get("should_abstain_fields", []),
                "conflict_fields": row.get("conflict_fields", []),
            }
        )
    return {"total_dataset_docs": len(STATE.manifest), "samples": curated}


@app.get("/api/samples/{doc_id}/image")
def get_sample_image(doc_id: str) -> FileResponse:
    row = STATE.manifest.get(doc_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Unknown sample doc_id: {doc_id}")
    img_path = DATA_DIR / row["image_path"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Sample image missing on disk")
    return FileResponse(img_path, media_type="image/png")


@app.post("/api/analyze")
async def analyze_document(
    doc_type: str = Form("gst_invoice"),
    alpha: float = Form(0.01),
    sample_id: Optional[str] = Form(None),
    question: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> JSONResponse:
    try:
        dtype = DocumentType(doc_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid doc_type: {doc_type}") from exc

    sample_meta: Optional[Dict[str, Any]] = None
    if file is not None:
        raw = await file.read()
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc
        doc_id = Path(file.filename or "upload.png").stem
    elif sample_id:
        sample_meta = STATE.manifest.get(sample_id)
        if not sample_meta:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
        image = Image.open(DATA_DIR / sample_meta["image_path"]).convert("RGB")
        doc_id = sample_id
        dtype = DocumentType(sample_meta["doc_type"])
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or sample_id.")

    # Full 5-layer pipeline when live HF/vLLM or recorded real GPU replay cache is available
    if STATE.backend is not None:
        try:
            cfg = PipelineConfig(target_ser_alpha=alpha)
            pipe = PatramShieldPipeline(
                backend=STATE.backend,
                config=cfg,
                conformal_controller=STATE.conformal,
            )
            audit = pipe.audit_document(image=image, doc_type=dtype, doc_id=doc_id, question=question, alpha_override=alpha)
            payload = audit.model_dump()
            if sample_meta:
                payload["ground_truth"] = sample_meta.get("ground_truth")
                payload["should_abstain_fields"] = sample_meta.get("should_abstain_fields", [])
                payload["conflict_fields"] = sample_meta.get("conflict_fields", [])
            return JSONResponse(payload)
        except KeyError:
            # Replay cache didn't contain this exact image -> fall through honestly to scan+verify inspection
            pass

    # Honest local CPU inspection mode (Layer 0 Scan Quality + Layer 2 Invariant preview if ground-truth sample)
    scan = assess_scan_quality(image)
    invs = run_deterministic_verifiers(dtype, sample_meta["ground_truth"]) if sample_meta else []
    fields_preview = [
        {
            "field": spec.name,
            "value": None,
            "raw_pass1_value": None,
            "status": "ABSTAINED" if scan.is_unreadable else "FLAG_REVIEW",
            "risk_score": 1.0 if scan.is_unreadable else 0.5,
            "confidence": {"min_token_prob": 0.0, "geo_mean_prob": 0.0, "mean_entropy": 0.0, "min_top1_top2_margin": 0.0, "num_tokens": 0, "source": "pending_gpu_inference"},
            "invariants": [i.model_dump() for i in invs if spec.name in i.fields_involved],
            "escalation": {"triggered": False, "trigger_reasons": [], "outcome": "not_needed"},
            "reason": (
                "Layer 0 scan gate rejected unreadable scan."
                if scan.is_unreadable
                else "Local CPU mode: Layer 0 scan telemetry & Layer 2 invariant rules executed. Connect live Patram 1.5 GPU / vLLM or drop cached_gpu_runs.json for VLM extraction."
            ),
        }
        for spec in FIELD_SPECS[dtype]
    ]
    return JSONResponse(
        {
            "doc_id": doc_id,
            "doc_type": dtype.value,
            "backend_mode": "scan_and_verify_only",
            "model_id": STATE.model_id,
            "target_ser_alpha": alpha,
            "conformal_threshold": STATE.conformal.threshold_for_alpha(alpha),
            "scan_quality": scan.model_dump(),
            "fields": fields_preview,
            "invariants": [i.model_dump() for i in invs],
            "summary": {
                "total_fields": len(fields_preview),
                "counts": {"AUTO_ACCEPT": 0, "SELF_CORRECTED": 0, "FLAG_REVIEW": len(fields_preview) if not scan.is_unreadable else 0, "ABSTAINED": len(fields_preview) if scan.is_unreadable else 0},
                "automation_rate": 0.0,
                "needs_human_review": True,
                "notice": "No live Patram 1.5 GPU attached and results/cached_gpu_runs.json not populated yet. Run notebooks/run_patram15_gpu_eval.ipynb on free Kaggle/Colab GPU to populate real Patram 1.5 inference & replay cache.",
            },
            "timings": {"scan_ms": 0.0, "pass1_ms": 0.0, "verify_ms": 0.0, "escalation_ms": 0.0, "conformal_ms": 0.0, "total_ms": 0.0, "gpu_calls": 0},
        }
    )


@app.get("/api/benchmarks")
def get_benchmarks() -> JSONResponse:
    res_path = RESULTS_DIR / "gpu_eval_results.json"
    if not res_path.exists():
        return JSONResponse(
            {
                "status": "pending_gpu_run",
                "message": "Real Patram 1.5 GPU benchmark results have not been generated yet. Run notebooks/run_patram15_gpu_eval.ipynb on Kaggle (T4 x2) or Colab (T4) and copy results/ here.",
                "figures": [],
            }
        )
    data = json.loads(res_path.read_text(encoding="utf-8"))
    fig_dir = RESULTS_DIR / "figures"
    figs = [f"/api/figures/{p.name}" for p in sorted(fig_dir.glob("*.png"))] if fig_dir.exists() else []
    return JSONResponse({"status": "ready", "results": data, "figures": figs})


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    fpath = RESULTS_DIR / "figures" / safe_name
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(fpath, media_type="image/png")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html missing")
    return FileResponse(index_path, media_type="text/html")
