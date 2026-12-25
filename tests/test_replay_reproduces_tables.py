"""Reproducibility test verifying `eval/run_benchmark.py --replay` reproduces committed headline tables bit-for-bit on CPU."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_replay_reproduces_tables():
    cache_path = ROOT / "results" / "cached_gpu_runs.json"
    committed_path = ROOT / "results" / "gpu_eval_results.json"
    syn_dir = ROOT / "data" / "patram_safe_india_480"

    if not cache_path.exists() or not committed_path.exists():
        pytest.skip("A100 replay cache or committed results JSON not present.")

    committed = json.loads(committed_path.read_text(encoding="utf-8"))
    if "PatramSafe-India-480" not in committed.get("suites", {}):
        pytest.skip("Committed results not yet updated to PatramSafe-India-480 v3.")

    spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "eval" / "run_benchmark.py")
    assert spec and spec.loader
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)

    pub_meta = ROOT / "results" / "public_eval_metadata.json"
    suites = ["synthetic"]
    if ("CORD-v2" in committed["suites"]) and ((ROOT / "data" / "cord_v2" / "test.parquet").exists() or pub_meta.exists()):
        suites.append("cord")
    if ("DocVQA-Val" in committed["suites"]) and (
        (ROOT / "data" / "docvqa" / "validation_150.parquet").exists()
        or (ROOT / "data" / "docvqa" / "validation-00000-of-00006.parquet").exists()
        or pub_meta.exists()
    ):
        suites.append("docvqa")

    reproduced = rb.run_replay_evaluation(
        synthetic_dir=syn_dir,
        cache_path=cache_path,
        output_dir=ROOT / "results",
        suites=suites,
        target_alpha=0.01,
        write_outputs=False,
    )

    for sname in reproduced["suites"]:
        exp_suite = committed["suites"][sname]
        got_suite = reproduced["suites"][sname]
        assert set(got_suite["ablations"].keys()) == set(exp_suite["ablations"].keys())
        for ab_name, exp_m in exp_suite["ablations"].items():
            got_m = got_suite["ablations"][ab_name]
            for metric_key in (
                "total_fields",
                "accepted_fields",
                "review_fields",
                "abstained_fields",
                "wrong_among_accepted",
                "accepted_accuracy",
                "accepted_rate",
                "review_rate",
                "abstain_rate",
                "doc_straight_through_rate",
                "avg_gpu_calls_per_doc",
            ):
                assert got_m[metric_key] == exp_m[metric_key], (
                    f"Mismatch on {sname}::{ab_name}::{metric_key}: got {got_m[metric_key]} != expected {exp_m[metric_key]}"
                )
