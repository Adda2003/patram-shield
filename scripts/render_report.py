#!/usr/bin/env python3
"""Inject real GPU benchmark tables from results/gpu_eval_results.json into docs/SUBMISSION_WRITEUP.md and README.md."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _build_markdown_block(data: dict) -> str:
    hw = data.get("hardware", {})
    gpu_str = f"{hw.get('gpu_count', 1)}x {hw.get('gpu_name', 'Unknown GPU')}" if hw.get("cuda_available") else "CPU"
    lines = [
        f"**Verified Hardware:** `{gpu_str}` | **Model:** `{data.get('model_id')}` (`{data.get('quantization')}`) | **Run UTC:** `{data.get('timestamp_utc')}`",
        "",
    ]

    for sname, sdata in data.get("suites", {}).items():
        lines.append(f"#### {sname} (Target SER $\\alpha = {sdata.get('target_ser_alpha', 0.01)}$)")
        lines.append("")
        lines.append(
            "| Ablation | Silent Error Rate (SER) | Selective Acc | Automation Rate | Unreadable Abst. F1 | Error-Det. F1 | AURC | ECE | Avg GPU Calls |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ab_name, m in sdata.get("ablations", {}).items():
            err_f1 = m.get("error_detection_f1")
            err_f1_str = f"{err_f1:.3f}" if err_f1 is not None else "--"
            lines.append(
                f"| `{ab_name}` | {m['silent_error_rate']*100:.2f}% | {m['selective_accuracy']*100:.2f}% | "
                f"{m['automation_rate']*100:.1f}% | {m['abstention_f1']:.3f} | {err_f1_str} | {m['aurc']:.4f} | "
                f"{m['ece']:.4f} | {m['avg_gpu_calls_per_doc']:.2f} |"
            )
        lines.append("")

        multi_alpha = sdata.get("multi_alpha_calibration") or []
        if multi_alpha:
            lines.append(f"#### {sname} — Multi-$\\alpha$ Conformal SLA Calibration")
            lines.append("")
            lines.append("| Target SLA ($\\alpha$) | Calibrated $\\hat{\\tau}$ | Empirical SER | Selective Acc | Automation Rate | Guarantee ($\\text{SER} \\le \\alpha$) |")
            lines.append("|---:|---:|---:|---:|---:|:---:|")
            for row in multi_alpha:
                ok_str = "PASS" if row.get("within_guarantee") else "EXCEEDED"
                lines.append(
                    f"| {row['target_alpha']*100:.1f}% | {row['conformal_threshold_tau']:.4f} | "
                    f"{row['empirical_ser']*100:.2f}% | {row['selective_accuracy']*100:.2f}% | "
                    f"{row['automation_rate']*100:.1f}% | {ok_str} |"
                )
            lines.append("")

    qbench = data.get("quantization_benchmark") or []
    if qbench:
        lines.append("#### GPU Speed, Cost & Quantization Effects")
        lines.append("")
        lines.append(
            "| Quantization | Measured GPU | GPU Rate | Peak VRAM | Median Latency | Pages / Min | Cost / 1k Pages | PatramShield SER | Automation Rate |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for q in qbench:
            rate = q.get("gpu_hourly_usd")
            rate_str = f"\\${rate:.2f}/hr" if rate is not None else "--"
            cost = q.get("cost_per_1k_pages_measured_gpu_usd", q.get("cost_per_1k_pages_t4_usd", 0.0))
            lines.append(
                f"| `{q['quantization']}` | {q['gpu']} | {rate_str} | {q['peak_vram_gb']} GB | {q['median_latency_s']:.2f}s | "
                f"{q['pages_per_min']:.1f} | \\${cost:.2f} | "
                f"{q['patram_shield_ser']*100:.2f}% | {q['patram_shield_automation_rate']*100:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines).strip()


def _replace_block(md_path: Path, replacement: str) -> bool:
    if not md_path.exists():
        return False
    text = md_path.read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- GPU_RESULTS_START -->).*?(<!-- GPU_RESULTS_END -->)", flags=re.DOTALL)
    if not pattern.search(text):
        return False
    new_text = pattern.sub(lambda m: f"{m.group(1)}\n{replacement}\n{m.group(2)}", text)
    md_path.write_text(new_text, encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "gpu_eval_results.json")
    args = ap.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    block = _build_markdown_block(data)
    for target in [ROOT / "docs" / "SUBMISSION_WRITEUP.md", ROOT / "README.md"]:
        updated = _replace_block(target, block)
        print(f"{'Updated' if updated else 'Skipped'} {target}")


if __name__ == "__main__":
    main()
