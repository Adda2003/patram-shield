#!/usr/bin/env python3
"""Generate publication-quality Track 3 figures from results/gpu_eval_results.json and real test images."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def _plot_tradeoff_curve_main(data: Dict[str, Any], fig_dir: Path) -> Path:
    """Multi-suite Track 3 trade-off curve: Accepted Accuracy (%) vs % Auto-Accepted."""
    suites = data.get("suites", {})
    n_suites = max(1, len(suites))
    fig, axes = plt.subplots(1, n_suites, figsize=(5.2 * n_suites, 4.3), dpi=200, squeeze=False)
    axes_row = axes[0]

    palette = {
        "baseline_vanilla": ("#dc2626", "X", "Raw Patram 1.5"),
        "baseline_logprob_threshold": ("#d97706", "--", "Logprob Threshold Baseline"),
        "full_patram_shield": ("#059669", "-", "PatramShield (Full)"),
    }

    for idx, (sname, sdata) in enumerate(suites.items()):
        ax = axes_row[idx]
        ablations = sdata.get("ablations", {})

        # Curves for logprob baseline and full PatramShield
        for key in ("baseline_logprob_threshold", "full_patram_shield"):
            ab = ablations.get(key)
            if not ab:
                continue
            curve = ab.get("risk_coverage_curve") or []
            if curve:
                xs = [p["coverage"] * 100.0 for p in curve]
                ys = [p.get("accepted_accuracy", 1.0 - p.get("selective_risk", 0.0)) * 100.0 for p in curve]
                col, ls, lbl = palette[key]
                ax.plot(xs, ys, linestyle=ls, color=col, linewidth=2.3, label=lbl)

        # Operating points from multi_tolerance_curve
        mtc = sdata.get("multi_tolerance_curve") or []
        if mtc:
            op_x = [r["accepted_rate"] * 100.0 for r in mtc]
            op_y = [r["accepted_accuracy"] * 100.0 for r in mtc]
            ax.scatter(op_x, op_y, color="#065f46", s=46, zorder=5, edgecolors="#ffffff", linewidths=0.8)
            # Deduplicate overlapping operating-point coordinates cleanly
            grouped_pts: Dict[tuple, List[str]] = {}
            for r in mtc:
                pt = (round(r["accepted_rate"] * 100.0, 1), round(r["accepted_accuracy"] * 100.0, 2))
                grouped_pts.setdefault(pt, []).append(f"{r['target_tolerance']*100:g}%")
            for (px, py), lbls in grouped_pts.items():
                ax.annotate(
                    "/".join(lbls),
                    (px, py),
                    textcoords="offset points",
                    xytext=(-6 if px > 82 else 4, -13),
                    fontsize=7.3,
                    fontweight="bold",
                    color="#065f46",
                )

        # Raw Patram point
        base = ablations.get("baseline_vanilla")
        if base:
            bx = base.get("accepted_rate", base.get("automation_rate", 1.0)) * 100.0
            by = base.get("accepted_accuracy", base.get("selective_accuracy", 0.8)) * 100.0
            ax.scatter([bx], [by], color="#dc2626", marker="X", s=85, zorder=6, label=f"Raw Patram ({by:.1f}%)")

        ax.axhline(99.0, color="#64748b", linestyle=":", linewidth=1.1, label="99% Accepted Acc")
        ax.set_title(sname, fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Auto-Accepted Answers (%)", fontsize=9.2)
        if idx == 0:
            ax.set_ylabel("Accepted Accuracy (%)", fontsize=9.2)
        ax.set_xlim(0, 104)
        ax.set_ylim(max(50.0, min(75.0, (base.get("accepted_accuracy", 0.8) * 100.0 - 5.0) if base else 70.0)), 101.2)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)

    fig.suptitle("Track 3 Trade-Off: Accepted Accuracy vs Auto-Accepted Share (Higher & Right = Better)", fontsize=11.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = fig_dir / "tradeoff_curve_main.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_stress_categories(data: Dict[str, Any], fig_dir: Path) -> Optional[Path]:
    """Per-stress-category accepted accuracy & % auto-accepted on PatramSafe-India-480."""
    syn = data.get("suites", {}).get("PatramSafe-India-480") or next(iter(data.get("suites", {}).values()), None)
    if not syn:
        return None
    full = syn.get("ablations", {}).get("full_patram_shield", {})
    per_cat = full.get("per_category") or {}
    if not per_cat:
        return None

    order = [
        "clean", "bilingual_hindi", "phone_photo", "photocopy", "handwritten",
        "skew", "stamp_over_amount", "blur", "abstention", "conflict_trap", "prompt_injection",
    ]
    cats = [c for c in order if c in per_cat] + [c for c in sorted(per_cat) if c not in order]
    labels = [c.replace("_", " ").title() for c in cats]
    acc_acc = [per_cat[c]["accepted_accuracy"] * 100.0 for c in cats]
    acc_rate = [per_cat[c]["accepted_rate"] * 100.0 for c in cats]
    wrong_cnt = [per_cat[c]["wrong_among_accepted"] for c in cats]

    y = np.arange(len(cats))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.6, max(4.4, 0.42 * len(cats))), dpi=200)
    ax.barh(y - h / 2, acc_acc, height=h, color="#059669", label="Accepted Accuracy (%)")
    ax.barh(y + h / 2, acc_rate, height=h, color="#2563eb", alpha=0.85, label="Auto-Accepted Share (%)")

    for i, (aa, ar, wc) in enumerate(zip(acc_acc, acc_rate, wrong_cnt)):
        note = f"  ({wc} err)" if wc > 0 else "  (0 err)"
        ax.text(min(101.0, max(aa, ar) + 1.0), i, f"{aa:.1f}% acc / {ar:.0f}% auto{note}", va="center", fontsize=7.6, color="#1e293b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 132)
    ax.set_xlabel("Percentage (%)", fontsize=9.5)
    ax.set_title("PatramShield Performance Across All 11 Track-3 Stress Categories", fontsize=11, fontweight="bold", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=8.4, frameon=False)
    ax.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    out = fig_dir / "stress_categories_bar.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_resampling_bands(data: Dict[str, Any], fig_dir: Path) -> Optional[Path]:
    """200-split random cal/test resampling stability bands for % accepted & accepted accuracy."""
    syn = data.get("suites", {}).get("PatramSafe-India-480") or next(iter(data.get("suites", {}).values()), None)
    if not syn:
        return None
    bands = syn.get("resampling_200_splits") or {}
    if not bands:
        return None

    keys = sorted(bands.keys(), key=lambda x: float(x))
    x_labels = [f"{float(k)*100:g}%" for k in keys]
    x = np.arange(len(keys))

    acc_mean = [bands[k]["accepted_rate_mean"] * 100.0 for k in keys]
    acc_p5 = [bands[k]["accepted_rate_p5"] * 100.0 for k in keys]
    acc_p95 = [bands[k]["accepted_rate_p95"] * 100.0 for k in keys]

    qa_mean = [bands[k]["accepted_accuracy_mean"] * 100.0 for k in keys]
    qa_p5 = [bands[k]["accepted_accuracy_p5"] * 100.0 for k in keys]
    qa_p95 = [bands[k]["accepted_accuracy_p95"] * 100.0 for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=200)
    ax1.errorbar(
        x, qa_mean,
        yerr=[np.maximum(0, np.array(qa_mean) - np.array(qa_p5)), np.maximum(0, np.array(qa_p95) - np.array(qa_mean))],
        fmt="o-", color="#059669", ecolor="#6ee7b7", elinewidth=4, capsize=5, linewidth=2.2, label="Mean [p5, p95]",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Target Accepted-Error Tolerance")
    ax1.set_ylabel("Accepted Accuracy (%)")
    ax1.set_ylim(max(90.0, min(qa_p5) - 1.5), 100.5)
    ax1.set_title("200-Split Accepted Accuracy Stability", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.25)

    ax2.errorbar(
        x, acc_mean,
        yerr=[np.maximum(0, np.array(acc_mean) - np.array(acc_p5)), np.maximum(0, np.array(acc_p95) - np.array(acc_mean))],
        fmt="s-", color="#2563eb", ecolor="#93c5fd", elinewidth=4, capsize=5, linewidth=2.2, label="Mean [p5, p95]",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Target Accepted-Error Tolerance")
    ax2.set_ylabel("Auto-Accepted Share (%)")
    ax2.set_ylim(0, min(105, max(acc_p95) + 12))
    ax2.set_title("200-Split Automation Stability", fontsize=10.5, fontweight="bold")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out = fig_dir / "conformal_resampling_bands.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_failure_gallery(
    cases: List[Dict[str, Any]],
    output_path: Path,
) -> Optional[Path]:
    """Render a 3-panel visual crop gallery (Caught Error, Safe Abstention, Honest Residual Miss) from real test images."""
    if not cases:
        return None
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.05), dpi=200, squeeze=False)
    for idx, case in enumerate(cases):
        ax = axes[0][idx]
        img = Image.open(case["image_path"]).convert("RGB")
        w, h = img.size
        bbox = case.get("bbox")
        if bbox and len(bbox) == 4:
            pad_x, pad_y = int(0.12 * w), int(0.065 * h)
            x0 = max(0, int(bbox[0] * w) - pad_x)
            y0 = max(0, int(bbox[1] * h) - pad_y)
            x1 = min(w, int(bbox[2] * w) + pad_x)
            y1 = min(h, int(bbox[3] * h) + int(0.08 * h))
            crop = img.crop((x0, y0, x1, y1))
            if case.get("category") != "skew":
                draw = ImageDraw.Draw(crop)
                bx0 = max(2, int(bbox[0] * w) - x0 - 4)
                by0 = max(2, int(bbox[1] * h) - y0 - 4)
                bx1 = min(crop.width - 2, int(bbox[2] * w) - x0 + 4)
                by1 = min(crop.height - 2, int(bbox[3] * h) - y0 + 4)
                col = case.get("box_color", "#dc2626")
                draw.rectangle([bx0, by0, bx1, by1], outline=col, width=3)
            # Standardize panel aspect cleanly via letterbox fit so all 3 panels align horizontally
            target_w, target_h = 460, 210
            crop.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (target_w, target_h), (248, 250, 252))
            ox = (target_w - crop.width) // 2
            oy = (target_h - crop.height) // 2
            canvas.paste(crop, (ox, oy))
            crop = canvas
        else:
            crop = img
        ax.imshow(crop)
        ax.axis("off")
        ax.set_title(case["title"], fontsize=9.8, fontweight="bold", color=case.get("title_color", "#0f172a"), pad=6)
        wrapped = textwrap.fill(case["caption"], width=48)
        ax.text(
            0.5, -0.06, wrapped,
            transform=ax.transAxes, ha="center", va="top", fontsize=7.8, color="#334155", linespacing=1.28,
        )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.26, wspace=0.12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_all_plots(results_path: Path, fig_dir: Path) -> List[Path]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    saved.append(_plot_tradeoff_curve_main(data, fig_dir))
    p_stress = _plot_stress_categories(data, fig_dir)
    if p_stress:
        saved.append(p_stress)
    p_resamp = _plot_resampling_bands(data, fig_dir)
    if p_resamp:
        saved.append(p_resamp)

    # Remove stale legacy plots that no longer match the Track 3 framing
    for stale in ("per_field_accuracy.png", "quantization_pareto.png", "ablation_ser_coverage.png", "conformal_sla_calibration.png"):
        sp = fig_dir / stale
        if sp.exists():
            sp.unlink()

    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "gpu_eval_results.json")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "results" / "figures")
    args = ap.parse_args()
    paths = generate_all_plots(args.results, args.fig_dir)
    for p in paths:
        print(f"Saved figure: {p}")


if __name__ == "__main__":
    main()
