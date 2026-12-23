#!/usr/bin/env python3
"""Generate publication-quality figures from results/gpu_eval_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def generate_all_plots(results_path: Path, fig_dir: Path) -> list[Path]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    syn = data.get("suites", {}).get("PatramSafe-India-90")
    if not syn:
        suites = data.get("suites", {})
        if not suites:
            raise ValueError("No suite results found in JSON.")
        syn = next(iter(suites.values()))

    ablations = syn["ablations"]

    # 1. Risk-Coverage Curve (Baseline vs Full PatramShield)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    styles = {
        "baseline_vanilla": ("#dc2626", "--", "Baseline (Vanilla Patram 1.5)"),
        "scan_and_invariants": ("#d97706", "-.", "+ Scan Gate & Invariants"),
        "logprobs_and_conformal": ("#2563eb", ":", "+ White-Box Logprobs & CRC"),
        "full_patram_shield": ("#059669", "-", "Full PatramShield (+ OCR 3.0 Re-Read)"),
    }
    for key, (color, ls, label) in styles.items():
        if key not in ablations:
            continue
        curve = ablations[key].get("risk_coverage_curve", [])
        if curve:
            cov = [p["coverage"] * 100 for p in curve]
            ser = [p["overall_ser"] * 100 for p in curve]
            ax.plot(cov, ser, linestyle=ls, color=color, linewidth=2.4, label=f"{label} (AURC={ablations[key]['aurc']:.4f})")
    ax.axhline(syn.get("target_ser_alpha", 0.01) * 100, color="#64748b", linestyle=":", linewidth=1.4, label="Target SLA alpha = 1.0% SER")
    ax.set_xlabel("Automation Rate / Coverage (%)", fontsize=11)
    ax.set_ylabel("Silent Error Rate (%)", fontsize=11)
    ax.set_title("PatramShield Risk-Coverage Curve (PatramSafe-India-90 Test Split)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    p1 = fig_dir / "risk_coverage_curve.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Ablation SER vs Automation Rate
    labels = [k.replace("_", "\n") for k in ablations.keys()]
    sers = [ablations[k]["silent_error_rate"] * 100 for k in ablations.keys()]
    covs = [ablations[k]["automation_rate"] * 100 for k in ablations.keys()]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    b1 = ax1.bar(x - w / 2, sers, width=w, color="#ef4444", label="Silent Error Rate (%) [Lower is better]")
    ax1.set_ylabel("Silent Error Rate (%)", color="#b91c1c", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#b91c1c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w / 2, covs, width=w, color="#10b981", alpha=0.85, label="Automation Rate (%) [Higher is better]")
    ax2.set_ylabel("Automation Rate (%)", color="#047857", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#047857")
    ax2.set_ylim(0, 110)
    ax1.set_title("Layer-by-Layer Ablation: Silent Error Reduction vs Automation Rate", fontsize=12, fontweight="bold")
    lines = [b1, b2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.5)
    plt.tight_layout()
    p2 = fig_dir / "ablation_ser_coverage.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Per-Field Selective Accuracy & Silent Error Rate (Full PatramShield)
    full = ablations.get("full_patram_shield", next(iter(ablations.values())))
    pf = full.get("per_field", {})
    if pf:
        fnames = list(pf.keys())
        sel_acc = [pf[f]["selective_accuracy"] * 100 for f in fnames]
        f_ser = [pf[f]["silent_error_rate"] * 100 for f in fnames]
        y = np.arange(len(fnames))
        fig, ax = plt.subplots(figsize=(8.4, max(4.5, 0.34 * len(fnames))), dpi=180)
        ax.barh(y, sel_acc, color="#2563eb", alpha=0.88, label="Selective Accuracy (%)")
        ax.barh(y, f_ser, color="#ef4444", alpha=0.9, label="Silent Error Rate (%)")
        ax.set_yticks(y)
        ax.set_yticklabels(fnames, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel("Percentage (%)")
        ax.set_title("Per-Field Selective Accuracy & Silent Error Rate (Full PatramShield)", fontsize=11.5, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, axis="x", alpha=0.25)
        plt.tight_layout()
        p3 = fig_dir / "per_field_accuracy.png"
        fig.savefig(p3)
        plt.close(fig)
        saved.append(p3)

    # 4. Conformal SLA Calibration (Target alpha vs Empirical SER & Automation Rate)
    multi_alpha = syn.get("multi_alpha_calibration") or []
    if multi_alpha:
        alphas_pct = [row["target_alpha"] * 100.0 for row in multi_alpha]
        emp_sers_pct = [row["empirical_ser"] * 100.0 for row in multi_alpha]
        auto_pct = [row["automation_rate"] * 100.0 for row in multi_alpha]
        sel_acc_pct = [row["selective_accuracy"] * 100.0 for row in multi_alpha]

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=180)

        max_a = max(max(alphas_pct), max(emp_sers_pct), 1.0) * 1.15
        diag_x = np.linspace(0.0, max_a, 100)
        ax_l.fill_between(diag_x, 0.0, diag_x, color="#dcfce7", alpha=0.55, label="Safe Region (SER <= alpha)")
        ax_l.plot(diag_x, diag_x, linestyle="--", color="#64748b", linewidth=1.6, label="Guarantee Bound (y = x)")
        ax_l.plot(alphas_pct, emp_sers_pct, marker="o", markersize=8, linewidth=2.4, color="#059669", label="Empirical Test SER")
        sla_offsets = [(0, -15), (12, 9), (0, 9), (0, 9)]
        for idx, (a_p, s_p) in enumerate(zip(alphas_pct, emp_sers_pct)):
            dx, dy = sla_offsets[idx] if idx < len(sla_offsets) else (0, 9)
            ax_l.annotate(
                f"{s_p:.2f}%",
                (a_p, s_p),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#065f46",
            )
        ax_l.set_xlim(-0.15, max_a)
        ax_l.set_ylim(-0.45, max_a)
        ax_l.set_xlabel("Target Silent Error SLA alpha (%)", fontsize=10)
        ax_l.set_ylabel("Empirical Test Silent Error Rate (%)", fontsize=10)
        ax_l.set_title("Conformal Guarantee: Empirical SER <= alpha", fontsize=11, fontweight="bold")
        ax_l.grid(True, alpha=0.25)
        ax_l.legend(fontsize=8, loc="upper left")

        x_idx = np.arange(len(alphas_pct))
        bars = ax_r.bar(x_idx, auto_pct, width=0.52, color="#2563eb", alpha=0.88, label="Automation Rate (%)")
        for idx, (bar, ap, sa) in enumerate(zip(bars, auto_pct, sel_acc_pct)):
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                ap + 2.2,
                f"{ap:.1f}%\n(Acc {sa:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#1e3a8a",
            )
        ax_r.set_xticks(x_idx)
        ax_r.set_xticklabels([f"{a:.1f}%" for a in alphas_pct], fontsize=9.5)
        ax_r.set_ylim(0, min(115, max(auto_pct + [60.0]) + 22))
        ax_r.set_xlabel("Target Silent Error SLA alpha (%)", fontsize=10)
        ax_r.set_ylabel("Automation Rate (%)", fontsize=10)
        ax_r.set_title("Straight-Through Automation Across Risk SLAs", fontsize=11, fontweight="bold")
        ax_r.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        p_sla = fig_dir / "conformal_sla_calibration.png"
        fig.savefig(p_sla)
        plt.close(fig)
        saved.append(p_sla)

    # 5. Quantization Pareto (render only when >=3 working precisions exist; remove stale chart otherwise)
    qbench = data.get("quantization_benchmark") or []
    p4 = fig_dir / "quantization_pareto.png"
    if len(qbench) >= 3:
        costs = [
            float(q.get("cost_per_1k_pages_measured_gpu_usd", q.get("cost_per_1k_pages_t4_usd", 0.0)))
            for q in qbench
        ]
        sers_q = [float(q["patram_shield_ser"]) * 100.0 for q in qbench]
        gpu_label = qbench[0].get("gpu", "Measured GPU")
        hourly = qbench[0].get("gpu_hourly_usd")
        rate_str = f" at USD {hourly:.2f}/hr" if hourly is not None else ""

        fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=180)
        colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
        offsets = [(-22, 16), (16, -20), (-22, 16), (14, 16)]
        for i, (q, cost_v, ser_v) in enumerate(zip(qbench, costs, sers_q)):
            vram = q.get("peak_vram_gb") or 6.0
            auto_v = q.get("patram_shield_automation_rate", 0.0) * 100.0
            ax.scatter(
                cost_v,
                ser_v,
                s=max(90.0, vram * 22.0),
                color=colors[i % len(colors)],
                alpha=0.85,
                edgecolors="#0f172a",
                linewidths=1.0,
                label=f"{q['quantization']} ({q['pages_per_min']:.1f} pg/min, {vram:.1f}GB, auto {auto_v:.0f}%)",
            )
            dx, dy = offsets[i % len(offsets)]
            ax.annotate(
                q["quantization"].upper(),
                (cost_v, ser_v),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=9,
                fontweight="bold",
            )
        c_min, c_max = min(costs), max(costs)
        c_pad = max(0.08, (c_max - c_min) * 0.25)
        s_max = max(sers_q + [0.5])
        ax.set_xlim(max(0.0, c_min - c_pad), c_max + c_pad)
        ax.set_ylim(-0.18, s_max * 1.35 + 0.25)
        ax.set_xlabel(f"Estimated Cost per 1,000 Pages on {gpu_label}{rate_str} (USD)", fontsize=9.8)
        ax.set_ylabel("PatramShield Silent Error Rate (%)", fontsize=10.5)
        ax.set_title("Quantization Trade-Off: Measured GPU Cost vs SER (Bubble Size = VRAM)", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2, markerscale=0.55, loc="upper right", framealpha=0.92)
        plt.tight_layout()
        fig.savefig(p4)
        plt.close(fig)
        saved.append(p4)
    elif p4.exists():
        p4.unlink()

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
