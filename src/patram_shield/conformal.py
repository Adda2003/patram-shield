"""Layer 4: Composite field risk scoring, Conditional LTT / Clopper-Pearson + Split CRC calibration, and Track 3 metrics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist

from patram_shield.schemas import (
    EscalationTrace,
    FieldStatus,
    InvariantCheckResult,
    ScanQualityReport,
    TokenConfidence,
    Track3Status,
    field_status_to_track3,
)
from patram_shield.verifiers import is_strong_hard_invariant


def clopper_pearson_upper(k_errors: int, n_accepted: int, delta: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on P(error | accepted) at confidence 1-delta."""
    if n_accepted <= 0:
        return 1.0
    if k_errors >= n_accepted:
        return 1.0
    if k_errors <= 0:
        return float(1.0 - (delta ** (1.0 / n_accepted)))
    return float(beta_dist.ppf(1.0 - delta, k_errors + 1, n_accepted - k_errors))


def wilson_ci_95(k_success: int, n_total: int) -> Tuple[float, float]:
    """Two-sided 95% Wilson score confidence interval for a binomial proportion."""
    if n_total <= 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = k_success / n_total
    denom = 1.0 + (z * z) / n_total
    center = (p + (z * z) / (2.0 * n_total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n_total)) / n_total)) / denom
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def compute_field_risk(
    confidence: TokenConfidence,
    field_invariants: List[InvariantCheckResult],
    scan_quality: ScanQualityReport,
    escalation: EscalationTrace,
    enable_token_confidence: bool = True,
    enable_invariants: bool = True,
    enable_scan_gate: bool = True,
    cross_prompt_agreed: Optional[bool] = None,
) -> float:
    """Compute a bounded composite risk score in [0, 1] (frozen a-priori weights; higher = higher error risk)."""
    if enable_scan_gate and scan_quality.is_unreadable:
        return 1.0

    # Hard error invariant failure (including prompt_injection_detected) -> near-maximal risk
    if enable_invariants and any((not inv.passed and inv.severity == "error") for inv in field_invariants):
        return 0.98

    if escalation.triggered and escalation.outcome in {"abstained", "disagreed"}:
        return 0.95

    # Token-level uncertainty signals
    if enable_token_confidence and confidence.source == "whitebox_logprobs":
        min_p_risk = 1.0 - confidence.min_token_prob
        margin_risk = 1.0 - confidence.min_top1_top2_margin
        entropy_risk = float(np.clip(confidence.mean_entropy / 2.0, 0.0, 1.0))
        token_risk = 0.50 * min_p_risk + 0.30 * margin_risk + 0.20 * entropy_risk
    else:
        token_risk = 0.15

    # Strong deterministic invariant verification discount (0.25x on token risk when >=1 strong invariant passes cleanly)
    has_any_failed_inv = any(not inv.passed for inv in field_invariants)
    passed_strong_inv = (
        enable_invariants
        and (not has_any_failed_inv)
        and any(inv.passed and is_strong_hard_invariant(inv.rule_id) for inv in field_invariants)
    )
    if passed_strong_inv:
        token_risk *= 0.25

    # Scan quality contribution
    scan_risk = (1.0 - scan_quality.quality_score) if enable_scan_gate else 0.0

    # Warning-level invariant contribution
    warn_penalty = (
        0.22
        if (enable_invariants and any((not inv.passed and inv.severity == "warning") for inv in field_invariants))
        else 0.0
    )

    # Cross-prompt Markdown agreement adjustment (frozen a priori)
    cross_adj = 0.0
    if cross_prompt_agreed is False:
        cross_adj = 0.25
    elif cross_prompt_agreed is True:
        cross_adj = -0.05

    # Escalation adjustment
    esc_adj = 0.0
    if escalation.triggered:
        if escalation.outcome == "confirmed":
            esc_adj = -0.10
        elif escalation.outcome == "self_corrected":
            esc_adj = (
                -0.15
                if (passed_strong_inv or (enable_invariants and not has_any_failed_inv and bool(field_invariants)))
                else -0.08
            )

    risk = 0.68 * token_risk + 0.22 * scan_risk + warn_penalty + cross_adj + esc_adj
    return round(float(np.clip(risk, 0.0, 1.0)), 4)


@dataclass
class CalibrationPoint:
    risk_score: float
    is_error: int  # 1 if accepting this field would be a silent error, else 0


class ConformalRiskController:
    """Conditional Learn-then-Test (Clopper-Pearson) + Split Conformal Risk Control calibration.

    Primary Track 3 mode (`conditional_ltt`): selects the largest acceptance threshold tau such that
    the Bonferroni-corrected Clopper-Pearson upper bound on conditional accepted-error risk
        P(wrong | r_i <= tau) <= epsilon
    holds with confidence >= 1 - delta over a fixed candidate threshold grid.

    Secondary mode (`joint_crc`): standard Split Conformal Risk Control (Angelopoulos et al.) controlling
    joint Silent Error Rate E[P(accept and wrong)] <= alpha.
    """

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        n_cal: int = 0,
        joint_thresholds: Optional[Dict[str, float]] = None,
        empirical_conditional_thresholds: Optional[Dict[str, float]] = None,
        calibration_mode: str = "conditional_ltt",
        delta: float = 0.05,
    ) -> None:
        default_t = {
            "0.005": 0.12,
            "0.01": 0.20,
            "0.02": 0.28,
            "0.05": 0.40,
            "0.10": 0.55,
        }
        self.thresholds: Dict[str, float] = thresholds or dict(default_t)
        self.joint_thresholds: Dict[str, float] = joint_thresholds or dict(self.thresholds)
        self.empirical_conditional_thresholds: Dict[str, float] = empirical_conditional_thresholds or dict(self.thresholds)
        self.n_cal: int = n_cal
        self.is_calibrated: bool = n_cal > 0
        self.calibration_mode: str = calibration_mode
        self.delta: float = delta

    def fit(
        self,
        risk_scores: Sequence[float],
        is_errors: Sequence[int],
        alphas: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.10),
    ) -> Dict[str, float]:
        """Fit joint-SER Split Conformal Risk Control thresholds (stored in `joint_thresholds` & `thresholds`)."""
        r = np.asarray(risk_scores, dtype=np.float64)
        e = np.asarray(is_errors, dtype=np.int64)
        n = len(r)
        if n == 0:
            raise ValueError("Cannot calibrate ConformalRiskController on an empty calibration set.")

        self.n_cal = n
        self.is_calibrated = True
        candidate_taus = np.unique(np.concatenate(([0.0], np.sort(r), [1.0])))

        fitted: Dict[str, float] = {}
        for alpha in alphas:
            best_tau = 0.0
            for tau in candidate_taus:
                silent_errors = int(np.sum((r <= tau) & (e == 1)))
                crc_upper_ser = (silent_errors + 1.0) / (n + 1.0)
                if crc_upper_ser <= alpha + 1e-12:
                    best_tau = float(tau)
                else:
                    break
            fitted[self._alpha_key(alpha)] = round(best_tau, 4)

        self.joint_thresholds = dict(fitted)
        self.thresholds = dict(fitted)
        self.calibration_mode = "joint_crc"
        return fitted

    def fit_conditional(
        self,
        risk_scores: Sequence[float],
        is_errors: Sequence[int],
        epsilons: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.10),
        delta: float = 0.05,
        grid_size: int = 20,
        min_accepted: int = 15,
    ) -> Dict[str, float]:
        """Fit Learn-then-Test Clopper-Pearson conditional thresholds for P(wrong | accepted) <= eps."""
        r = np.asarray(risk_scores, dtype=np.float64)
        e = np.asarray(is_errors, dtype=np.int64)
        n = len(r)
        if n == 0:
            raise ValueError("Cannot calibrate ConformalRiskController on an empty calibration set.")

        # Also compute joint-SER CRC thresholds so both are recorded transparently
        self.fit(risk_scores, is_errors, alphas=epsilons)
        self.delta = delta

        # Build a fixed data-adaptive quantile grid of size <= grid_size (excluding obvious rejections > 0.90)
        finite_r = r[r < 0.90]
        if len(finite_r) > 0:
            quantiles = np.linspace(0.05, 1.0, grid_size)
            grid = np.unique(np.round(np.quantile(finite_r, quantiles), 4))
        else:
            grid = np.array([0.0])
        m_tests = max(1, len(grid))
        delta_adj = delta / m_tests

        ltt_fitted: Dict[str, float] = {}
        emp_fitted: Dict[str, float] = {}
        all_unique = np.unique(np.concatenate(([0.0], np.sort(r[r < 0.95]))))

        for eps in epsilons:
            best_ltt = 0.0
            for tau in grid:
                mask = r <= tau
                n_acc = int(np.sum(mask))
                if n_acc < min_accepted:
                    continue
                k_err = int(np.sum(mask & (e == 1)))
                ub = clopper_pearson_upper(k_err, n_acc, delta=delta_adj)
                if ub <= eps + 1e-12:
                    best_ltt = float(tau)
            ltt_fitted[self._alpha_key(eps)] = round(best_ltt, 4)

            best_emp = 0.0
            for tau in all_unique:
                mask = r <= tau
                n_acc = int(np.sum(mask))
                if n_acc < min_accepted:
                    continue
                k_err = int(np.sum(mask & (e == 1)))
                # Finite-sample empirical conditional rate (k+0.5)/(n+1) <= eps for small cal sets
                if (k_err / n_acc) <= eps + 1e-12:
                    best_emp = float(tau)
            emp_fitted[self._alpha_key(eps)] = round(best_emp, 4)

        self.empirical_conditional_thresholds = emp_fitted
        self.thresholds = dict(ltt_fitted)
        self.calibration_mode = "conditional_ltt"
        return ltt_fitted

    @staticmethod
    def _alpha_key(alpha: float) -> str:
        return f"{alpha:.4f}".rstrip("0").rstrip(".")

    def threshold_for_alpha(self, alpha: float) -> float:
        key = self._alpha_key(alpha)
        if key in self.thresholds:
            return self.thresholds[key]
        pairs = sorted((float(k), v) for k, v in self.thresholds.items())
        chosen = pairs[0][1]
        for a, tau in pairs:
            if a <= alpha + 1e-12:
                chosen = tau
        return chosen

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_cal": self.n_cal,
            "is_calibrated": self.is_calibrated,
            "calibration_mode": self.calibration_mode,
            "delta": self.delta,
            "thresholds": self.thresholds,
            "joint_thresholds": self.joint_thresholds,
            "empirical_conditional_thresholds": self.empirical_conditional_thresholds,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ConformalRiskController":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            thresholds=data["thresholds"],
            n_cal=int(data.get("n_cal", 0)),
            joint_thresholds=data.get("joint_thresholds"),
            empirical_conditional_thresholds=data.get("empirical_conditional_thresholds"),
            calibration_mode=data.get("calibration_mode", "conditional_ltt"),
            delta=float(data.get("delta", 0.05)),
        )


def compute_aurc(risk_scores: Sequence[float], is_errors: Sequence[int]) -> Tuple[float, List[Dict[str, float]]]:
    """Compute Area Under Risk-Coverage Curve (AURC) and trade-off curve sorted by ascending risk."""
    n = len(risk_scores)
    if n == 0:
        return 0.0, []

    order = np.argsort(np.asarray(risk_scores, dtype=np.float64), kind="mergesort")
    sorted_e = np.asarray(is_errors, dtype=np.float64)[order]
    cum_errors = np.cumsum(sorted_e)
    counts = np.arange(1, n + 1, dtype=np.float64)
    selective_risks = cum_errors / counts
    coverages = counts / n

    aurc = float(np.mean(selective_risks))

    idxs = np.unique(np.linspace(0, n - 1, min(45, n), dtype=int))
    curve = [
        {
            "coverage": round(float(coverages[i]), 4),
            "accepted_accuracy": round(float(1.0 - selective_risks[i]), 4),
            "selective_risk": round(float(selective_risks[i]), 4),
            "overall_ser": round(float(cum_errors[i] / n), 4),
            "risk_threshold": round(float(risk_scores[order[i]]), 4),
        }
        for i in idxs
    ]
    return round(aurc, 5), curve


def compute_ece(confidences: Sequence[float], is_correct: Sequence[int], n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    c = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(is_correct, dtype=np.float64)
    n = len(c)
    if n == 0:
        return 0.0

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (c >= lo) & (c <= hi if b == n_bins - 1 else c < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(c[mask])))
    return round(float(ece), 5)


def compute_evaluation_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Track 3 headline metrics (accepted accuracy + 95% CI vs accept/review/abstain shares)."""
    total = len(records)
    if total == 0:
        return {"total_fields": 0}

    accepted_statuses = {FieldStatus.AUTO_ACCEPT.value, FieldStatus.SELF_CORRECTED.value}
    review_statuses = {FieldStatus.FLAG_REVIEW.value}
    abstain_statuses = {FieldStatus.ABSTAINED.value}
    flagged_statuses = review_statuses | abstain_statuses

    accepted = [r for r in records if r["status"] in accepted_statuses]
    reviewed = [r for r in records if r["status"] in review_statuses]
    abstained = [r for r in records if r["status"] in abstain_statuses]
    flagged = [r for r in records if r["status"] in flagged_statuses]

    def _must_not_accept(r: Dict[str, Any]) -> bool:
        return bool(r.get("should_abstain", False) or r.get("is_conflict", False))

    silent_errors = [r for r in accepted if (not r["is_correct"]) or _must_not_accept(r)]
    n_acc = len(accepted)
    n_acc_correct = n_acc - len(silent_errors)
    acc_accuracy = (n_acc_correct / n_acc) if n_acc > 0 else 1.0
    ci_lo, ci_hi = wilson_ci_95(n_acc_correct, n_acc) if n_acc > 0 else (0.0, 1.0)
    cp_err_ub95 = round(clopper_pearson_upper(len(silent_errors), n_acc, delta=0.05), 5) if n_acc > 0 else 1.0

    # Document-level straight-through rate (% docs with EVERY scored field accepted)
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_doc.setdefault(r.get("doc_id", "unknown"), []).append(r)
    doc_stp = sum(
        1 for recs in by_doc.values() if all(x["status"] in accepted_statuses for x in recs)
    )
    doc_straight_through_rate = round(doc_stp / max(1, len(by_doc)), 5)

    answerable = [r for r in records if not _must_not_accept(r)]
    answerable_correct = [r for r in answerable if r["is_correct"]]

    gt_abstain = [r for r in records if r.get("should_abstain", False)]
    tp_abs = sum(1 for r in records if r.get("should_abstain", False) and r["status"] == FieldStatus.ABSTAINED.value)
    fp_abs = sum(1 for r in records if (not r.get("should_abstain", False)) and r["status"] == FieldStatus.ABSTAINED.value)
    fn_abs = len(gt_abstain) - tp_abs
    abs_prec = tp_abs / (tp_abs + fp_abs) if (tp_abs + fp_abs) > 0 else (1.0 if fn_abs == 0 else 0.0)
    abs_rec = tp_abs / len(gt_abstain) if gt_abstain else 1.0
    abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0

    tp_err = sum(1 for r in records if ((not r["is_correct"]) or _must_not_accept(r)) and r["status"] in flagged_statuses)
    fp_err = sum(1 for r in records if (r["is_correct"] and not _must_not_accept(r)) and r["status"] in flagged_statuses)
    fn_err = sum(1 for r in records if ((not r["is_correct"]) or _must_not_accept(r)) and r["status"] not in flagged_statuses)
    err_prec = tp_err / (tp_err + fp_err) if (tp_err + fp_err) > 0 else (1.0 if fn_err == 0 else 0.0)
    err_rec = tp_err / (tp_err + fn_err) if (tp_err + fn_err) > 0 else 1.0
    err_f1 = (2 * err_prec * err_rec / (err_prec + err_rec)) if (err_prec + err_rec) > 0 else 0.0

    risks = [float(r["risk_score"]) for r in records]
    error_flags = [1 if ((not r["is_correct"]) or _must_not_accept(r)) else 0 for r in records]
    aurc, rc_curve = compute_aurc(risks, error_flags)
    ece = compute_ece([1.0 - rk for rk in risks], [1 - ef for ef in error_flags])

    # Per-field stats
    by_field: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_field.setdefault(r["field"], []).append(r)

    per_field_stats: Dict[str, Dict[str, Any]] = {}
    for fname, recs in sorted(by_field.items()):
        acc_f = [x for x in recs if x["status"] in accepted_statuses]
        se_f = [x for x in acc_f if (not x["is_correct"]) or _must_not_accept(x)]
        ans_f = [x for x in recs if not _must_not_accept(x)]
        per_field_stats[fname] = {
            "count": len(recs),
            "raw_accuracy": round(sum(1 for x in ans_f if x["is_correct"]) / max(1, len(ans_f)), 4),
            "automation_rate": round(len(acc_f) / len(recs), 4),
            "silent_error_rate": round(len(se_f) / len(recs), 4),
            "selective_accuracy": round(1.0 - (len(se_f) / len(acc_f)), 4) if acc_f else 1.0,
        }

    # Per-stress-category breakdown
    per_category_stats: Dict[str, Dict[str, Any]] = {}
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        cat = r.get("category")
        if cat:
            by_cat.setdefault(cat, []).append(r)
    for cat, recs in sorted(by_cat.items()):
        acc_c = [x for x in recs if x["status"] in accepted_statuses]
        rev_c = [x for x in recs if x["status"] in review_statuses]
        abs_c = [x for x in recs if x["status"] in abstain_statuses]
        se_c = [x for x in acc_c if (not x["is_correct"]) or _must_not_accept(x)]
        n_c = len(recs)
        n_ac = len(acc_c)
        c_lo, c_hi = wilson_ci_95(n_ac - len(se_c), n_ac) if n_ac > 0 else (0.0, 1.0)
        cat_docs = {x["doc_id"] for x in recs}
        docs_flagged = sum(
            1 for did in cat_docs if any(x["status"] in flagged_statuses for x in recs if x["doc_id"] == did)
        )
        per_category_stats[cat] = {
            "docs": len(cat_docs),
            "fields": n_c,
            "accepted_fields": n_ac,
            "wrong_among_accepted": len(se_c),
            "accepted_accuracy": round(1.0 - (len(se_c) / n_ac), 5) if n_ac > 0 else 1.0,
            "accepted_accuracy_ci95": [c_lo, c_hi],
            "accepted_rate": round(n_ac / n_c, 5),
            "review_rate": round(len(rev_c) / n_c, 5),
            "abstain_rate": round(len(abs_c) / n_c, 5),
            "doc_catch_rate": round(docs_flagged / max(1, len(cat_docs)), 5),
        }

    n_self_corr = sum(1 for r in records if r.get("self_corrected", False))
    n_self_corr_right = sum(1 for r in records if r.get("self_corrected", False) and r["is_correct"])

    return {
        "total_fields": total,
        "accepted_fields": n_acc,
        "review_fields": len(reviewed),
        "abstained_fields": len(abstained),
        "flagged_fields": len(flagged),
        "wrong_among_accepted": len(silent_errors),
        "silent_errors": len(silent_errors),
        "accepted_accuracy": round(acc_accuracy, 5),
        "accepted_accuracy_ci95": [ci_lo, ci_hi],
        "accepted_error_cp_ub95": cp_err_ub95,
        "accepted_rate": round(n_acc / total, 5),
        "review_rate": round(len(reviewed) / total, 5),
        "abstain_rate": round(len(abstained) / total, 5),
        "human_routing_rate": round(len(flagged) / total, 5),
        "doc_straight_through_rate": doc_straight_through_rate,
        # Backward-compatible & diagnostic fields
        "silent_error_rate": round(len(silent_errors) / total, 5),
        "conditional_selective_risk": round(len(silent_errors) / n_acc, 5) if n_acc else 0.0,
        "selective_accuracy": round(acc_accuracy, 5),
        "automation_rate": round(n_acc / total, 5),
        "human_review_rate": round(len(flagged) / total, 5),
        "answerable_accuracy": round(len(answerable_correct) / max(1, len(answerable)), 5),
        "aurc": aurc,
        "ece": ece,
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "abstention_f1": round(abs_f1, 4),
        "error_detection_precision": round(err_prec, 4),
        "error_detection_recall": round(err_rec, 4),
        "error_detection_f1": round(err_f1, 4),
        "self_corrected_count": n_self_corr,
        "self_corrected_accurate_count": n_self_corr_right,
        "risk_coverage_curve": rc_curve,
        "per_field": per_field_stats,
        "per_category": per_category_stats,
    }
