"""Layer 4: Composite field risk scoring, Split Conformal Risk Control (CRC), and selective-prediction metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from patram_shield.schemas import (
    EscalationTrace,
    FieldStatus,
    InvariantCheckResult,
    ScanQualityReport,
    TokenConfidence,
)
from patram_shield.verifiers import is_strong_hard_invariant


def compute_field_risk(
    confidence: TokenConfidence,
    field_invariants: List[InvariantCheckResult],
    scan_quality: ScanQualityReport,
    escalation: EscalationTrace,
    enable_token_confidence: bool = True,
    enable_invariants: bool = True,
    enable_scan_gate: bool = True,
) -> float:
    """Compute a bounded composite risk score in [0, 1] (higher = higher silent-error probability)."""
    if enable_scan_gate and scan_quality.is_unreadable:
        return 1.0

    # Hard error invariant failure -> near-maximal risk
    if enable_invariants and any((not inv.passed and inv.severity == "error") for inv in field_invariants):
        return 0.98

    if escalation.triggered:
        if escalation.outcome in {"abstained", "disagreed"}:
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

    # Escalation bonus/penalty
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

    risk = 0.68 * token_risk + 0.22 * scan_risk + warn_penalty + esc_adj
    return round(float(np.clip(risk, 0.0, 1.0)), 4)


@dataclass
class CalibrationPoint:
    risk_score: float
    is_error: int  # 1 if accepting this field would be a silent error, else 0


class ConformalRiskController:
    """Split Conformal Risk Control (Angelopoulos et al.) for finite-sample Silent Error Rate guarantees.

    Given calibration pairs {(r_i, e_i)}_{i=1}^n where e_i in {0, 1} indicates whether accepting field i
    would produce a silent error, selects the largest acceptance threshold tau_hat(alpha) such that the
    finite-sample upper-bounded overall Silent Error Rate satisfies:
        R_hat_n^+(tau) = (sum_{i=1}^n 1[r_i <= tau and e_i = 1] + 1) / (n + 1) <= alpha
    Under exchangeability of calibration and test fields, E[SER(tau_hat)] <= alpha.
    """

    def __init__(self, thresholds: Optional[Dict[str, float]] = None, n_cal: int = 0) -> None:
        self.thresholds: Dict[str, float] = thresholds or {
            "0.005": 0.12,
            "0.01": 0.20,
            "0.02": 0.28,
            "0.05": 0.40,
            "0.10": 0.55,
        }
        self.n_cal: int = n_cal
        self.is_calibrated: bool = n_cal > 0

    def fit(
        self,
        risk_scores: Sequence[float],
        is_errors: Sequence[int],
        alphas: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.10),
    ) -> Dict[str, float]:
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
                # Finite-sample Conformal Risk Control bound for bounded loss L_i(tau) in {0, 1}
                crc_upper_ser = (silent_errors + 1.0) / (n + 1.0)
                if crc_upper_ser <= alpha + 1e-12:
                    best_tau = float(tau)
                else:
                    # Monotonic non-decreasing in tau -> can stop early
                    break
            # If even tau=0 violates (1/(n+1) > alpha), keep strict 0.0
            fitted[self._alpha_key(alpha)] = round(best_tau, 4)

        self.thresholds = fitted
        return fitted

    @staticmethod
    def _alpha_key(alpha: float) -> str:
        return f"{alpha:.4f}".rstrip("0").rstrip(".")

    def threshold_for_alpha(self, alpha: float) -> float:
        key = self._alpha_key(alpha)
        if key in self.thresholds:
            return self.thresholds[key]
        # Interpolate/select nearest conservative alpha <= requested alpha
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
            "thresholds": self.thresholds,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ConformalRiskController":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(thresholds=data["thresholds"], n_cal=int(data.get("n_cal", 0)))


def compute_aurc(risk_scores: Sequence[float], is_errors: Sequence[int]) -> Tuple[float, List[Dict[str, float]]]:
    """Compute Area Under Risk-Coverage Curve (AURC) and curve points sorted by ascending risk."""
    n = len(risk_scores)
    if n == 0:
        return 0.0, []

    order = np.argsort(np.asarray(risk_scores, dtype=np.float64), kind="mergesort")
    sorted_e = np.asarray(is_errors, dtype=np.float64)[order]
    cum_errors = np.cumsum(sorted_e)
    counts = np.arange(1, n + 1, dtype=np.float64)
    selective_risks = cum_errors / counts
    coverages = counts / n

    # Standard trapezoid / Riemann integral over coverage in (0, 1]
    aurc = float(np.mean(selective_risks))

    # Downsample curve to <= 40 evenly spaced points for plotting/JSON
    idxs = np.unique(np.linspace(0, n - 1, min(40, n), dtype=int))
    curve = [
        {
            "coverage": round(float(coverages[i]), 4),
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
    """Compute comprehensive Track 3 Zero-Silent-Error metrics from per-field evaluation records.

    Each record dict must contain:
      - field (str)
      - status (str: AUTO_ACCEPT | SELF_CORRECTED | FLAG_REVIEW | ABSTAINED)
      - risk_score (float in [0, 1])
      - is_correct (bool: whether predicted value matches ground truth; for should_abstain=True, None is correct)
      - should_abstain (bool: ground-truth unreadable/missing/conflicting field)
      - self_corrected (bool)
    """
    total = len(records)
    if total == 0:
        return {"total_fields": 0}

    accepted_statuses = {FieldStatus.AUTO_ACCEPT.value, FieldStatus.SELF_CORRECTED.value}
    flagged_statuses = {FieldStatus.FLAG_REVIEW.value, FieldStatus.ABSTAINED.value}

    accepted = [r for r in records if r["status"] in accepted_statuses]
    flagged = [r for r in records if r["status"] in flagged_statuses]

    def _must_not_accept(r: Dict[str, Any]) -> bool:
        return bool(r.get("should_abstain", False) or r.get("is_conflict", False))

    # A silent error is an AUTO_ACCEPT or SELF_CORRECTED field whose value is WRONG (or accepted on a should_abstain/conflict field)
    silent_errors = [r for r in accepted if (not r["is_correct"]) or _must_not_accept(r)]

    # Overall raw accuracy across all answerable fields
    answerable = [r for r in records if not _must_not_accept(r)]
    answerable_correct = [r for r in answerable if r["is_correct"]]

    # 1. Unreadable Abstention P/R/F1: evaluates status == ABSTAINED against should_abstain (unreadable/missing fields)
    #    Does NOT penalize FLAG_REVIEW on answerable fields.
    gt_abstain = [r for r in records if r.get("should_abstain", False)]
    tp_abs = sum(1 for r in records if r.get("should_abstain", False) and r["status"] == FieldStatus.ABSTAINED.value)
    fp_abs = sum(1 for r in records if (not r.get("should_abstain", False)) and r["status"] == FieldStatus.ABSTAINED.value)
    fn_abs = len(gt_abstain) - tp_abs
    abs_prec = tp_abs / (tp_abs + fp_abs) if (tp_abs + fp_abs) > 0 else (1.0 if fn_abs == 0 else 0.0)
    abs_rec = tp_abs / len(gt_abstain) if gt_abstain else 1.0
    abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0

    # 2. Error-Detection P/R/F1: evaluates status in {FLAG_REVIEW, ABSTAINED} against (not is_correct) or should_abstain or is_conflict
    tp_err = sum(1 for r in records if ((not r["is_correct"]) or _must_not_accept(r)) and r["status"] in flagged_statuses)
    fp_err = sum(1 for r in records if (r["is_correct"] and not _must_not_accept(r)) and r["status"] in flagged_statuses)
    fn_err = sum(1 for r in records if ((not r["is_correct"]) or _must_not_accept(r)) and r["status"] not in flagged_statuses)
    err_prec = tp_err / (tp_err + fp_err) if (tp_err + fp_err) > 0 else (1.0 if fn_err == 0 else 0.0)
    err_rec = tp_err / (tp_err + fn_err) if (tp_err + fn_err) > 0 else 1.0
    err_f1 = (2 * err_prec * err_rec / (err_prec + err_rec)) if (err_prec + err_rec) > 0 else 0.0

    # Risk-coverage & calibration
    risks = [float(r["risk_score"]) for r in records]
    error_flags = [1 if ((not r["is_correct"]) or _must_not_accept(r)) else 0 for r in records]
    aurc, rc_curve = compute_aurc(risks, error_flags)
    ece = compute_ece([1.0 - rk for rk in risks], [1 - ef for ef in error_flags])

    # Per-field breakdown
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

    n_self_corr = sum(1 for r in records if r.get("self_corrected", False))
    n_self_corr_right = sum(1 for r in records if r.get("self_corrected", False) and r["is_correct"])

    return {
        "total_fields": total,
        "accepted_fields": len(accepted),
        "flagged_fields": len(flagged),
        "silent_errors": len(silent_errors),
        "silent_error_rate": round(len(silent_errors) / total, 5),
        "conditional_selective_risk": round(len(silent_errors) / len(accepted), 5) if accepted else 0.0,
        "selective_accuracy": round(1.0 - (len(silent_errors) / len(accepted)), 5) if accepted else 1.0,
        "automation_rate": round(len(accepted) / total, 5),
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
    }
