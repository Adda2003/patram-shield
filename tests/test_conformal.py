"""Unit tests for Layer 4 Split Conformal Risk Control and selective-prediction metrics."""

import numpy as np

from patram_shield.conformal import (
    ConformalRiskController,
    compute_aurc,
    compute_ece,
    compute_evaluation_metrics,
    compute_field_risk,
)
from patram_shield.schemas import EscalationTrace, InvariantCheckResult, ScanQualityReport, TokenConfidence


def test_conformal_risk_control_bounds_empirical_ser(tmp_path):
    rng = np.random.default_rng(42)
    # Generate 1000 calibration points where higher risk strongly correlates with error
    n_cal = 1000
    r_cal = rng.uniform(0.0, 1.0, size=n_cal)
    p_err_cal = np.clip((r_cal ** 2) * 0.7, 0.0, 1.0)
    e_cal = (rng.uniform(0.0, 1.0, size=n_cal) < p_err_cal).astype(int)

    ctrl = ConformalRiskController()
    fitted = ctrl.fit(r_cal, e_cal, alphas=(0.01, 0.02, 0.05, 0.10))
    assert ctrl.is_calibrated is True
    assert fitted["0.01"] <= fitted["0.02"] <= fitted["0.05"] <= fitted["0.1"]

    # Held-out test draw from identical distribution
    n_test = 2000
    r_test = rng.uniform(0.0, 1.0, size=n_test)
    e_test = (rng.uniform(0.0, 1.0, size=n_test) < np.clip((r_test ** 2) * 0.7, 0.0, 1.0)).astype(int)

    for alpha in (0.01, 0.05, 0.10):
        tau = ctrl.threshold_for_alpha(alpha)
        emp_ser = float(np.mean((r_test <= tau) & (e_test == 1)))
        assert emp_ser <= alpha + 0.012  # finite-sample tolerance on single draw

    # Persistence round-trip
    p = tmp_path / "crc.json"
    ctrl.save(p)
    reloaded = ConformalRiskController.load(p)
    assert reloaded.thresholds == ctrl.thresholds
    assert reloaded.n_cal == n_cal


def test_invariant_verified_risk_discount_and_self_corrected_credit():
    scan = ScanQualityReport(
        width=1100,
        height=1450,
        blur_score=400.0,
        contrast_score=0.95,
        clipping_fraction=0.05,
        ink_density=0.08,
        estimated_skew_deg=0.0,
        quality_score=0.98,
        is_unreadable=False,
    )
    mid_conf = TokenConfidence(
        min_token_prob=0.65,
        geo_mean_prob=0.88,
        mean_entropy=0.45,
        min_top1_top2_margin=0.30,
        num_tokens=6,
        source="whitebox_logprobs",
    )
    no_esc = EscalationTrace(triggered=False, outcome="not_needed")

    unverified_risk = compute_field_risk(mid_conf, [], scan, no_esc)
    gstin_passed = [
        InvariantCheckResult(
            rule_id="seller_gstin_mod36",
            passed=True,
            severity="error",
            fields_involved=["seller_gstin"],
            message="Valid GSTIN Mod-36 checksum.",
        )
    ]
    verified_risk = compute_field_risk(mid_conf, gstin_passed, scan, no_esc)
    assert verified_risk < unverified_risk * 0.45

    # Self-corrected with passing strong invariant receives extra verified credit
    sc_esc = EscalationTrace(triggered=True, outcome="self_corrected")
    sc_risk = compute_field_risk(mid_conf, gstin_passed, scan, sc_esc)
    assert sc_risk <= verified_risk
    assert sc_risk < 0.05


def test_aurc_ece_and_separated_abstention_vs_error_detection_f1():
    # Perfect risk ranking: all errors have higher risk than all correct predictions
    risks = [0.05, 0.10, 0.15, 0.85, 0.95]
    errors = [0, 0, 0, 1, 1]
    aurc, curve = compute_aurc(risks, errors)
    assert aurc < 0.15
    assert len(curve) == 5

    ece = compute_ece([0.95, 0.90, 0.85, 0.15, 0.05], [1, 1, 1, 0, 0])
    assert 0.0 <= ece <= 0.2

    records = [
        {"field": "subtotal", "status": "AUTO_ACCEPT", "risk_score": 0.05, "is_correct": True, "should_abstain": False, "self_corrected": False},
        {"field": "grand_total", "status": "SELF_CORRECTED", "risk_score": 0.12, "is_correct": True, "should_abstain": False, "self_corrected": True},
        {"field": "seller_gstin", "status": "ABSTAINED", "risk_score": 0.98, "is_correct": True, "should_abstain": True, "self_corrected": False},
        {"field": "due_date", "status": "FLAG_REVIEW", "risk_score": 0.88, "is_correct": False, "should_abstain": False, "self_corrected": False},
        # Conservative conformal FLAG_REVIEW on an answerable correct field must NOT penalize abstention_f1
        {"field": "invoice_number", "status": "FLAG_REVIEW", "risk_score": 0.35, "is_correct": True, "should_abstain": False, "self_corrected": False},
    ]
    m = compute_evaluation_metrics(records)
    assert m["silent_errors"] == 0
    assert m["silent_error_rate"] == 0.0
    assert m["selective_accuracy"] == 1.0
    assert m["automation_rate"] == 0.4
    assert m["abstention_precision"] == 1.0
    assert m["abstention_recall"] == 1.0
    assert m["abstention_f1"] == 1.0
    # Error-detection F1 evaluates {FLAG_REVIEW, ABSTAINED} against errors/abstentions: TP=2, FP=1, FN=0 -> prec=2/3, rec=1.0, f1=0.8
    assert abs(m["error_detection_precision"] - (2.0 / 3.0)) < 1e-3
    assert m["error_detection_recall"] == 1.0
    assert abs(m["error_detection_f1"] - 0.8) < 1e-3
    assert m["self_corrected_accurate_count"] == 1
