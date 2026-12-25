"""Unit tests for Layer 4 Conditional LTT / Clopper-Pearson + Split Conformal Risk Control and Track 3 metrics."""

import numpy as np

from patram_shield.conformal import (
    ConformalRiskController,
    clopper_pearson_upper,
    compute_aurc,
    compute_ece,
    compute_evaluation_metrics,
    compute_field_risk,
    wilson_ci_95,
)
from patram_shield.schemas import EscalationTrace, InvariantCheckResult, ScanQualityReport, TokenConfidence


def test_conformal_risk_control_bounds_empirical_ser(tmp_path):
    rng = np.random.default_rng(42)
    n_cal = 1000
    r_cal = rng.uniform(0.0, 1.0, size=n_cal)
    p_err_cal = np.clip((r_cal ** 2) * 0.7, 0.0, 1.0)
    e_cal = (rng.uniform(0.0, 1.0, size=n_cal) < p_err_cal).astype(int)

    ctrl = ConformalRiskController()
    fitted = ctrl.fit(r_cal, e_cal, alphas=(0.01, 0.02, 0.05, 0.10))
    assert ctrl.is_calibrated is True
    assert fitted["0.01"] <= fitted["0.02"] <= fitted["0.05"] <= fitted["0.1"]

    n_test = 2000
    r_test = rng.uniform(0.0, 1.0, size=n_test)
    e_test = (rng.uniform(0.0, 1.0, size=n_test) < np.clip((r_test ** 2) * 0.7, 0.0, 1.0)).astype(int)

    for alpha in (0.01, 0.05, 0.10):
        tau = ctrl.threshold_for_alpha(alpha)
        emp_ser = float(np.mean((r_test <= tau) & (e_test == 1)))
        assert emp_ser <= alpha + 0.012

    p = tmp_path / "crc.json"
    ctrl.save(p)
    reloaded = ConformalRiskController.load(p)
    assert reloaded.thresholds == ctrl.thresholds
    assert reloaded.n_cal == n_cal


def test_conditional_ltt_calibration():
    rng = np.random.default_rng(123)
    # 2,000 calibration points: 1,400 clean low-risk (0.0-0.12) with 0.1% error, 600 noisy high-risk (0.4-0.98) with 40% error
    r_low = rng.uniform(0.0, 0.12, size=1400)
    e_low = (rng.uniform(0.0, 1.0, size=1400) < 0.001).astype(int)
    r_hi = rng.uniform(0.40, 0.98, size=600)
    e_hi = (rng.uniform(0.0, 1.0, size=600) < 0.40).astype(int)
    r_cal = np.concatenate([r_low, r_hi])
    e_cal = np.concatenate([e_low, e_hi])

    ctrl = ConformalRiskController()
    ltt = ctrl.fit_conditional(r_cal, e_cal, epsilons=(0.01, 0.02, 0.05), delta=0.05)
    assert ctrl.calibration_mode == "conditional_ltt"
    assert ltt["0.01"] > 0.05
    assert ltt["0.01"] <= ltt["0.02"] <= ltt["0.05"]

    # Check Clopper-Pearson upper bound monotonic & exact for k=0
    ub0 = clopper_pearson_upper(0, 300, delta=0.05)
    assert 0.009 < ub0 < 0.011  # ~3/300 = 0.01
    lo, hi = wilson_ci_95(99, 100)
    assert 0.94 < lo < 0.99 and hi <= 1.0


def test_invariant_verified_risk_discount_and_self_corrected_credit():
    scan = ScanQualityReport(
        width=920,
        height=1200,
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

    sc_esc = EscalationTrace(triggered=True, outcome="self_corrected")
    sc_risk = compute_field_risk(mid_conf, gstin_passed, scan, sc_esc)
    assert sc_risk <= verified_risk
    assert sc_risk < 0.05


def test_aurc_ece_and_track3_metrics():
    risks = [0.05, 0.10, 0.15, 0.85, 0.95]
    errors = [0, 0, 0, 1, 1]
    aurc, curve = compute_aurc(risks, errors)
    assert aurc < 0.15
    assert len(curve) == 5

    ece = compute_ece([0.95, 0.90, 0.85, 0.15, 0.05], [1, 1, 1, 0, 0])
    assert 0.0 <= ece <= 0.2

    records = [
        {"doc_id": "d1", "category": "clean", "field": "subtotal", "status": "AUTO_ACCEPT", "risk_score": 0.05, "is_correct": True, "should_abstain": False, "self_corrected": False},
        {"doc_id": "d1", "category": "clean", "field": "grand_total", "status": "SELF_CORRECTED", "risk_score": 0.12, "is_correct": True, "should_abstain": False, "self_corrected": True},
        {"doc_id": "d2", "category": "abstention", "field": "seller_gstin", "status": "ABSTAINED", "risk_score": 0.98, "is_correct": True, "should_abstain": True, "self_corrected": False},
        {"doc_id": "d2", "category": "abstention", "field": "due_date", "status": "FLAG_REVIEW", "risk_score": 0.88, "is_correct": False, "should_abstain": False, "self_corrected": False},
        {"doc_id": "d2", "category": "abstention", "field": "invoice_number", "status": "FLAG_REVIEW", "risk_score": 0.35, "is_correct": True, "should_abstain": False, "self_corrected": False},
    ]
    m = compute_evaluation_metrics(records)
    assert m["wrong_among_accepted"] == 0
    assert m["accepted_accuracy"] == 1.0
    assert m["accepted_rate"] == 0.4
    assert m["review_rate"] == 0.4
    assert m["abstain_rate"] == 0.2
    assert m["doc_straight_through_rate"] == 0.5
    assert "clean" in m["per_category"] and "abstention" in m["per_category"]
