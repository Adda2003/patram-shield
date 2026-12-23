"""Unit tests for Layer 2 deterministic verifiers (GSTIN Mod-36, arithmetic, electricity, lab, CORD)."""

from patram_shield.schemas import DocumentType
from patram_shield.verifiers import compute_gstin_checksum, run_deterministic_verifiers, validate_gstin


def test_gstin_mod36_valid_and_corrupted():
    prefix = "29ABCDE1234F1Z"
    chk = compute_gstin_checksum(prefix)
    valid_gstin = prefix + chk
    ok, msg, canonical = validate_gstin(valid_gstin)
    assert ok is True
    assert canonical == valid_gstin

    # Flip last check digit -> must fail deterministically
    bad_chk = "0" if chk != "0" else "1"
    bad_gstin = prefix + bad_chk
    ok_bad, msg_bad, suggested = validate_gstin(bad_gstin)
    assert ok_bad is False
    assert "checksum mismatch" in msg_bad.lower()
    assert suggested == valid_gstin

    # Invalid state code 99 -> must fail
    bad_state_prefix = "99ABCDE1234F1Z"
    ok_state, _, _ = validate_gstin(bad_state_prefix + compute_gstin_checksum(bad_state_prefix))
    assert ok_state is False


def test_gst_invoice_invariants_pass_and_catch_tampered_total():
    s_gstin = "27ABCDE1234F1Z" + compute_gstin_checksum("27ABCDE1234F1Z")
    b_gstin = "27PQRST5678G1Z" + compute_gstin_checksum("27PQRST5678G1Z")
    good = {
        "invoice_number": "INV-1",
        "invoice_date": "2026-10-01",
        "due_date": "2026-10-31",
        "seller_gstin": s_gstin,
        "buyer_gstin": b_gstin,
        "subtotal": 10000.0,
        "cgst_amount": 900.0,
        "sgst_amount": 900.0,
        "grand_total": 11800.0,
        "line_item_count": 3,
    }
    checks = run_deterministic_verifiers(DocumentType.GST_INVOICE, good)
    assert all(c.passed for c in checks)

    tampered = dict(good, grand_total=12400.0)
    t_checks = run_deterministic_verifiers(DocumentType.GST_INVOICE, tampered)
    failed_ids = {c.rule_id for c in t_checks if not c.passed}
    assert "gst_arithmetic_total" in failed_ids


def test_electricity_bill_meter_math_and_tariff():
    good = {
        "bill_date": "2026-08-01",
        "due_date": "2026-08-18",
        "previous_reading": 12000.0,
        "present_reading": 12400.0,
        "units_consumed": 400.0,
        "amount_payable": 3100.0,
    }
    assert all(c.passed for c in run_deterministic_verifiers(DocumentType.ELECTRICITY_BILL, good))

    bad = dict(good, units_consumed=520.0)
    failed = {c.rule_id for c in run_deterministic_verifiers(DocumentType.ELECTRICITY_BILL, bad) if not c.passed}
    assert "meter_units_difference" in failed


def test_lab_report_physiological_bounds_and_flag_contradiction():
    good = {
        "sample_date": "2026-09-10",
        "report_date": "2026-09-11",
        "haemoglobin_g_dl": 14.2,
        "fasting_glucose_mg_dl": 94.0,
        "hba1c_pct": 5.4,
        "haemoglobin_status": "NORMAL",
    }
    assert all(c.passed for c in run_deterministic_verifiers(DocumentType.LAB_REPORT, good))

    contradiction = dict(good, haemoglobin_g_dl=7.6, haemoglobin_status="NORMAL")
    failed = {c.rule_id for c in run_deterministic_verifiers(DocumentType.LAB_REPORT, contradiction) if not c.passed}
    assert "haemoglobin_value_status_consistency" in failed

    impossible = dict(good, haemoglobin_g_dl=68.0)
    failed_imp = {c.rule_id for c in run_deterministic_verifiers(DocumentType.LAB_REPORT, impossible) if not c.passed}
    assert "haemoglobin_g_dl_physiological_range" in failed_imp


def test_cord_receipt_arithmetic():
    good = {"subtotal": 50000.0, "tax": 5000.0, "total": 55000.0, "line_item_count": 4}
    assert all(c.passed for c in run_deterministic_verifiers(DocumentType.CORD_RECEIPT, good))

    bad = {"subtotal": 50000.0, "tax": 5000.0, "total": 62000.0, "line_item_count": 4}
    failed = {c.rule_id for c in run_deterministic_verifiers(DocumentType.CORD_RECEIPT, bad) if not c.passed}
    assert "cord_subtotal_tax_total" in failed
