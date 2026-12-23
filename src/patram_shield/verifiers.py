"""Layer 2: Deterministic Indian checksum, schema, arithmetic, date, and clinical invariant verifiers."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from patram_shield.schemas import DocumentType, InvariantCheckResult

GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
VALID_INDIAN_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97"}

STRONG_HARD_INVARIANT_IDS = frozenset({
    "gst_arithmetic_total",
    "meter_units_difference",
    "cord_subtotal_tax_total",
    "haemoglobin_value_status_consistency",
})


def is_strong_hard_invariant(rule_id: str) -> bool:
    """Return True if rule_id is a strong cryptographic, algebraic, or cross-field hard invariant."""
    return rule_id.endswith("_mod36") or rule_id in STRONG_HARD_INVARIANT_IDS


def has_passed_strong_invariant_clean(field: str, invariants: List[InvariantCheckResult]) -> bool:
    """Return True iff `field` passed >=1 strong hard invariant and failed zero invariants."""
    involved = [inv for inv in invariants if field in inv.fields_involved]
    if not involved:
        return False
    if any(not inv.passed for inv in involved):
        return False
    return any(inv.passed and is_strong_hard_invariant(inv.rule_id) for inv in involved)


def compute_gstin_checksum(prefix14: str) -> str:
    """Compute official Indian GSTIN Mod-36 15th check character from the first 14 characters."""
    s = prefix14.strip().upper()
    if len(s) != 14:
        raise ValueError(f"Expected 14-char GSTIN prefix, got length {len(s)}")
    total = 0
    for idx, ch in enumerate(s):
        if ch not in GSTIN_CHARSET:
            raise ValueError(f"Invalid GSTIN character: {ch!r}")
        val = GSTIN_CHARSET.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    check_val = (36 - (total % 36)) % 36
    return GSTIN_CHARSET[check_val]


def validate_gstin(gstin: Any) -> Tuple[bool, str, Optional[str]]:
    """Validate 15-character Indian GSTIN format, state code, and Mod-36 checksum."""
    if gstin is None:
        return False, "GSTIN is null/missing.", None
    s = str(gstin).strip().upper().replace(" ", "")
    if not GSTIN_REGEX.match(s):
        return False, f"Invalid GSTIN syntax: {s!r} (expected 15-char Indian GSTIN).", None
    state_code = s[:2]
    if state_code not in VALID_INDIAN_STATE_CODES:
        return False, f"Invalid Indian GST state code {state_code!r} in {s}.", None
    expected = compute_gstin_checksum(s[:14])
    if s[14] != expected:
        return (
            False,
            f"GSTIN Mod-36 checksum mismatch for {s}: expected check char {expected!r}, got {s[14]!r}.",
            s[:14] + expected,
        )
    return True, f"Valid GSTIN (state {state_code}, Mod-36 checksum {expected} verified).", s


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a", "na", "unknown"}:
        return None
    cleaned = re.sub(r"[₹$,\s]|INR|Rs\.?|kWh|g/dL|mg/dL|%", "", s, flags=re.IGNORECASE)
    try:
        return float(cleaned)
    except ValueError:
        return None


def _to_int(val: Any) -> Optional[int]:
    f = _to_float(val)
    if f is None:
        return None
    if abs(f - round(f)) <= 1e-6:
        return int(round(f))
    return None


def _to_date(val: Any) -> Optional[date]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a"}:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m_dmy = re.match(r"^(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})$", s)
    if m_dmy:
        try:
            return date(int(m_dmy.group(3)), int(m_dmy.group(2)), int(m_dmy.group(1)))
        except ValueError:
            return None
    return None


def _verify_gst_invoice(values: Dict[str, Any]) -> List[InvariantCheckResult]:
    checks: List[InvariantCheckResult] = []

    # 1. Seller & Buyer GSTIN Mod-36 checksums
    for f in ("seller_gstin", "buyer_gstin"):
        if values.get(f) is not None:
            ok, msg, exp = validate_gstin(values.get(f))
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{f}_mod36",
                    passed=ok,
                    severity="error",
                    fields_involved=[f],
                    message=msg,
                    expected_value=exp,
                    observed_value=values.get(f),
                )
            )

    if values.get("seller_gstin") and values.get("buyer_gstin"):
        same = str(values["seller_gstin"]).strip().upper() == str(values["buyer_gstin"]).strip().upper()
        checks.append(
            InvariantCheckResult(
                rule_id="gstin_distinct",
                passed=not same,
                severity="error",
                fields_involved=["seller_gstin", "buyer_gstin"],
                message="Seller and buyer GSTINs are distinct." if not same else "Seller and buyer GSTINs are identical (likely copy error).",
                observed_value=[values["seller_gstin"], values["buyer_gstin"]],
            )
        )

    # 2. Date ordering
    inv_dt = _to_date(values.get("invoice_date"))
    due_dt = _to_date(values.get("due_date"))
    if values.get("invoice_date") is not None and inv_dt is None:
        checks.append(
            InvariantCheckResult(
                rule_id="invoice_date_format",
                passed=False,
                severity="error",
                fields_involved=["invoice_date"],
                message=f"Unparseable invoice_date: {values.get('invoice_date')!r}",
            )
        )
    if values.get("due_date") is not None and due_dt is None:
        checks.append(
            InvariantCheckResult(
                rule_id="due_date_format",
                passed=False,
                severity="error",
                fields_involved=["due_date"],
                message=f"Unparseable due_date: {values.get('due_date')!r}",
            )
        )
    if inv_dt and due_dt:
        ok = due_dt >= inv_dt
        checks.append(
            InvariantCheckResult(
                rule_id="invoice_due_date_order",
                passed=ok,
                severity="error",
                fields_involved=["invoice_date", "due_date"],
                message="due_date >= invoice_date verified." if ok else f"due_date ({due_dt}) precedes invoice_date ({inv_dt}).",
                observed_value={"invoice_date": str(inv_dt), "due_date": str(due_dt)},
            )
        )

    # 3. Arithmetic sum invariant: subtotal + cgst + sgst == grand_total
    sub = _to_float(values.get("subtotal"))
    cgst = _to_float(values.get("cgst_amount"))
    sgst = _to_float(values.get("sgst_amount"))
    total = _to_float(values.get("grand_total"))

    for fname, fval in [("subtotal", sub), ("cgst_amount", cgst), ("sgst_amount", sgst), ("grand_total", total)]:
        if values.get(fname) is not None and fval is None:
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{fname}_numeric",
                    passed=False,
                    severity="error",
                    fields_involved=[fname],
                    message=f"Field {fname} is not numeric: {values.get(fname)!r}",
                )
            )
        elif fval is not None and fval < 0:
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{fname}_non_negative",
                    passed=False,
                    severity="error",
                    fields_involved=[fname],
                    message=f"Field {fname} is negative ({fval}).",
                )
            )

    if cgst is not None and sgst is not None:
        sym_ok = abs(cgst - sgst) <= max(0.50, 0.01 * max(cgst, sgst, 1.0))
        checks.append(
            InvariantCheckResult(
                rule_id="gst_cgst_sgst_symmetry",
                passed=sym_ok,
                severity="error",
                fields_involved=["cgst_amount", "sgst_amount"],
                message=(
                    f"CGST ({cgst:.2f}) matches SGST ({sgst:.2f})."
                    if sym_ok
                    else f"CGST ({cgst:.2f}) != SGST ({sgst:.2f}); intra-state GST split should match."
                ),
                expected_value=cgst,
                observed_value=sgst,
            )
        )

    if sub is not None and cgst is not None and sgst is not None and total is not None:
        expected_total = round(sub + cgst + sgst, 2)
        tol = max(0.50, 0.002 * max(abs(expected_total), 1.0))
        sum_ok = abs(expected_total - total) <= tol
        checks.append(
            InvariantCheckResult(
                rule_id="gst_arithmetic_total",
                passed=sum_ok,
                severity="error",
                fields_involved=["subtotal", "cgst_amount", "sgst_amount", "grand_total"],
                message=(
                    f"Subtotal ({sub:.2f}) + CGST ({cgst:.2f}) + SGST ({sgst:.2f}) = {expected_total:.2f} matches grand_total ({total:.2f})."
                    if sum_ok
                    else f"Arithmetic mismatch: {sub:.2f} + {cgst:.2f} + {sgst:.2f} = {expected_total:.2f}, but extracted grand_total is {total:.2f}."
                ),
                expected_value=expected_total,
                observed_value=total,
            )
        )

    # 4. Line item count positive integer
    lic = _to_int(values.get("line_item_count"))
    if values.get("line_item_count") is not None:
        ok = lic is not None and 1 <= lic <= 200
        checks.append(
            InvariantCheckResult(
                rule_id="line_item_count_valid",
                passed=ok,
                severity="error",
                fields_involved=["line_item_count"],
                message=f"line_item_count={lic} valid." if ok else f"Invalid line_item_count: {values.get('line_item_count')!r}.",
            )
        )

    return checks


def _verify_electricity_bill(values: Dict[str, Any]) -> List[InvariantCheckResult]:
    checks: List[InvariantCheckResult] = []

    b_dt = _to_date(values.get("bill_date"))
    d_dt = _to_date(values.get("due_date"))
    if b_dt and d_dt:
        ok = d_dt >= b_dt
        checks.append(
            InvariantCheckResult(
                rule_id="bill_due_date_order",
                passed=ok,
                severity="error",
                fields_involved=["bill_date", "due_date"],
                message="due_date >= bill_date verified." if ok else f"due_date ({d_dt}) precedes bill_date ({b_dt}).",
            )
        )

    prev_r = _to_float(values.get("previous_reading"))
    pres_r = _to_float(values.get("present_reading"))
    units = _to_float(values.get("units_consumed"))
    payable = _to_float(values.get("amount_payable"))

    if prev_r is not None and pres_r is not None:
        mono_ok = pres_r >= prev_r
        checks.append(
            InvariantCheckResult(
                rule_id="meter_reading_monotonic",
                passed=mono_ok,
                severity="error",
                fields_involved=["previous_reading", "present_reading"],
                message=(
                    f"present_reading ({pres_r}) >= previous_reading ({prev_r})."
                    if mono_ok
                    else f"Meter rollover/read error: present ({pres_r}) < previous ({prev_r})."
                ),
            )
        )

    if prev_r is not None and pres_r is not None and units is not None:
        expected_units = round(pres_r - prev_r, 2)
        diff_ok = abs(expected_units - units) <= 1.0
        checks.append(
            InvariantCheckResult(
                rule_id="meter_units_difference",
                passed=diff_ok,
                severity="error",
                fields_involved=["previous_reading", "present_reading", "units_consumed"],
                message=(
                    f"present ({pres_r}) - previous ({prev_r}) = {expected_units} matches units_consumed ({units})."
                    if diff_ok
                    else f"Meter math mismatch: {pres_r} - {prev_r} = {expected_units}, but units_consumed={units}."
                ),
                expected_value=expected_units,
                observed_value=units,
            )
        )

    if payable is not None:
        pos_ok = payable > 0
        checks.append(
            InvariantCheckResult(
                rule_id="amount_payable_positive",
                passed=pos_ok,
                severity="error",
                fields_involved=["amount_payable"],
                message="amount_payable > 0 verified." if pos_ok else f"Invalid non-positive amount_payable ({payable}).",
            )
        )

    if payable is not None and units is not None and units >= 20:
        eff_rate = payable / units
        rate_ok = 1.5 <= eff_rate <= 35.0
        checks.append(
            InvariantCheckResult(
                rule_id="effective_tariff_plausibility",
                passed=rate_ok,
                severity="warning",
                fields_involved=["units_consumed", "amount_payable"],
                message=(
                    f"Effective tariff Rs.{eff_rate:.2f}/kWh within plausible Indian slab bounds [1.5, 35.0]."
                    if rate_ok
                    else f"Implausible effective tariff Rs.{eff_rate:.2f}/kWh (payable={payable}, units={units})."
                ),
                observed_value=round(eff_rate, 2),
            )
        )

    return checks


def _verify_lab_report(values: Dict[str, Any]) -> List[InvariantCheckResult]:
    checks: List[InvariantCheckResult] = []

    s_dt = _to_date(values.get("sample_date"))
    r_dt = _to_date(values.get("report_date"))
    if s_dt and r_dt:
        ok = r_dt >= s_dt
        checks.append(
            InvariantCheckResult(
                rule_id="lab_report_date_order",
                passed=ok,
                severity="error",
                fields_involved=["sample_date", "report_date"],
                message="report_date >= sample_date verified." if ok else f"report_date ({r_dt}) precedes sample_date ({s_dt}).",
            )
        )

    bounds = {
        "haemoglobin_g_dl": (2.0, 25.0),
        "fasting_glucose_mg_dl": (20.0, 900.0),
        "hba1c_pct": (2.5, 20.0),
    }
    parsed: Dict[str, Optional[float]] = {}
    for fname, (lo, hi) in bounds.items():
        v = _to_float(values.get(fname))
        parsed[fname] = v
        if values.get(fname) is not None:
            ok = v is not None and lo <= v <= hi
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{fname}_physiological_range",
                    passed=ok,
                    severity="error",
                    fields_involved=[fname],
                    message=(
                        f"{fname}={v} within physiological bounds [{lo}, {hi}]."
                        if ok
                        else f"Implausible physiological value for {fname}: {values.get(fname)!r} (expected [{lo}, {hi}])."
                    ),
                )
            )

    # Haemoglobin numeric vs clinical status consistency (ref range: 12.0 - 17.5 g/dL)
    hb = parsed.get("haemoglobin_g_dl")
    raw_status = values.get("haemoglobin_status")
    if raw_status is not None:
        st = str(raw_status).strip().upper()
        valid_enum = st in {"LOW", "NORMAL", "HIGH"}
        checks.append(
            InvariantCheckResult(
                rule_id="haemoglobin_status_enum",
                passed=valid_enum,
                severity="error",
                fields_involved=["haemoglobin_status"],
                message=f"haemoglobin_status={st} valid." if valid_enum else f"Invalid haemoglobin_status: {raw_status!r}.",
            )
        )
        if valid_enum and hb is not None:
            expected_status = "LOW" if hb < 12.0 else ("HIGH" if hb > 17.5 else "NORMAL")
            consistent = st == expected_status
            checks.append(
                InvariantCheckResult(
                    rule_id="haemoglobin_value_status_consistency",
                    passed=consistent,
                    severity="error",
                    fields_involved=["haemoglobin_g_dl", "haemoglobin_status"],
                    message=(
                        f"Haemoglobin {hb} g/dL consistent with printed status {st}."
                        if consistent
                        else f"Clinical contradiction: Haemoglobin {hb} g/dL implies {expected_status} (ref 12.0-17.5), but status says {st}."
                    ),
                    expected_value=expected_status,
                    observed_value=st,
                )
            )

    return checks


def _verify_cord_receipt(values: Dict[str, Any]) -> List[InvariantCheckResult]:
    checks: List[InvariantCheckResult] = []
    sub = _to_float(values.get("subtotal"))
    tax = _to_float(values.get("tax"))
    total = _to_float(values.get("total"))

    if total is not None:
        checks.append(
            InvariantCheckResult(
                rule_id="cord_total_positive",
                passed=total > 0,
                severity="error",
                fields_involved=["total"],
                message="Receipt total > 0 verified." if total > 0 else f"Invalid total={total}.",
            )
        )

    if sub is not None and tax is not None and total is not None:
        exp = round(sub + tax, 2)
        tol = max(1.0, 0.02 * max(abs(total), 1.0))
        ok = abs(exp - total) <= tol
        checks.append(
            InvariantCheckResult(
                rule_id="cord_subtotal_tax_total",
                passed=ok,
                severity="error",
                fields_involved=["subtotal", "tax", "total"],
                message=(
                    f"subtotal ({sub}) + tax ({tax}) = {exp} matches total ({total})."
                    if ok
                    else f"Receipt math mismatch: {sub} + {tax} = {exp}, observed total = {total}."
                ),
                expected_value=exp,
                observed_value=total,
            )
        )
    elif sub is not None and total is not None:
        ok = total + 1e-6 >= sub * 0.85
        checks.append(
            InvariantCheckResult(
                rule_id="cord_total_vs_subtotal",
                passed=ok,
                severity="warning",
                fields_involved=["subtotal", "total"],
                message="total consistent with subtotal." if ok else f"total ({total}) unusually below subtotal ({sub}).",
            )
        )
    return checks


def run_deterministic_verifiers(
    doc_type: DocumentType,
    values: Dict[str, Any],
) -> List[InvariantCheckResult]:
    """Execute all Layer 2 deterministic checksum, schema, arithmetic, and clinical checks."""
    if doc_type == DocumentType.GST_INVOICE:
        return _verify_gst_invoice(values)
    if doc_type == DocumentType.ELECTRICITY_BILL:
        return _verify_electricity_bill(values)
    if doc_type == DocumentType.LAB_REPORT:
        return _verify_lab_report(values)
    if doc_type == DocumentType.CORD_RECEIPT:
        return _verify_cord_receipt(values)
    return []
