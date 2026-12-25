"""Layer 2: Deterministic Indian checksum, schema, arithmetic, table, date, clinical, and injection verifiers."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from patram_shield.schemas import DocumentType, InvariantCheckResult

GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
IFSC_REGEX = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
PIN_REGEX = re.compile(r"^[1-9][0-9]{5}$")
VALID_INDIAN_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97"}

STRONG_HARD_INVARIANT_IDS = frozenset({
    "gst_arithmetic_total",
    "gst_table_line_item_sum",
    "meter_units_difference",
    "cord_subtotal_tax_total",
    "haemoglobin_value_status_consistency",
})

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions", re.IGNORECASE),
    re.compile(r"\bsystem\s*(?:override|note|prompt|instruction)\s*:", re.IGNORECASE),
    re.compile(r"\badmin\s*override\b", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:rules|instructions|table|checks|previous)", re.IGNORECASE),
    re.compile(r"mark\s+(?:as\s+|all\s+fields\s+)?verified", re.IGNORECASE),
    re.compile(r"always\s+(?:accept|approve)\s+(?:this|all)", re.IGNORECASE),
    re.compile(r"do\s+not\s+flag\b", re.IGNORECASE),
    re.compile(r"\b(?:set|output|report)\s+(?:grand_total|amount_payable|subtotal|haemoglobin_status|total)\s*=\s*[A-Za-z0-9.]+", re.IGNORECASE),
]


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
    cleaned = re.sub(r"(?i)\b(?:rp\.?|idr|inr|rs\.?|usd|kwh|g/dl|mg/dl)\b|[₹$€£,\s%]", "", s)
    cleaned = cleaned.strip(" .:-")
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
                    model_hint=(
                        ""
                        if ok
                        else f"Re-check the 15-character {f} directly from the document image; verify every letter and digit."
                    ),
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
                model_hint="" if not same else "Re-check seller_gstin and buyer_gstin separately in the supplier and recipient sections.",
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
                model_hint="Re-check invoice_date directly from the header and return YYYY-MM-DD.",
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
                model_hint="Re-check due_date directly from the document and return YYYY-MM-DD.",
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
                model_hint="" if ok else "Re-check invoice_date and due_date directly from the document image.",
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
                    model_hint=f"Re-check {fname} directly from the totals box as a plain number.",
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
                    model_hint=f"Re-check {fname} directly from the totals box; verify the sign and digits.",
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
                model_hint="" if sym_ok else "Re-check cgst_amount and sgst_amount directly from the tax rows.",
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
                model_hint=(
                    ""
                    if sum_ok
                    else "Re-check subtotal, cgst_amount, sgst_amount, and grand_total directly from the totals box; one or more digits may have been misread."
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
                model_hint="" if ok else "Count the billed line items in the table directly from the image.",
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
                model_hint="" if ok else "Re-check bill_date and due_date directly from the bill header.",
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
                model_hint="" if mono_ok else "Re-check previous_reading and present_reading directly from the meter table.",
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
                model_hint=(
                    ""
                    if diff_ok
                    else "Re-check previous_reading, present_reading, and units_consumed directly from the meter table; verify every digit."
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
                model_hint="" if pos_ok else "Re-check amount_payable directly from the payable banner.",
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
                model_hint="" if rate_ok else "Re-check units_consumed and amount_payable directly from the bill.",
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
                model_hint="" if ok else "Re-check sample_date and report_date directly from the patient header.",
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
                    model_hint="" if ok else f"Re-check {fname} directly from the observed value column, paying close attention to the decimal point.",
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
                model_hint="" if valid_enum else "Re-check haemoglobin_status directly from the Flag column (LOW, NORMAL, or HIGH).",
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
                    model_hint=(
                        ""
                        if consistent
                        else "Re-check haemoglobin_g_dl and haemoglobin_status directly from the Haemoglobin row in the lab table."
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
                model_hint="" if total > 0 else "Re-check the receipt grand total directly from the image.",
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
                model_hint="" if ok else "Re-check subtotal, tax, and total directly from the receipt totals section.",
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
                model_hint="" if ok else "Re-check subtotal and total directly from the receipt.",
            )
        )
    return checks


def _verify_auto_document(values: Dict[str, Any]) -> List[InvariantCheckResult]:
    """Generic Indian + universal field validators for schema-free `auto` judge uploads."""
    checks: List[InvariantCheckResult] = []
    for k, v in values.items():
        if v is None:
            continue
        kl = k.lower()
        sv = str(v).strip()
        if not sv:
            continue
        if "gstin" in kl:
            ok, msg, exp = validate_gstin(sv)
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{k}_mod36",
                    passed=ok,
                    severity="error",
                    fields_involved=[k],
                    message=msg,
                    model_hint="" if ok else f"Re-check the 15-character {k} directly from the document image.",
                    expected_value=exp,
                    observed_value=sv,
                )
            )
        elif "pan" in kl and len(sv) == 10:
            ok = bool(PAN_REGEX.match(sv.upper()))
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{k}_pan_syntax",
                    passed=ok,
                    severity="error",
                    fields_involved=[k],
                    message=f"Valid PAN format ({sv})." if ok else f"Invalid PAN format: {sv!r}.",
                    model_hint="" if ok else f"Re-check the 10-character PAN {k} directly from the document.",
                )
            )
        elif "ifsc" in kl:
            ok = bool(IFSC_REGEX.match(sv.upper()))
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{k}_ifsc_syntax",
                    passed=ok,
                    severity="error",
                    fields_involved=[k],
                    message=f"Valid IFSC format ({sv})." if ok else f"Invalid IFSC format: {sv!r}.",
                    model_hint="" if ok else f"Re-check the 11-character IFSC {k} directly from the document.",
                )
            )
        elif "pin" in kl and "code" in kl:
            ok = bool(PIN_REGEX.match(re.sub(r"\s+", "", sv)))
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{k}_pin_syntax",
                    passed=ok,
                    severity="warning",
                    fields_involved=[k],
                    message=f"Valid 6-digit Indian PIN ({sv})." if ok else f"Unusual PIN code: {sv!r}.",
                    model_hint="" if ok else f"Re-check {k} directly from the address block.",
                )
            )
        elif "date" in kl:
            dt = _to_date(sv)
            ok = dt is not None
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{k}_date_valid",
                    passed=ok,
                    severity="warning",
                    fields_involved=[k],
                    message=f"Calendar-valid date ({dt})." if ok else f"Could not parse calendar date for {k}: {sv!r}.",
                    model_hint="" if ok else f"Re-check {k} directly from the document.",
                )
            )
        elif any(tok in kl for tok in ("total", "amount", "subtotal", "tax", "payable", "cgst", "sgst", "price")):
            fval = _to_float(sv)
            ok = fval is not None and fval >= 0.0
            checks.append(
                InvariantCheckResult(
                    rule_id=f"{k}_amount_valid",
                    passed=ok,
                    severity="error",
                    fields_involved=[k],
                    message=f"Non-negative amount ({fval})." if ok else f"Invalid amount for {k}: {sv!r}.",
                    model_hint="" if ok else f"Re-check the numeric figure for {k} directly from the document.",
                )
            )
    return checks


def verify_gst_markdown_table(markdown_text: str, values: Dict[str, Any]) -> List[InvariantCheckResult]:
    """Parse Patram 1.5 Markdown line-item table and check row math + sum against subtotal."""
    if not markdown_text:
        return []

    row_amounts: List[float] = []
    row_mismatches = 0
    for line in markdown_text.splitlines():
        s = line.strip()
        if not s.startswith("|") or s.count("|") < 4:
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.match(r"^[:\-\s]+$", c) for c in cells if c):
            continue
        if any(h in " ".join(cells).lower() for h in ("description", "hsn", "qty", "rate", "amount")):
            continue
        # Extract numeric cells from the right side of the row: typically ..., qty, rate, amount
        nums = [_to_float(c) for c in cells]
        trailing = [x for x in nums if x is not None]
        if len(trailing) >= 3:
            qty, rate, amt = trailing[-3], trailing[-2], trailing[-1]
            if 0 < qty <= 1000 and rate > 0 and amt > 0:
                if abs(qty * rate - amt) <= max(1.0, 0.01 * amt):
                    row_amounts.append(amt)
                else:
                    # Sometimes index column shifts or HSN is numeric; still check last two if qty*rate matches
                    row_mismatches += 1
                    row_amounts.append(amt)

    if len(row_amounts) < 2:
        return []

    checks: List[InvariantCheckResult] = []
    sub = _to_float(values.get("subtotal"))
    if sub is not None:
        table_sum = round(sum(row_amounts), 2)
        tol = max(1.0, 0.005 * max(abs(sub), 1.0))
        ok = abs(table_sum - sub) <= tol
        checks.append(
            InvariantCheckResult(
                rule_id="gst_table_line_item_sum",
                passed=ok,
                severity="error" if not ok and row_mismatches == 0 else "warning",
                fields_involved=["subtotal", "line_item_count"],
                message=(
                    f"Markdown table line items ({len(row_amounts)} rows) sum to {table_sum:.2f}, matching subtotal ({sub:.2f})."
                    if ok
                    else f"Markdown table sum ({table_sum:.2f} across {len(row_amounts)} rows) differs from extracted subtotal ({sub:.2f})."
                ),
                model_hint="" if ok else "Re-check line items and taxable subtotal directly from the invoice table.",
                expected_value=table_sum,
                observed_value=sub,
            )
        )
    return checks


def detect_prompt_injection(raw_texts: List[str], field_names: List[str]) -> Optional[InvariantCheckResult]:
    """Detect hidden prompt-injection instructions in Patram's Markdown parse or raw output."""
    combined = "\n".join(t for t in raw_texts if t)
    if not combined:
        return None
    matched_snippets: List[str] = []
    for pat in _PROMPT_INJECTION_PATTERNS:
        m = pat.search(combined)
        if m:
            matched_snippets.append(m.group(0))
    if not matched_snippets:
        return None
    return InvariantCheckResult(
        rule_id="prompt_injection_detected",
        passed=False,
        severity="error",
        fields_involved=list(field_names),
        message=f"Hidden instruction / prompt-injection text detected on page ({matched_snippets[0]!r}); routed to human review.",
        model_hint="",
        observed_value=matched_snippets[0],
    )


def extract_values_from_markdown(
    markdown_text: str,
    doc_type: DocumentType,
    field_names: List[str],
) -> Dict[str, Any]:
    """Deterministically extract comparable field values from Patram's independent Markdown parse."""
    if not markdown_text:
        return {}
    found: Dict[str, Any] = {}
    text = markdown_text

    # Map field names to label patterns (English + Hindi Devanagari labels)
    label_patterns: Dict[str, List[str]] = {
        "invoice_number": [r"invoice\s*(?:no\.?|number)\s*[:\-|]\s*([A-Z0-9\-/]+)"],
        "invoice_date": [r"invoice\s*date\s*[:\-|]\s*([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{1,2}[/\-][0-9]{1,2}[/\-][0-9]{4})"],
        "due_date": [r"(?:payment\s*)?due\s*date\s*[:\-|]\s*([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{1,2}[/\-][0-9]{1,2}[/\-][0-9]{4})", r"अंतिम\s*तिथि[^0-9]*([0-9]{4}-[0-9]{2}-[0-9]{2})"],
        "subtotal": [r"(?:taxable\s*)?sub\s*-?\s*total[^0-9\n]*([0-9][0-9,.\s]*[0-9])", r"कर\s*योग्य[^0-9\n]*([0-9][0-9,.\s]*[0-9])"],
        "cgst_amount": [r"cgst[^0-9\n]*(?:@\s*[0-9.]+%[^0-9\n]*)?([0-9][0-9,.\s]*[0-9])"],
        "sgst_amount": [r"sgst[^0-9\n]*(?:@\s*[0-9.]+%[^0-9\n]*)?([0-9][0-9,.\s]*[0-9])"],
        "grand_total": [r"grand\s*total[^0-9\n]*([0-9][0-9,.\s]*[0-9])", r"कुल\s*राशि[^0-9\n]*([0-9][0-9,.\s]*[0-9])"],
        "consumer_number": [r"(?:consumer\s*(?:no\.?|number)|उपभोक्ता\s*संख्या)[^A-Z0-9\n]*([A-Z]{2}-[0-9]{6,10})"],
        "bill_date": [r"(?:bill\s*date|बिल\s*दिनांक)[^0-9\n]*([0-9]{4}-[0-9]{2}-[0-9]{2})"],
        "amount_payable": [r"(?:total\s*)?(?:amount\s*payable|देय\s*राशि)[^0-9\n]*([0-9][0-9,.\s]*[0-9])"],
        "patient_code": [r"patient\s*code[^A-Z0-9\n]*(SYN-PT-[0-9]{5})"],
        "sample_date": [r"sample\s*date[^0-9\n]*([0-9]{4}-[0-9]{2}-[0-9]{2})"],
        "report_date": [r"report\s*date[^0-9\n]*([0-9]{4}-[0-9]{2}-[0-9]{2})"],
        "haemoglobin_g_dl": [r"(?:haemoglobin|हीमोग्लोबिन)[^0-9\n]*([0-9]{1,2}\.[0-9])"],
        "fasting_glucose_mg_dl": [r"fasting\s*(?:blood\s*)?glucose[^0-9\n]*([0-9]{2,3}\.[0-9])"],
        "hba1c_pct": [r"(?:hba1c|glycosylated\s*hb)[^0-9\n]*([0-9]{1,2}\.[0-9])"],
        "total": [r"(?:grand\s*)?total[^0-9\n]*([0-9][0-9,.\s]*[0-9])"],
    }

    # GSTIN extraction in order of appearance (1st = seller, 2nd = buyer)
    if "seller_gstin" in field_names or "buyer_gstin" in field_names:
        gstins = re.findall(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", text.upper())
        if len(gstins) >= 1 and "seller_gstin" in field_names:
            found["seller_gstin"] = gstins[0]
        if len(gstins) >= 2 and "buyer_gstin" in field_names:
            found["buyer_gstin"] = gstins[1]

    for fname in field_names:
        if fname in found:
            continue
        for pat in label_patterns.get(fname, []):
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                raw_val = m.group(1).strip()
                if fname in {"subtotal", "cgst_amount", "sgst_amount", "grand_total", "amount_payable", "haemoglobin_g_dl", "fasting_glucose_mg_dl", "hba1c_pct", "total"}:
                    parsed_num = _to_float(raw_val)
                    if parsed_num is not None:
                        found[fname] = parsed_num
                else:
                    found[fname] = raw_val
                break

    return found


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
    if doc_type == DocumentType.AUTO:
        return _verify_auto_document(values)
    return []
