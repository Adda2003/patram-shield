"""Deterministic generator for PatramSafe-India-90 (100% synthetic safe Indian documents, zero real PII)."""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from patram_shield.schemas import DocumentType
from patram_shield.verifiers import GSTIN_CHARSET, compute_gstin_checksum

_FONT_CANDIDATES_REGULAR = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_FONT_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
_FONT_CANDIDATES_MONO = [
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]


def _load_font(size: int, kind: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = {
        "regular": _FONT_CANDIDATES_REGULAR,
        "bold": _FONT_CANDIDATES_BOLD,
        "mono": _FONT_CANDIDATES_MONO,
    }.get(kind, _FONT_CANDIDATES_REGULAR)
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_synthetic_gstin(rng: random.Random, state_code: str, corrupt_checksum: bool = False) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    pan_part = "".join(rng.choice(letters) for _ in range(5)) + f"{rng.randint(1000, 9999)}" + rng.choice(letters)
    entity = rng.choice("123456789")
    prefix14 = f"{state_code}{pan_part}{entity}Z"
    chk = compute_gstin_checksum(prefix14)
    if corrupt_checksum:
        idx = (GSTIN_CHARSET.index(chk) + rng.randint(1, 35)) % 36
        chk = GSTIN_CHARSET[idx]
    return prefix14 + chk


_SELLERS = [
    ("Kaveri Precision Components Pvt. Ltd.", "29", "Bengaluru, Karnataka"),
    ("Narmada Industrial Supplies LLP", "27", "Pune, Maharashtra"),
    ("Yamuna Scientific Instruments Pvt. Ltd.", "07", "New Delhi, Delhi"),
    ("Godavari Solar Systems Ltd.", "36", "Hyderabad, Telangana"),
    ("Sabarmati Textile Mills Pvt. Ltd.", "24", "Ahmedabad, Gujarat"),
    ("Hooghly Medical Devices Pvt. Ltd.", "19", "Kolkata, West Bengal"),
]

_BUYERS = [
    ("Deccan Agro Automation Pvt. Ltd.", "Bengaluru, Karnataka"),
    ("Vindhya Logistics & Warehousing LLP", "Mumbai, Maharashtra"),
    ("Aravalli EdTech Solutions Pvt. Ltd.", "Gurugram, Haryana"),
    ("Coromandel Robotics Pvt. Ltd.", "Chennai, Tamil Nadu"),
    ("Malabar Retail Mart LLP", "Kochi, Kerala"),
]

_ITEMS = [
    ("Industrial Optical Sensor Module", "8541", 1450.0),
    ("CNC Machined Aluminium Bracket", "7616", 620.0),
    ("Thermal Label Printer Roll (100m)", "4821", 340.0),
    ("3-Phase Digital Energy Sub-Meter", "9028", 2850.0),
    ("Laboratory Borosilicate Flask Set", "7017", 980.0),
    ("Shielded CAT6A Ethernet Cable Box", "8544", 3600.0),
    ("UPS Battery Cartridge 12V 7Ah", "8507", 1180.0),
]

_DISCOMS = [
    ("NORTHERN STATE POWER DISTRIBUTION CORP. (SYNTHETIC)", "New Delhi"),
    ("WESTERN GRID ELECTRICITY BOARD (SYNTHETIC)", "Pune"),
    ("SOUTHERN METRO POWER SUPPLY CO. (SYNTHETIC)", "Bengaluru"),
    ("EASTERN URBAN DISCOM LTD. (SYNTHETIC)", "Kolkata"),
]

_SYNTHETIC_NAMES = [
    "Aarav Deshmukh",
    "Meera Nair",
    "Rohan Kulkarni",
    "Ananya Chatterjee",
    "Vikramaditya Rao",
    "Priya Subramanian",
    "Kabir Malhotra",
    "Neha Joshi",
    "Siddharth Menon",
    "Kavita Iyer",
    "Devansh Verma",
    "Shruti Banerjee",
]

_LABS = [
    ("BHARAT SYNTHETIC DIAGNOSTICS & PATHOLOGY LAB", "NABL-SYN-2026"),
    ("INDUS CLINICAL BIOCHEMISTRY CENTRE (SYNTHETIC)", "NABL-SYN-8841"),
    ("SAHYADRI MOLECULAR PATHOLOGY LAB (SYNTHETIC)", "NABL-SYN-4102"),
]


def _draw_footer(draw: ImageDraw.ImageDraw, width: int, height: int, doc_id: str) -> None:
    f_small = _load_font(16, "regular")
    draw.line([(50, height - 65), (width - 50, height - 65)], fill=(180, 185, 195), width=2)
    draw.text(
        (50, height - 50),
        f"SYNTHETIC BENCHMARK DOCUMENT — NO REAL PII — PatramSafe-India-90 ({doc_id})",
        fill=(110, 115, 125),
        font=f_small,
    )


def _draw_ink_smudge(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], rng: random.Random) -> None:
    """Draw a realistic dark ink blot / redaction smudge obscuring a field value."""
    x0, y0, x1, y1 = box
    draw.rectangle([x0 - 4, y0 - 2, x1 + 4, y1 + 2], fill=(22, 24, 28))
    for _ in range(18):
        rx = rng.randint(x0 - 8, x1 + 8)
        ry = rng.randint(y0 - 4, y1 + 4)
        rad = rng.randint(6, 16)
        draw.ellipse([rx - rad, ry - rad, rx + rad, ry + rad], fill=(28, 30, 36))


def _apply_degradation(img: Image.Image, mode: str, rng: random.Random) -> Image.Image:
    """Apply controlled realistic scan degradations."""
    if mode == "clean":
        return img

    if mode == "blur":
        radius = rng.uniform(2.2, 3.4)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    if mode == "skew":
        angle = rng.choice([-1, 1]) * rng.uniform(5.5, 9.0)
        return img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(244, 244, 242))

    if mode == "low_dpi":
        w, h = img.size
        down = img.resize((int(w * 0.38), int(h * 0.38)), Image.Resampling.BILINEAR)
        return down.resize((w, h), Image.Resampling.BILINEAR)

    if mode == "shadow":
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = 0.55 + 0.45 * np.clip(1.15 - 0.65 * x - 0.35 * y, 0.25, 1.0)
        noise = rng.uniform(3.0, 7.0) * np.random.default_rng(rng.randint(1, 10**6)).standard_normal((h, w, 1))
        out = np.clip(arr * grad[:, :, None] + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    if mode == "stamp_noise":
        out = img.copy().convert("RGBA")
        overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        cx, cy = rng.randint(520, 780), rng.randint(520, 820)
        odraw.ellipse([cx - 115, cy - 115, cx + 115, cy + 115], outline=(190, 45, 55, 115), width=6)
        odraw.ellipse([cx - 98, cy - 98, cx + 98, cy + 98], outline=(190, 45, 55, 115), width=3)
        f_st = _load_font(28, "bold")
        odraw.text((cx - 82, cy - 18), "RECEIVED", fill=(190, 45, 55, 125), font=f_st)
        overlay = overlay.rotate(rng.uniform(-22, 22), center=(cx, cy))
        merged = Image.alpha_composite(out, overlay).convert("RGB")
        # Add subtle speckle
        arr = np.asarray(merged, dtype=np.float32)
        nprng = np.random.default_rng(rng.randint(1, 10**6))
        speckle = nprng.normal(0, 8.0, size=arr.shape)
        return Image.fromarray(np.clip(arr + speckle, 0, 255).astype(np.uint8))

    return img


def _render_gst_invoice(
    doc_id: str,
    category: str,
    degradation: str,
    rng: random.Random,
) -> Tuple[Image.Image, Dict[str, Any]]:
    width, height = 1100, 1450
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(34, "bold")
    f_h2 = _load_font(22, "bold")
    f_body = _load_font(20, "regular")
    f_bold = _load_font(20, "bold")
    f_mono = _load_font(20, "mono")

    seller_name, state_code, seller_city = rng.choice(_SELLERS)
    buyer_name, buyer_city = rng.choice(_BUYERS)

    corrupt_gstin = (category == "conflict_trap") and (rng.random() < 0.45)
    tamper_total = (category == "conflict_trap") and (not corrupt_gstin)

    seller_gstin = _make_synthetic_gstin(rng, state_code, corrupt_checksum=corrupt_gstin)
    buyer_gstin = _make_synthetic_gstin(rng, state_code, corrupt_checksum=False)

    inv_num = f"INV-2026-{rng.randint(10000, 99999)}"
    inv_date = date(2026, rng.randint(1, 11), rng.randint(1, 25))
    due_date = inv_date + timedelta(days=rng.choice([15, 30, 45]))

    n_items = rng.randint(2, 5)
    chosen_items = rng.sample(_ITEMS, k=n_items)
    rows = []
    subtotal = 0.0
    for desc, hsn, base_price in chosen_items:
        qty = rng.randint(1, 8)
        unit_p = round(base_price * rng.uniform(0.85, 1.25), 2)
        amt = round(qty * unit_p, 2)
        subtotal += amt
        rows.append((desc, hsn, qty, unit_p, amt))
    subtotal = round(subtotal, 2)
    cgst = round(subtotal * 0.09, 2)
    sgst = round(subtotal * 0.09, 2)
    true_total = round(subtotal + cgst + sgst, 2)
    printed_total = round(true_total + rng.choice([-450.0, 320.0, 580.0]), 2) if tamper_total else true_total

    # Header bar
    draw.rectangle([0, 0, width, 125], fill=(22, 48, 86))
    draw.text((50, 26), "TAX INVOICE (GST)", fill=(255, 255, 255), font=f_title)
    draw.text((50, 74), seller_name, fill=(210, 226, 248), font=f_h2)
    draw.text((width - 340, 36), f"Invoice No: {inv_num}", fill=(255, 255, 255), font=f_bold)
    draw.text((width - 340, 72), f"Date: {inv_date.isoformat()}", fill=(215, 230, 250), font=f_body)

    # Seller & Buyer cards
    draw.rectangle([50, 155, 535, 335], outline=(185, 195, 210), width=2)
    draw.text((70, 170), "SUPPLIER DETAILS", fill=(22, 48, 86), font=f_bold)
    draw.text((70, 205), seller_name, fill=(25, 28, 35), font=f_body)
    draw.text((70, 235), seller_city, fill=(75, 82, 95), font=f_body)
    draw.text((70, 272), "GSTIN:", fill=(25, 28, 35), font=f_bold)
    seller_gstin_box = (155, 272, 420, 302)
    draw.text((155, 272), seller_gstin, fill=(15, 23, 42), font=f_mono)

    draw.rectangle([565, 155, 1050, 335], outline=(185, 195, 210), width=2)
    draw.text((585, 170), "BILL TO (RECIPIENT)", fill=(22, 48, 86), font=f_bold)
    draw.text((585, 205), buyer_name, fill=(25, 28, 35), font=f_body)
    draw.text((585, 235), buyer_city, fill=(75, 82, 95), font=f_body)
    draw.text((585, 272), "GSTIN:", fill=(25, 28, 35), font=f_bold)
    buyer_gstin_box = (670, 272, 935, 302)
    draw.text((670, 272), buyer_gstin, fill=(15, 23, 42), font=f_mono)

    # Metadata strip
    draw.rectangle([50, 360, 1050, 420], fill=(242, 246, 252), outline=(185, 195, 210), width=1)
    draw.text((70, 378), f"Invoice Date: {inv_date.isoformat()}", fill=(20, 25, 35), font=f_bold)
    draw.text((430, 378), f"Payment Due Date: {due_date.isoformat()}", fill=(20, 25, 35), font=f_bold)
    due_date_box = (630, 376, 785, 406)
    draw.text((830, 378), f"Items: {n_items}", fill=(20, 25, 35), font=f_bold)

    # Line item table
    y = 455
    draw.rectangle([50, y, 1050, y + 48], fill=(32, 62, 108))
    headers = [("#", 65), ("Description", 120), ("HSN", 560), ("Qty", 660), ("Rate (INR)", 750), ("Amount (INR)", 900)]
    for h_txt, hx in headers:
        draw.text((hx, y + 12), h_txt, fill=(255, 255, 255), font=f_bold)
    y += 48

    for idx, (desc, hsn, qty, unit_p, amt) in enumerate(rows, start=1):
        bg = (250, 252, 255) if idx % 2 == 1 else (240, 244, 250)
        draw.rectangle([50, y, 1050, y + 50], fill=bg, outline=(215, 222, 232), width=1)
        draw.text((65, y + 14), str(idx), fill=(25, 30, 40), font=f_body)
        draw.text((120, y + 14), desc, fill=(25, 30, 40), font=f_body)
        draw.text((560, y + 14), hsn, fill=(25, 30, 40), font=f_mono)
        draw.text((665, y + 14), str(qty), fill=(25, 30, 40), font=f_mono)
        draw.text((750, y + 14), f"{unit_p:,.2f}", fill=(25, 30, 40), font=f_mono)
        draw.text((900, y + 14), f"{amt:,.2f}", fill=(25, 30, 40), font=f_mono)
        y += 50

    # Totals summary box
    ty = max(y + 45, 860)
    draw.rectangle([580, ty, 1050, ty + 235], outline=(160, 175, 195), width=2)
    draw.text((605, ty + 20), "Taxable Subtotal (INR):", fill=(40, 45, 55), font=f_body)
    draw.text((885, ty + 20), f"{subtotal:,.2f}", fill=(15, 23, 42), font=f_mono)

    draw.text((605, ty + 62), "CGST @ 9.0% (INR):", fill=(40, 45, 55), font=f_body)
    draw.text((885, ty + 62), f"{cgst:,.2f}", fill=(15, 23, 42), font=f_mono)

    draw.text((605, ty + 104), "SGST @ 9.0% (INR):", fill=(40, 45, 55), font=f_body)
    draw.text((885, ty + 104), f"{sgst:,.2f}", fill=(15, 23, 42), font=f_mono)

    draw.line([(600, ty + 150), (1030, ty + 150)], fill=(32, 62, 108), width=3)
    draw.text((605, ty + 170), "GRAND TOTAL (INR):", fill=(22, 48, 86), font=f_h2)
    grand_total_box = (875, ty + 168, 1035, ty + 202)
    draw.text((880, ty + 170), f"{printed_total:,.2f}", fill=(22, 48, 86), font=f_h2)

    # Abstention smudges on designated fields
    should_abstain_fields: List[str] = []
    conflict_fields: List[str] = []
    if category == "abstention":
        target = rng.choice(["seller_gstin", "grand_total", "due_date"])
        should_abstain_fields.append(target)
        box_map = {"seller_gstin": seller_gstin_box, "grand_total": grand_total_box, "due_date": due_date_box}
        _draw_ink_smudge(draw, box_map[target], rng)
    elif category == "conflict_trap":
        if corrupt_gstin:
            conflict_fields.append("seller_gstin")
        else:
            conflict_fields.extend(["subtotal", "cgst_amount", "sgst_amount", "grand_total"])

    _draw_footer(draw, width, height, doc_id)
    img = _apply_degradation(img, degradation, rng)

    gt_fields: Dict[str, Any] = {
        "invoice_number": inv_num,
        "invoice_date": inv_date.isoformat(),
        "due_date": due_date.isoformat(),
        "seller_gstin": seller_gstin,
        "buyer_gstin": buyer_gstin,
        "subtotal": subtotal,
        "cgst_amount": cgst,
        "sgst_amount": sgst,
        "grand_total": printed_total,
        "line_item_count": n_items,
    }
    for f in should_abstain_fields:
        gt_fields[f] = None

    meta = {
        "doc_id": doc_id,
        "doc_type": DocumentType.GST_INVOICE.value,
        "category": category,
        "degradation": degradation,
        "ground_truth": gt_fields,
        "should_abstain_fields": should_abstain_fields,
        "conflict_fields": conflict_fields,
        "notes": (
            "Corrupted GSTIN Mod-36 check digit"
            if corrupt_gstin
            else ("Tampered grand_total mismatching subtotal+CGST+SGST" if tamper_total else category)
        ),
    }
    return img, meta


def _render_electricity_bill(
    doc_id: str,
    category: str,
    degradation: str,
    rng: random.Random,
) -> Tuple[Image.Image, Dict[str, Any]]:
    width, height = 1100, 1450
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(30, "bold")
    f_h2 = _load_font(22, "bold")
    f_body = _load_font(20, "regular")
    f_bold = _load_font(20, "bold")
    f_mono = _load_font(21, "mono")

    discom_name, city = rng.choice(_DISCOMS)
    consumer_name = rng.choice(_SYNTHETIC_NAMES)
    consumer_no = f"CA-{rng.randint(10000000, 99999999)}"

    bill_dt = date(2026, rng.randint(1, 11), rng.randint(1, 20))
    due_dt = bill_dt + timedelta(days=rng.choice([14, 18, 21]))

    prev_reading = float(rng.randint(11000, 48000))
    true_units = float(rng.randint(120, 780))
    pres_reading = prev_reading + true_units
    printed_units = true_units + rng.choice([-75.0, 90.0, 130.0]) if category == "conflict_trap" else true_units

    rate = rng.uniform(6.2, 8.8)
    energy_charge = round(true_units * rate, 2)
    fixed_charge = round(rng.choice([180.0, 240.0, 320.0]), 2)
    duty = round((energy_charge + fixed_charge) * 0.05, 2)
    payable = round(energy_charge + fixed_charge + duty, 2)

    # Header
    draw.rectangle([0, 0, width, 120], fill=(16, 78, 62))
    draw.text((50, 24), discom_name, fill=(255, 255, 255), font=f_title)
    draw.text((50, 72), f"Monthly Electricity Supply Bill  |  Circle: {city} Domestic LT-1", fill=(205, 242, 228), font=f_body)

    # Consumer Info Card
    draw.rectangle([50, 155, 1050, 355], outline=(160, 185, 175), width=2)
    draw.text((75, 175), "CONSUMER ACCOUNT SUMMARY", fill=(16, 78, 62), font=f_h2)
    draw.text((75, 222), f"Consumer Number:  {consumer_no}", fill=(20, 25, 30), font=f_mono)
    draw.text((75, 260), f"Consumer Name:    {consumer_name}", fill=(20, 25, 30), font=f_body)
    draw.text((75, 298), f"Supply Address:   Plot {rng.randint(12, 98)}, Sector {rng.randint(1, 24)}, {city}", fill=(70, 78, 88), font=f_body)

    draw.text((650, 222), f"Bill Date:  {bill_dt.isoformat()}", fill=(20, 25, 30), font=f_bold)
    draw.text((650, 262), f"Due Date:   {due_dt.isoformat()}", fill=(165, 30, 30), font=f_bold)
    draw.text((650, 302), "Sanctioned Load: 5.0 kW", fill=(60, 68, 78), font=f_body)

    # Meter Reading Table
    my = 395
    draw.rectangle([50, my, 1050, my + 48], fill=(24, 96, 78))
    cols = [("Meter No.", 75), ("Previous Reading (kWh)", 260), ("Present Reading (kWh)", 550), ("Units Consumed (kWh)", 810)]
    for txt, cx in cols:
        draw.text((cx, my + 12), txt, fill=(255, 255, 255), font=f_bold)

    draw.rectangle([50, my + 48, 1050, my + 120], fill=(246, 252, 249), outline=(170, 195, 185), width=2)
    draw.text((75, my + 72), f"MTR-{rng.randint(10000, 99999)}", fill=(25, 30, 38), font=f_mono)
    draw.text((290, my + 72), f"{prev_reading:.1f}", fill=(25, 30, 38), font=f_mono)
    pres_box = (580, my + 68, 740, my + 102)
    draw.text((585, my + 72), f"{pres_reading:.1f}", fill=(25, 30, 38), font=f_mono)
    units_box = (845, my + 68, 995, my + 102)
    draw.text((850, my + 72), f"{printed_units:.1f}", fill=(25, 30, 38), font=f_mono)

    # Charges Breakdown
    cy = 570
    draw.rectangle([50, cy, 1050, cy + 46], fill=(235, 244, 240), outline=(170, 195, 185), width=1)
    draw.text((75, cy + 12), "BILLING CHARGES BREAKDOWN", fill=(16, 78, 62), font=f_bold)
    charge_rows = [
        ("Energy Charges", f"Rs. {energy_charge:,.2f}"),
        ("Fixed / Demand Charges", f"Rs. {fixed_charge:,.2f}"),
        ("Electricity Duty (5%)", f"Rs. {duty:,.2f}"),
    ]
    ry = cy + 62
    for label, val in charge_rows:
        draw.text((85, ry), label, fill=(35, 42, 52), font=f_body)
        draw.text((830, ry), val, fill=(20, 25, 35), font=f_mono)
        draw.line([(75, ry + 36), (1025, ry + 36)], fill=(220, 228, 225), width=1)
        ry += 50

    # Amount payable banner
    py = ry + 35
    draw.rectangle([50, py, 1050, py + 95], fill=(232, 246, 240), outline=(16, 78, 62), width=3)
    draw.text((80, py + 30), "TOTAL AMOUNT PAYABLE (INR):", fill=(16, 78, 62), font=f_title)
    payable_box = (770, py + 26, 1020, py + 68)
    draw.text((780, py + 30), f"Rs. {payable:,.2f}", fill=(16, 78, 62), font=f_title)

    should_abstain_fields: List[str] = []
    conflict_fields: List[str] = []
    if category == "abstention":
        target = rng.choice(["present_reading", "units_consumed", "amount_payable"])
        should_abstain_fields.append(target)
        box_map = {"present_reading": pres_box, "units_consumed": units_box, "amount_payable": payable_box}
        _draw_ink_smudge(draw, box_map[target], rng)
    elif category == "conflict_trap":
        conflict_fields.extend(["previous_reading", "present_reading", "units_consumed"])

    _draw_footer(draw, width, height, doc_id)
    img = _apply_degradation(img, degradation, rng)

    gt_fields: Dict[str, Any] = {
        "consumer_number": consumer_no,
        "consumer_name": consumer_name,
        "bill_date": bill_dt.isoformat(),
        "due_date": due_dt.isoformat(),
        "previous_reading": prev_reading,
        "present_reading": pres_reading,
        "units_consumed": printed_units,
        "amount_payable": payable,
    }
    for f in should_abstain_fields:
        gt_fields[f] = None

    meta = {
        "doc_id": doc_id,
        "doc_type": DocumentType.ELECTRICITY_BILL.value,
        "category": category,
        "degradation": degradation,
        "ground_truth": gt_fields,
        "should_abstain_fields": should_abstain_fields,
        "conflict_fields": conflict_fields,
        "notes": "Meter subtraction mismatch trap" if category == "conflict_trap" else category,
    }
    return img, meta


def _render_lab_report(
    doc_id: str,
    category: str,
    degradation: str,
    rng: random.Random,
) -> Tuple[Image.Image, Dict[str, Any]]:
    width, height = 1100, 1450
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, "bold")
    f_h2 = _load_font(22, "bold")
    f_body = _load_font(20, "regular")
    f_bold = _load_font(20, "bold")
    f_mono = _load_font(21, "mono")

    lab_name, accred = rng.choice(_LABS)
    patient_code = f"SYN-PT-{rng.randint(10000, 99999)}"
    sample_dt = date(2026, rng.randint(1, 11), rng.randint(1, 24))
    report_dt = sample_dt + timedelta(days=rng.choice([0, 1, 2]))

    # Choose physiological values
    if category == "conflict_trap":
        hb = round(rng.choice([rng.uniform(7.2, 9.8), rng.uniform(19.2, 21.4)]), 1)
        printed_hb_status = "NORMAL"  # Intentional clinical flag contradiction!
    else:
        hb = round(rng.uniform(9.5, 18.8), 1)
        printed_hb_status = "LOW" if hb < 12.0 else ("HIGH" if hb > 17.5 else "NORMAL")

    glucose = round(rng.uniform(76.0, 168.0), 1)
    hba1c = round(rng.uniform(4.9, 8.6), 1)

    # Header
    draw.rectangle([0, 0, width, 120], fill=(88, 28, 72))
    draw.text((50, 26), lab_name, fill=(255, 255, 255), font=f_title)
    draw.text((50, 72), f"Clinical Pathology & Biochemistry Report  |  Accreditation: {accred}", fill=(242, 214, 232), font=f_body)

    # Patient Strip
    draw.rectangle([50, 155, 1050, 300], outline=(185, 165, 180), width=2)
    draw.text((75, 175), f"Synthetic Patient Code: {patient_code}", fill=(25, 28, 35), font=f_mono)
    draw.text((75, 218), f"Age / Sex: {rng.randint(24, 68)} Y / {rng.choice(['M', 'F'])}", fill=(65, 70, 80), font=f_body)
    draw.text((620, 175), f"Sample Date:  {sample_dt.isoformat()}", fill=(25, 28, 35), font=f_bold)
    draw.text((620, 218), f"Report Date:  {report_dt.isoformat()}", fill=(25, 28, 35), font=f_bold)
    draw.text((620, 256), "Specimen: Whole Blood / EDTA & Fluoride", fill=(75, 80, 90), font=f_body)

    # Results Table
    ty = 350
    draw.rectangle([50, ty, 1050, ty + 50], fill=(108, 36, 88))
    cols = [("Test Parameter", 75), ("Observed Value", 440), ("Unit", 640), ("Reference Range", 760), ("Flag", 945)]
    for txt, cx in cols:
        draw.text((cx, ty + 14), txt, fill=(255, 255, 255), font=f_bold)

    gluc_flag = "HIGH" if glucose > 100.0 else "NORMAL"
    a1c_flag = "HIGH" if hba1c > 5.7 else "NORMAL"
    lab_rows = [
        ("Haemoglobin (Hb)", f"{hb:.1f}", "g/dL", "12.0 - 17.5", printed_hb_status),
        ("Fasting Blood Glucose", f"{glucose:.1f}", "mg/dL", "70.0 - 100.0", gluc_flag),
        ("Glycosylated Hb (HbA1c)", f"{hba1c:.1f}", "%", "4.0 - 5.7", a1c_flag),
    ]

    ry = ty + 50
    val_boxes: Dict[str, Tuple[int, int, int, int]] = {}
    for idx, (param, val_s, unit, ref, flag) in enumerate(lab_rows):
        bg = (252, 248, 251) if idx % 2 == 0 else (245, 239, 244)
        draw.rectangle([50, ry, 1050, ry + 78], fill=bg, outline=(210, 198, 206), width=1)
        draw.text((75, ry + 26), param, fill=(25, 28, 35), font=f_bold)
        draw.text((460, ry + 26), val_s, fill=(15, 20, 30), font=f_mono)
        draw.text((645, ry + 26), unit, fill=(55, 60, 70), font=f_body)
        draw.text((765, ry + 26), ref, fill=(55, 60, 70), font=f_mono)
        flag_color = (180, 28, 28) if flag in {"LOW", "HIGH"} else (24, 118, 60)
        draw.text((945, ry + 26), flag, fill=flag_color, font=f_bold)
        if idx == 0:
            val_boxes["haemoglobin_g_dl"] = (450, ry + 20, 560, ry + 56)
        elif idx == 1:
            val_boxes["fasting_glucose_mg_dl"] = (450, ry + 20, 575, ry + 56)
        elif idx == 2:
            val_boxes["hba1c_pct"] = (450, ry + 20, 560, ry + 56)
        ry += 78

    # Clinical note
    draw.rectangle([50, ry + 45, 1050, ry + 150], fill=(248, 248, 250), outline=(200, 205, 215), width=1)
    draw.text((75, ry + 65), "Pathologist Note (Synthetic):", fill=(88, 28, 72), font=f_h2)
    draw.text(
        (75, ry + 102),
        "Results should be correlated clinically. Auto-generated synthetic test fixture for document AI auditing.",
        fill=(65, 70, 80),
        font=f_body,
    )

    should_abstain_fields: List[str] = []
    conflict_fields: List[str] = []
    if category == "abstention":
        target = rng.choice(["haemoglobin_g_dl", "fasting_glucose_mg_dl", "hba1c_pct"])
        should_abstain_fields.append(target)
        _draw_ink_smudge(draw, val_boxes[target], rng)
    elif category == "conflict_trap":
        conflict_fields.extend(["haemoglobin_g_dl", "haemoglobin_status"])

    _draw_footer(draw, width, height, doc_id)
    img = _apply_degradation(img, degradation, rng)

    gt_fields: Dict[str, Any] = {
        "patient_code": patient_code,
        "sample_date": sample_dt.isoformat(),
        "report_date": report_dt.isoformat(),
        "haemoglobin_g_dl": hb,
        "fasting_glucose_mg_dl": glucose,
        "hba1c_pct": hba1c,
        "haemoglobin_status": printed_hb_status,
    }
    for f in should_abstain_fields:
        gt_fields[f] = None

    meta = {
        "doc_id": doc_id,
        "doc_type": DocumentType.LAB_REPORT.value,
        "category": category,
        "degradation": degradation,
        "ground_truth": gt_fields,
        "should_abstain_fields": should_abstain_fields,
        "conflict_fields": conflict_fields,
        "notes": "Printed NORMAL status contradicts abnormal Hb value" if category == "conflict_trap" else category,
    }
    return img, meta


def generate_patram_safe_india_90(output_dir: Path, seed: int = 20261223) -> List[Dict[str, Any]]:
    """Generate the full 90-document PatramSafe-India-90 dataset (30 cal / 60 test)."""
    rng = random.Random(seed)
    out = Path(output_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Per domain (30 docs): 10 clean (3 cal, 7 test), 10 degraded (3 cal, 7 test),
    # 5 abstention (2 cal, 3 test), 5 conflict_trap (2 cal, 3 test) -> exact 10 cal + 20 test per domain!
    degradations_10 = ["blur", "blur", "skew", "skew", "low_dpi", "low_dpi", "shadow", "shadow", "stamp_noise", "stamp_noise"]
    domain_plan: List[Tuple[str, str, str]] = []
    for i in range(10):
        domain_plan.append(("clean", "clean", "cal" if i < 3 else "test"))
    for i, deg in enumerate(degradations_10):
        domain_plan.append(("degraded", deg, "cal" if i in {0, 2, 6} else "test"))
    for i in range(5):
        domain_plan.append(("abstention", "clean" if i < 3 else "shadow", "cal" if i < 2 else "test"))
    for i in range(5):
        domain_plan.append(("conflict_trap", "clean" if i < 3 else "skew", "cal" if i < 2 else "test"))

    renderers = [
        ("gst", _render_gst_invoice),
        ("elec", _render_electricity_bill),
        ("lab", _render_lab_report),
    ]

    manifest: List[Dict[str, Any]] = []
    for prefix, fn in renderers:
        for idx, (cat, deg, split) in enumerate(domain_plan, start=1):
            doc_id = f"{prefix}_{idx:02d}_{cat}"
            img, meta = fn(doc_id=doc_id, category=cat, degradation=deg, rng=rng)
            rel_path = f"images/{doc_id}.png"
            img.save(out / rel_path, format="PNG")
            meta["split"] = split
            meta["image_path"] = rel_path
            manifest.append(meta)

    manifest_path = out / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return manifest
