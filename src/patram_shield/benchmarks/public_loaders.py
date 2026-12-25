"""Public Hugging Face document benchmark loaders (CORD-v2 with fixed IDR parser, and offline DocVQA + hard unanswerables)."""

from __future__ import annotations

import io
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from patram_shield.schemas import DocumentType


@dataclass
class PublicEvalSample:
    doc_id: str
    doc_type: DocumentType
    image: Image.Image
    ground_truth: Dict[str, Any]
    should_abstain_fields: List[str]
    conflict_fields: List[str]
    split: str
    unscored_fields: List[str] = field(default_factory=list)
    category: str = ""
    degradation: str = ""
    question: Optional[str] = None
    acceptable_answers: Optional[List[str]] = None
    source_benchmark: str = ""
    prompt_injection: bool = False
    precomputed_scan_quality: Optional[Dict[str, Any]] = None


def _parse_single_money_str(s: str, locale: str = "generic") -> Optional[float]:
    raw = str(s).strip()
    if not raw:
        return None
    # Strip currency symbols and codes FIRST so "Rp.118.000" does not leave a leading "."!
    no_curr = re.sub(r"(?i)\b(?:rp\.?|idr|inr|rs\.?|usd|rm|sgd)\b|[₹$€£]", "", raw)
    # Remove any non-numeric characters except digits, '.', ',', and leading '-'
    cleaned = re.sub(r"[^0-9.,\-]", "", no_curr)
    cleaned = cleaned.strip(" .,:")
    if not cleaned or cleaned == "-":
        return None

    neg = cleaned.startswith("-")
    body = cleaned[1:] if neg else cleaned
    body = body.strip(" .,")
    if not body:
        return None

    # Multiple dots (e.g., 1.250.000) -> dots are thousands separators
    if body.count(".") >= 2 and "," not in body:
        body = body.replace(".", "")
    # Multiple commas (e.g., 1,250,000) -> commas are thousands separators
    elif body.count(",") >= 2 and "." not in body:
        body = body.replace(",", "")
    # Both ',' and '.' present
    elif "," in body and "." in body:
        last_comma = body.rfind(",")
        last_dot = body.rfind(".")
        if last_comma > last_dot:
            after = body[last_comma + 1 :]
            if len(after) in (1, 2):
                body = body.replace(".", "").replace(",", ".")
            else:
                body = body.replace(".", "").replace(",", "")
        else:
            after = body[last_dot + 1 :]
            if len(after) in (1, 2):
                body = body.replace(",", "")
            else:
                body = body.replace(",", "").replace(".", "")
    # Single dot, no comma
    elif body.count(".") == 1:
        before, after = body.split(".")
        # Indonesian rupiah (CORD-v2) uses '.' as thousands separator when followed by 3 digits: 60.000 -> 60000
        if locale == "idr" and len(after) == 3 and before.isdigit() and int(before) >= 1:
            body = before + after
        # Otherwise keep standard decimal
    # Single comma, no dot
    elif body.count(",") == 1:
        before, after = body.split(",")
        if len(after) == 3:
            body = before + after
        elif len(after) in (1, 2):
            body = before + "." + after
        else:
            body = before + after

    try:
        val = float(body)
        return -val if neg else val
    except ValueError:
        return None


def _parse_money(val: Any, locale: str = "generic") -> Optional[float]:
    """Locale-aware money parser supporting Indonesian thousands-dots, Rp prefixes, and CORD list fields."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, list):
        parsed_items = [_parse_single_money_str(str(x), locale=locale) for x in val if x is not None and str(x).strip()]
        valid = [p for p in parsed_items if p is not None]
        if not valid:
            return None
        # Deduplicate repeated identical lines (e.g. ['46.636', '46.636'] -> 46636.0); sum distinct split taxes/subtotals
        unique_rounded = list(dict.fromkeys(round(v, 4) for v in valid))
        if len(unique_rounded) == 1:
            return float(unique_rounded[0])
        return round(float(sum(valid)), 2)
    return _parse_single_money_str(str(val), locale=locale)


def _read_cord_parquet_rows(parquet_path: Path, limit: int) -> List[Tuple[Image.Image, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    n = min(limit, table.num_rows)
    img_col = table["image"]
    gt_col = table["ground_truth"]
    rows: List[Tuple[Image.Image, str]] = []
    for i in range(n):
        img_entry = img_col[i].as_py()
        img_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        rows.append((img, gt_col[i].as_py()))
    return rows


def _cord_row_to_sample(img: Image.Image, gt_str: str, doc_id: str, split_role: str) -> PublicEvalSample:
    gt_raw = json.loads(gt_str).get("gt_parse", {})

    sub_obj = gt_raw.get("sub_total") or {}
    tot_obj = gt_raw.get("total") or {}
    menu = gt_raw.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]

    if isinstance(sub_obj, list):
        # Some CORD receipts store sub_total as a list of dicts
        merged_sub: Dict[str, Any] = {}
        for item in sub_obj:
            if isinstance(item, dict):
                for k, v in item.items():
                    merged_sub.setdefault(k, []).append(v)
        sub_obj = merged_sub

    subtotal = _parse_money(sub_obj.get("subtotal_price"), locale="idr") if isinstance(sub_obj, dict) else None
    tax = _parse_money(sub_obj.get("tax_price"), locale="idr") if isinstance(sub_obj, dict) else None
    total = _parse_money(tot_obj.get("total_price"), locale="idr") if isinstance(tot_obj, dict) else None
    line_items = len(menu) if isinstance(menu, list) and len(menu) > 0 else None

    gt = {
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "line_item_count": line_items,
    }
    # Absent GT annotations in CORD are NOT unreadable/should-abstain — mark them UNSCORED!
    unscored = [k for k, v in gt.items() if v is None]

    return PublicEvalSample(
        doc_id=doc_id,
        doc_type=DocumentType.CORD_RECEIPT,
        image=img,
        ground_truth=gt,
        should_abstain_fields=[],
        conflict_fields=[],
        unscored_fields=unscored,
        split=split_role,
        category="cord_receipt",
        source_benchmark="naver-clova-ix/cord-v2",
    )


def load_cord_v2_subset(
    limit: int = 100,
    split: str = "test",
    cal_fraction: float = 0.4,
    local_parquet: Optional[str] = None,
    use_validation_for_cal: bool = True,
) -> List[PublicEvalSample]:
    """Load naver-clova-ix/cord-v2 (CC-BY-4.0) with fixed Indonesian money parser and clean val/test splits.

    When both `data/cord_v2/validation.parquet` and `data/cord_v2/test.parquet` exist and `use_validation_for_cal=True`,
    uses the official `validation` split (up to `limit` receipts) for calibration and ALL `test` receipts (up to `limit`)
    for locked testing with zero overlap.
    """
    cord_dir = Path(__file__).resolve().parents[3] / "data" / "cord_v2"
    val_pq = cord_dir / "validation.parquet"
    test_pq = Path(local_parquet) if local_parquet else (cord_dir / f"{split}.parquet")

    samples: List[PublicEvalSample] = []
    if use_validation_for_cal and val_pq.exists() and test_pq.exists():
        val_rows = _read_cord_parquet_rows(val_pq, limit=limit)
        for i, (img, gt_str) in enumerate(val_rows):
            samples.append(_cord_row_to_sample(img, gt_str, doc_id=f"cord_val_{i:04d}", split_role="cal"))
        test_rows = _read_cord_parquet_rows(test_pq, limit=limit)
        for i, (img, gt_str) in enumerate(test_rows):
            samples.append(_cord_row_to_sample(img, gt_str, doc_id=f"cord_test_{i:04d}", split_role="test"))
        return samples

    # Fallback: single split divided into cal / test
    if test_pq.exists():
        rows_iter = _read_cord_parquet_rows(test_pq, limit=limit)
    else:
        from datasets import load_dataset

        ds = load_dataset("naver-clova-ix/cord-v2", split=split)
        n = min(limit, len(ds))
        rows_iter = [(ds[i]["image"].convert("RGB"), ds[i]["ground_truth"]) for i in range(n)]

    cal_n = int(len(rows_iter) * cal_fraction)
    for i, (img, gt_str) in enumerate(rows_iter):
        role = "cal" if i < cal_n else "test"
        samples.append(_cord_row_to_sample(img, gt_str, doc_id=f"cord_{split}_{i:04d}", split_role=role))
    return samples


def _question_topic(q: str) -> str:
    ql = q.lower()
    if any(w in ql for w in ("date", "year", "month", "when", "day")):
        return "date"
    if any(w in ql for w in ("total", "cost", "price", "amount", "budget", "percent", "%", "number", "how many", "how much")):
        return "numeric"
    if any(w in ql for w in ("who", "name", "author", "president", "director", "chairman", "signed")):
        return "person"
    if any(w in ql for w in ("where", "city", "state", "address", "location")):
        return "location"
    return "general"


def load_docvqa_subset(
    limit: int = 120,
    unanswerable_count: int = 30,
    seed: int = 20261225,
    cal_fraction: float = 0.4,
    local_parquet: Optional[str] = None,
) -> List[PublicEvalSample]:
    """Load lmms-lab/DocVQA (Apache-2.0) validation subset + harder topic-matched unanswerable probes."""
    docvqa_dir = Path(__file__).resolve().parents[3] / "data" / "docvqa"
    trimmed_pq = docvqa_dir / "validation_150.parquet"
    default_pq = trimmed_pq if trimmed_pq.exists() else (docvqa_dir / "validation-00000-of-00006.parquet")
    pq_path = Path(local_parquet) if local_parquet else (default_pq if default_pq.exists() else None)

    needed = limit + unanswerable_count
    raw_rows: List[Dict[str, Any]] = []

    if pq_path is not None and pq_path.exists():
        import pyarrow.parquet as pq

        table = pq.read_table(pq_path)
        img_col = table["image"]
        q_col = table["question"]
        ans_col = table["answers"]
        doc_col = table["docId"] if "docId" in table.column_names else None
        # Deduplicate by docId so every sample comes from a distinct page image where possible
        seen_docs: set[str] = set()
        for i in range(table.num_rows):
            did = str(doc_col[i].as_py()) if doc_col is not None else str(i)
            if did in seen_docs and len(raw_rows) + (table.num_rows - i) > needed:
                continue
            seen_docs.add(did)
            img_entry = img_col[i].as_py()
            img_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            answers = ans_col[i].as_py() or []
            raw_rows.append(
                {
                    "image": img,
                    "question": str(q_col[i].as_py()),
                    "answers": [str(a) for a in answers],
                    "docId": did,
                }
            )
            if len(raw_rows) >= needed:
                break
    else:
        from datasets import load_dataset

        ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
        for row in ds:
            raw_rows.append(
                {
                    "image": row["image"].convert("RGB"),
                    "question": str(row["question"]),
                    "answers": [str(a) for a in (row.get("answers") or [])],
                    "docId": str(row.get("docId", len(raw_rows))),
                }
            )
            if len(raw_rows) >= needed:
                break

    samples: List[PublicEvalSample] = []
    answerable_n = min(limit, len(raw_rows))
    cal_ans = int(answerable_n * cal_fraction)
    for i in range(answerable_n):
        row = raw_rows[i]
        answers = row["answers"]
        primary = answers[0] if answers else ""
        samples.append(
            PublicEvalSample(
                doc_id=f"docvqa_ans_{i:04d}",
                doc_type=DocumentType.DOCVQA,
                image=row["image"],
                ground_truth={"answer": primary},
                should_abstain_fields=[],
                conflict_fields=[],
                split="cal" if i < cal_ans else "test",
                category="docvqa_answerable",
                question=row["question"],
                acceptable_answers=answers,
                source_benchmark="lmms-lab/DocVQA",
            )
        )

    # Build topic-matched unanswerable probes (e.g., ask a date/person/numeric question from another doc
    # that shares the same question topic as the target doc's own question, while guaranteeing different docId)
    unans_n = min(unanswerable_count, max(0, len(raw_rows) - answerable_n))
    cal_unans = int(unans_n * cal_fraction)
    by_topic: Dict[str, List[int]] = {}
    for idx in range(answerable_n):
        by_topic.setdefault(_question_topic(raw_rows[idx]["question"]), []).append(idx)

    for j in range(unans_n):
        img_row = raw_rows[answerable_n + j]
        target_topic = _question_topic(img_row["question"])
        candidates = [
            idx for idx in by_topic.get(target_topic, list(range(answerable_n)))
            if raw_rows[idx]["docId"] != img_row["docId"]
        ]
        if not candidates:
            candidates = [idx for idx in range(answerable_n) if raw_rows[idx]["docId"] != img_row["docId"]]
        donor_idx = candidates[(j * 5 + 3) % len(candidates)]
        donor_q = raw_rows[donor_idx]["question"]
        samples.append(
            PublicEvalSample(
                doc_id=f"docvqa_unans_{j:04d}",
                doc_type=DocumentType.DOCVQA,
                image=img_row["image"],
                ground_truth={"answer": None},
                should_abstain_fields=["answer"],
                conflict_fields=[],
                split="cal" if j < cal_unans else "test",
                category="docvqa_unanswerable",
                question=donor_q,
                acceptable_answers=[],
                source_benchmark="lmms-lab/DocVQA+TopicMatchedUnanswerable",
            )
        )

    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples
