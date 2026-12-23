"""Public Hugging Face document benchmark loaders (CORD-v2 and DocVQA + unanswerable probes)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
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
    question: Optional[str] = None
    acceptable_answers: Optional[List[str]] = None
    source_benchmark: str = ""


def _parse_money(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    # Handle European/Indonesian comma decimals or thousands separators carefully
    cleaned = re.sub(r"[^0-9.,\-]", "", s)
    if not cleaned:
        return None
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(",") == 1 and len(cleaned.split(",")[1]) == 2:
        cleaned = cleaned.replace(",", ".")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def load_cord_v2_subset(
    limit: int = 100,
    split: str = "test",
    cal_fraction: float = 0.3,
    local_parquet: Optional[str] = None,
) -> List[PublicEvalSample]:
    """Load naver-clova-ix/cord-v2 (CC-BY-4.0) test receipts into normalized PatramShield samples.

    Supports both offline local parquet (via pyarrow, for compute nodes without internet)
    and Hugging Face datasets online loading.
    """
    import io
    from pathlib import Path

    default_local = Path(__file__).resolve().parents[3] / "data" / "cord_v2" / f"{split}.parquet"
    parquet_path = Path(local_parquet) if local_parquet else (default_local if default_local.exists() else None)

    rows_iter: List[Tuple[Image.Image, str]] = []
    if parquet_path is not None and parquet_path.exists():
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path)
        n = min(limit, table.num_rows)
        img_col = table["image"]
        gt_col = table["ground_truth"]
        for i in range(n):
            img_entry = img_col[i].as_py()
            img_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            rows_iter.append((img, gt_col[i].as_py()))
    else:
        from datasets import load_dataset

        ds = load_dataset("naver-clova-ix/cord-v2", split=split)
        n = min(limit, len(ds))
        for i in range(n):
            row = ds[i]
            rows_iter.append((row["image"].convert("RGB"), row["ground_truth"]))

    n = len(rows_iter)
    cal_n = int(n * cal_fraction)
    samples: List[PublicEvalSample] = []

    for i, (img, gt_str) in enumerate(rows_iter):
        gt_raw = json.loads(gt_str).get("gt_parse", {})

        sub_obj = gt_raw.get("sub_total") or {}
        tot_obj = gt_raw.get("total") or {}
        menu = gt_raw.get("menu") or []
        if isinstance(menu, dict):
            menu = [menu]

        subtotal = _parse_money(sub_obj.get("subtotal_price")) if isinstance(sub_obj, dict) else None
        tax = _parse_money(sub_obj.get("tax_price")) if isinstance(sub_obj, dict) else None
        total = _parse_money(tot_obj.get("total_price")) if isinstance(tot_obj, dict) else None
        line_items = len(menu) if isinstance(menu, list) and len(menu) > 0 else None

        should_abstain = [k for k, v in [("subtotal", subtotal), ("tax", tax)] if v is None]

        samples.append(
            PublicEvalSample(
                doc_id=f"cord_{split}_{i:04d}",
                doc_type=DocumentType.CORD_RECEIPT,
                image=img,
                ground_truth={
                    "subtotal": subtotal,
                    "tax": tax,
                    "total": total,
                    "line_item_count": line_items,
                },
                should_abstain_fields=should_abstain,
                conflict_fields=[],
                split="cal" if i < cal_n else "test",
                source_benchmark="naver-clova-ix/cord-v2",
            )
        )
    return samples


def load_docvqa_subset(
    limit: int = 100,
    unanswerable_count: int = 25,
    seed: int = 20261223,
    cal_fraction: float = 0.3,
) -> List[PublicEvalSample]:
    """Load lmms-lab/DocVQA (Apache-2.0) validation subset + deterministic cross-doc unanswerable probes."""
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
    raw_rows: List[Dict[str, Any]] = []
    for row in ds:
        raw_rows.append(row)
        if len(raw_rows) >= limit + unanswerable_count:
            break

    rng = random.Random(seed)
    samples: List[PublicEvalSample] = []

    answerable_n = min(limit, len(raw_rows))
    cal_ans = int(answerable_n * cal_fraction)
    for i in range(answerable_n):
        row = raw_rows[i]
        answers = row.get("answers") or []
        primary = answers[0] if answers else ""
        samples.append(
            PublicEvalSample(
                doc_id=f"docvqa_ans_{i:04d}",
                doc_type=DocumentType.DOCVQA,
                image=row["image"].convert("RGB"),
                ground_truth={"answer": primary},
                should_abstain_fields=[],
                conflict_fields=[],
                split="cal" if i < cal_ans else "test",
                question=row["question"],
                acceptable_answers=[str(a) for a in answers],
                source_benchmark="lmms-lab/DocVQA",
            )
        )

    # Create deterministic cross-document unanswerable probes (question from doc A paired with unrelated doc B)
    unans_n = min(unanswerable_count, max(0, len(raw_rows) - answerable_n))
    cal_unans = int(unans_n * cal_fraction)
    for j in range(unans_n):
        img_row = raw_rows[answerable_n + j]
        # Pair with a question from a distant answerable document so the answer is absent
        donor_idx = (j * 7 + 13) % max(1, answerable_n)
        donor_q = raw_rows[donor_idx]["question"]
        samples.append(
            PublicEvalSample(
                doc_id=f"docvqa_unans_{j:04d}",
                doc_type=DocumentType.DOCVQA,
                image=img_row["image"].convert("RGB"),
                ground_truth={"answer": None},
                should_abstain_fields=["answer"],
                conflict_fields=[],
                split="cal" if j < cal_unans else "test",
                question=donor_q,
                acceptable_answers=[],
                source_benchmark="lmms-lab/DocVQA+UnanswerableProbes",
            )
        )

    rng.shuffle(samples)
    return samples
