"""Layer 1: Patram 1.5 (7B) inference backends and white-box field-level token logprob alignment."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from patram_shield.schemas import DocumentType, FIELD_SPECS, TokenConfidence


@dataclass
class TokenStepStat:
    token_text: str
    top1_prob: float
    top2_prob: float
    entropy: float


@dataclass
class GenerationResult:
    raw_text: str
    parsed_fields: Dict[str, Any]
    abstention_reasons: Dict[str, str]
    token_confidences: Dict[str, TokenConfidence]
    latency_ms: float
    backend_mode: str
    model_id: str
    peak_vram_gb: Optional[float] = None
    tokens_generated: int = 0


def image_sha256(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


_BNB_SKIP_MODULES = [
    "visual",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "merger",
    "connector",
    "lm_head",
    "norm",
]


def canonicalize_model_id(model_id: str) -> str:
    """Normalize local checkpoint directories to canonical HF repo IDs so cluster paths never leak."""
    raw = str(model_id or "").strip()
    if not raw:
        return "bharatgenai/Patram1.5-7B"
    p = Path(raw)
    src_marker = p / ".download_source.txt"
    if src_marker.exists():
        for line in src_marker.read_text(encoding="utf-8").splitlines():
            if line.startswith("source_repo="):
                val = line.split("=", 1)[1].strip()
                if val:
                    return val
    cleaned = raw.rstrip("/\\")
    if (
        cleaned.endswith("Patram1.5-7B")
        and ("/" in cleaned or "\\" in cleaned)
        and cleaned != "bharatgenai/Patram1.5-7B"
    ):
        return "bharatgenai/Patram1.5-7B"
    return raw


def build_extraction_prompt(
    doc_type: DocumentType,
    use_abstention: bool = True,
    question: Optional[str] = None,
) -> str:
    """Build an OCR 3.0 prompt tailored to BharatGen Patram 1.5."""
    if doc_type == DocumentType.DOCVQA:
        q = question or "What is the main subject of this document?"
        if use_abstention:
            return (
                f"Question: {q}\n"
                "Answer using ONLY evidence visibly printed on this document image. "
                "Return strict JSON with keys: \"answer\" (string or null) and \"_abstentions\" (object mapping \"answer\" to reason if abstaining). "
                "If the document does not contain the answer, or the text is unreadable/blurred/conflicting, "
                "set \"answer\" to null and explain why in \"_abstentions\". Do not guess."
            )
        return (
            f"Question: {q}\n"
            "Return strict JSON with key \"answer\" containing the concise answer from the document."
        )

    specs = FIELD_SPECS[doc_type]
    schema_lines = [
        f'- "{s.name}" ({s.field_type}): {s.description}. Format: {s.format_hint}.'
        for s in specs
    ]
    schema_block = "\n".join(schema_lines)
    base = (
        f"Extract the following fields from this {doc_type.value.replace('_', ' ')} as a single flat JSON object:\n"
        f"{schema_block}\n"
        "Use exact normalized formats (YYYY-MM-DD for dates, plain numbers without currency symbols or commas for numeric fields)."
    )
    if use_abstention:
        base += (
            "\nCRITICAL ABSTENTION RULE: If any field is missing, blank, smudged, occluded, blurred, "
            "illegible, or has conflicting values on the page, DO NOT GUESS — set that field's value to null "
            "and add an entry in a \"_abstentions\" object mapping that field name to a brief reason. "
            "Output valid JSON only."
        )
    else:
        base += "\nOutput valid JSON only."
    return base


def build_targeted_reread_prompt(
    doc_type: DocumentType,
    suspect_fields: List[str],
    invariant_hints: List[str],
    question: Optional[str] = None,
) -> str:
    """Build a short, focused OCR 3.0 re-read prompt targeting ONLY suspect fields."""
    if doc_type == DocumentType.DOCVQA:
        q = question or "Answer the question."
        return (
            f"Carefully re-read the document to verify the answer to: {q}\n"
            "Inspect every character closely. If the answer is genuinely absent, illegible, or contradictory, "
            "return {\"answer\": null, \"_abstentions\": {\"answer\": \"reason\"}}. "
            "Otherwise return {\"answer\": \"<verified value>\", \"_abstentions\": {}}."
        )

    spec_map = {s.name: s for s in FIELD_SPECS[doc_type]}
    lines = []
    for fname in suspect_fields:
        s = spec_map.get(fname)
        if s:
            lines.append(f'- "{s.name}" ({s.field_type}): {s.description} [{s.format_hint}]')
        else:
            lines.append(f'- "{fname}"')

    hint_block = ""
    if invariant_hints:
        hint_block = "\nPotential inconsistency detected in first pass:\n" + "\n".join(f"* {h}" for h in invariant_hints)

    return (
        "Targeted OCR 3.0 verification pass. Carefully inspect the document ONLY for these fields:\n"
        + "\n".join(lines)
        + hint_block
        + "\nDouble-check every single digit, decimal point, letter, and sign directly from the image. "
        "If a field is unreadable, smudged, missing, or genuinely contradictory on the document itself, "
        "set it to null and explain in \"_abstentions\". Output valid JSON only."
    )


def parse_json_response(raw_text: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Robustly extract JSON payload and optional _abstentions map from model output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text

    # Fallback: locate outermost braces
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    parsed: Dict[str, Any] = {}
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        # Lightweight regex recovery for simple flat key-value pairs
        for m in re.finditer(r'"([a-zA-Z0-9_]+)"\s*:\s*("([^"\\]|\\.)*"|null|true|false|-?\d+(?:\.\d+)?)', candidate):
            k = m.group(1)
            raw_v = m.group(2)
            try:
                parsed[k] = json.loads(raw_v)
            except json.JSONDecodeError:
                parsed[k] = raw_v.strip('"')

    abstentions: Dict[str, str] = {}
    raw_abs = parsed.pop("_abstentions", None)
    if isinstance(raw_abs, dict):
        for k, v in raw_abs.items():
            if v is not None:
                abstentions[str(k)] = str(v)

    # Detect explicit natural-language abstention phrases inside string values
    abstain_phrases = (
        "i don't know",
        "i do not know",
        "cannot be determined",
        "not visible",
        "unreadable",
        "illegible",
        "not present",
        "not found",
        "missing",
        "abstain",
        "n/a",
    )
    for k, v in list(parsed.items()):
        if isinstance(v, str) and v.strip().lower() in abstain_phrases:
            abstentions.setdefault(k, f"Model explicitly abstained: {v!r}")
            parsed[k] = None
        elif isinstance(v, str) and any(p in v.strip().lower() for p in ("i don't know", "i do not know", "unreadable", "illegible")):
            if len(v.strip()) < 90:
                abstentions.setdefault(k, f"Model abstention text: {v.strip()}")
                parsed[k] = None

    return parsed, abstentions


def _locate_json_value_spans(raw_text: str, field_names: List[str]) -> Dict[str, Tuple[int, int]]:
    """Find character (start, end) span of each field's JSON value inside raw_text."""
    spans: Dict[str, Tuple[int, int]] = {}
    for fname in field_names:
        pattern = re.compile(
            rf'"{re.escape(fname)}"\s*:\s*("(?:[^"\\]|\\.)*"|null|true|false|-?\d+(?:\.\d+)?)',
            flags=re.DOTALL,
        )
        m = pattern.search(raw_text)
        if m:
            val_start, val_end = m.span(1)
            # Exclude surrounding quotes for strings so confidence reflects value tokens only
            raw_val = m.group(1)
            if len(raw_val) >= 2 and raw_val[0] == '"' and raw_val[-1] == '"':
                val_start += 1
                val_end -= 1
            spans[fname] = (val_start, val_end)
    return spans


def extract_field_token_confidences(
    raw_text: str,
    token_stats: List[TokenStepStat],
    field_names: List[str],
) -> Dict[str, TokenConfidence]:
    """Align per-step token probabilities/entropies to exact JSON value character spans."""
    if not token_stats:
        return {
            f: TokenConfidence(
                min_token_prob=0.5,
                geo_mean_prob=0.5,
                mean_entropy=1.0,
                min_top1_top2_margin=0.25,
                num_tokens=0,
                source="fallback_uniform",
            )
            for f in field_names
        }

    # Build character offsets for each generated token
    reconstructed = "".join(t.token_text for t in token_stats)
    token_ranges: List[Tuple[int, int, TokenStepStat]] = []
    cursor = 0
    for ts in token_stats:
        n = len(ts.token_text)
        token_ranges.append((cursor, cursor + n, ts))
        cursor += n

    # Align against reconstructed text (which matches raw_text up to leading/trailing whitespace)
    spans = _locate_json_value_spans(reconstructed, field_names)
    confidences: Dict[str, TokenConfidence] = {}

    for fname in field_names:
        span = spans.get(fname)
        if span is None or span[0] >= span[1]:
            confidences[fname] = TokenConfidence(
                min_token_prob=0.5,
                geo_mean_prob=0.5,
                mean_entropy=1.0,
                min_top1_top2_margin=0.25,
                num_tokens=0,
                source="fallback_uniform",
            )
            continue

        s_start, s_end = span
        matched = [
            ts
            for (t_start, t_end, ts) in token_ranges
            if t_end > s_start and t_start < s_end and ts.token_text.strip() != ""
        ]
        if not matched:
            confidences[fname] = TokenConfidence(
                min_token_prob=0.5,
                geo_mean_prob=0.5,
                mean_entropy=1.0,
                min_top1_top2_margin=0.25,
                num_tokens=0,
                source="fallback_uniform",
            )
            continue

        probs = [max(1e-7, min(1.0, m.top1_prob)) for m in matched]
        margins = [max(0.0, min(1.0, m.top1_prob - m.top2_prob)) for m in matched]
        entropies = [max(0.0, m.entropy) for m in matched]

        geo_mean = float(math.exp(sum(math.log(p) for p in probs) / len(probs)))
        confidences[fname] = TokenConfidence(
            min_token_prob=round(float(min(probs)), 4),
            geo_mean_prob=round(geo_mean, 4),
            mean_entropy=round(float(sum(entropies) / len(entropies)), 4),
            min_top1_top2_margin=round(float(min(margins)), 4),
            num_tokens=len(matched),
            source="whitebox_logprobs",
        )

    return confidences


class PatramBackend(ABC):
    """Abstract interface for Patram 1.5 document inference."""

    mode: str = "abstract"
    model_id: str = "bharatgenai/Patram1.5-7B"

    @abstractmethod
    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        raise NotImplementedError


class HuggingFacePatramBackend(PatramBackend):
    """Real bharatgenai/Patram1.5-7B Transformers backend with white-box token logprobs."""

    mode = "hf"

    def __init__(
        self,
        model_id: str = "bharatgenai/Patram1.5-7B",
        quantization: str = "nf4",  # "bf16" | "fp16" | "int8" | "nf4"
        device_map: str = "auto",
        hf_token: Optional[str] = None,
    ) -> None:
        import importlib.util
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._load_source = model_id
        self.model_id = canonicalize_model_id(model_id)
        self.quantization = quantization
        is_local = Path(model_id).exists()
        token = None if is_local else (hf_token or os.environ.get("HF_TOKEN"))
        has_accelerate = importlib.util.find_spec("accelerate") is not None

        proc_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if token is not None:
            proc_kwargs["token"] = token
        self.processor = AutoProcessor.from_pretrained(self._load_source, **proc_kwargs)

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
        }
        if token is not None:
            load_kwargs["token"] = token
        if device_map is not None and has_accelerate:
            load_kwargs["device_map"] = device_map

        if quantization == "bf16":
            load_kwargs["torch_dtype"] = torch.bfloat16
        elif quantization == "fp16":
            load_kwargs["torch_dtype"] = torch.float16
        elif quantization in {"int8", "nf4"}:
            from transformers import BitsAndBytesConfig

            compute_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else torch.float16
            )
            if torch.cuda.is_available() and torch.cuda.device_count() == 1:
                load_kwargs["device_map"] = {"": 0}
            elif device_map is not None:
                load_kwargs["device_map"] = device_map

            if quantization == "int8":
                load_kwargs["torch_dtype"] = compute_dtype
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_skip_modules=list(_BNB_SKIP_MODULES),
                )
            else:
                load_kwargs["torch_dtype"] = compute_dtype
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                    llm_int8_skip_modules=list(_BNB_SKIP_MODULES),
                )
        else:
            raise ValueError(f"Unsupported quantization mode: {quantization!r}")

        model = AutoModelForImageTextToText.from_pretrained(self._load_source, **load_kwargs)
        if "device_map" not in load_kwargs and torch.cuda.is_available():
            model = model.to("cuda")
        self.model = model.eval()

    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        import torch

        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        text = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(text=text, images=[rgb], return_tensors="pt")
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            gen_out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )

        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = gen_out.sequences[0, prompt_len:]
        scores = gen_out.scores  # tuple of (1, vocab_size)

        token_stats: List[TokenStepStat] = []
        tokenizer = self.processor.tokenizer
        for step_idx, step_logits in enumerate(scores):
            if step_idx >= len(gen_ids):
                break
            tid = int(gen_ids[step_idx].item())
            if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                break
            logits_1d = step_logits[0].float()
            topk_vals, _ = torch.topk(logits_1d, k=min(32, logits_1d.shape[-1]))
            log_z = torch.logsumexp(logits_1d, dim=-1)
            topk_probs = torch.exp(topk_vals - log_z)
            top1_p = float(topk_probs[0].item())
            top2_p = float(topk_probs[1].item()) if len(topk_probs) > 1 else 0.0
            # Approximate Shannon entropy over top-32 + residual mass
            p_sum = float(topk_probs.sum().item())
            rem = max(0.0, 1.0 - p_sum)
            ent = float(-torch.sum(topk_probs * torch.log(torch.clamp(topk_probs, min=1e-12))).item())
            if rem > 1e-6:
                ent += -rem * math.log(rem)
            tok_str = tokenizer.decode([tid], skip_special_tokens=True)
            token_stats.append(TokenStepStat(token_text=tok_str, top1_prob=top1_p, top2_prob=top2_p, entropy=ent))

        raw_text = self.processor.post_process_image_text_to_text(gen_out.sequences[:, prompt_len:])[0].strip()
        parsed_fields, abstentions = parse_json_response(raw_text)
        token_confs = extract_field_token_confidences(raw_text, token_stats, field_names)

        peak_vram = None
        if torch.cuda.is_available():
            peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            raw_text=raw_text,
            parsed_fields=parsed_fields,
            abstention_reasons=abstentions,
            token_confidences=token_confs,
            latency_ms=round(latency_ms, 2),
            backend_mode=f"hf_{self.quantization}",
            model_id=self.model_id,
            peak_vram_gb=peak_vram,
            tokens_generated=len(token_stats),
        )


class VLLMBackend(PatramBackend):
    """OpenAI-compatible vLLM client for hosted Patram 1.5 with token logprobs."""

    mode = "vllm"

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model_id: str = "bharatgenai/Patram1.5-7B",
        api_key: Optional[str] = None,
        timeout_sec: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_model_id = model_id
        self.model_id = canonicalize_model_id(model_id)
        self.api_key = api_key or os.environ.get("VLLM_API_KEY", "EMPTY")
        self.timeout_sec = timeout_sec

    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        t0 = time.perf_counter()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        payload = {
            "model": self._api_model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 5,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        choice = data["choices"][0]
        raw_text = choice["message"]["content"].strip()
        token_stats: List[TokenStepStat] = []
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        for item in lp_content:
            top_lps = item.get("top_logprobs") or []
            probs = [math.exp(x["logprob"]) for x in top_lps] if top_lps else [math.exp(item.get("logprob", -0.1))]
            probs.sort(reverse=True)
            top1_p = probs[0]
            top2_p = probs[1] if len(probs) > 1 else 0.0
            ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
            token_stats.append(TokenStepStat(token_text=item.get("token", ""), top1_prob=top1_p, top2_prob=top2_p, entropy=ent))

        parsed_fields, abstentions = parse_json_response(raw_text)
        token_confs = extract_field_token_confidences(raw_text, token_stats, field_names)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            raw_text=raw_text,
            parsed_fields=parsed_fields,
            abstention_reasons=abstentions,
            token_confidences=token_confs,
            latency_ms=round(latency_ms, 2),
            backend_mode="vllm",
            model_id=self.model_id,
            tokens_generated=len(token_stats),
        )


class ReplayBackend(PatramBackend):
    """Offline replay of previously recorded real GPU Patram 1.5 runs (results/cached_gpu_runs.json)."""

    mode = "replay"

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = Path(cache_path)
        self._records: Dict[str, Any] = {}
        self.model_id = "bharatgenai/Patram1.5-7B"
        if self.cache_path.exists():
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self._records = data.get("runs", {})
            self.model_id = canonicalize_model_id(data.get("model_id", self.model_id))

    def has_cache(self) -> bool:
        return bool(self._records)

    def generate_structured(
        self,
        image: Image.Image,
        prompt: str,
        field_names: List[str],
        max_new_tokens: int = 512,
        doc_id: Optional[str] = None,
        pass_tag: str = "pass1",
    ) -> GenerationResult:
        sha = image_sha256(image)
        entry = (
            self._records.get(f"{doc_id}::{pass_tag}")
            or self._records.get(f"{sha}::{pass_tag}")
            or self._records.get(doc_id or "")
            or self._records.get(sha)
        )
        if entry is None:
            raise KeyError(
                f"No recorded GPU run found for doc_id={doc_id!r} (pass={pass_tag}) in {self.cache_path}. "
                "Run notebooks/run_patram15_gpu_eval.ipynb on free Kaggle/Colab GPU or connect a live vLLM/HF backend."
            )
        confs = {
            k: TokenConfidence(**v) if isinstance(v, dict) else v
            for k, v in entry.get("token_confidences", {}).items()
        }
        for f in field_names:
            confs.setdefault(
                f,
                TokenConfidence(
                    min_token_prob=0.5,
                    geo_mean_prob=0.5,
                    mean_entropy=1.0,
                    min_top1_top2_margin=0.25,
                    num_tokens=0,
                    source="fallback_uniform",
                ),
            )
        return GenerationResult(
            raw_text=entry.get("raw_text", "{}"),
            parsed_fields=entry.get("parsed_fields", {}),
            abstention_reasons=entry.get("abstention_reasons", {}),
            token_confidences=confs,
            latency_ms=float(entry.get("latency_ms", 0.0)),
            backend_mode="replay_gpu_cache",
            model_id=canonicalize_model_id(entry.get("model_id", self.model_id)),
            peak_vram_gb=entry.get("peak_vram_gb"),
            tokens_generated=int(entry.get("tokens_generated", 0)),
        )
