"""Unit tests for white-box JSON value-span token-logprob alignment and robust JSON parsing."""

from patram_shield.patram_backend import (
    TokenStepStat,
    canonicalize_model_id,
    extract_field_token_confidences,
    parse_json_response,
)


def test_parse_json_response_fenced_and_abstentions():
    raw = """```json
    {
      "invoice_number": "INV-2026-10022",
      "grand_total": 11800.0,
      "seller_gstin": null,
      "due_date": "I don't know - text is smudged",
      "_abstentions": {"seller_gstin": "Ink blot obscures GSTIN"}
    }
    ```"""
    parsed, abstentions = parse_json_response(raw)
    assert parsed["invoice_number"] == "INV-2026-10022"
    assert parsed["grand_total"] == 11800.0
    assert parsed["seller_gstin"] is None
    assert parsed["due_date"] is None
    assert "seller_gstin" in abstentions
    assert "due_date" in abstentions


def test_extract_field_token_confidences_isolates_uncertain_digit():
    # Simulate generated JSON tokens where the digit "8" inside grand_total has low confidence
    tokens = [
        TokenStepStat('{"invoice_number": "', 0.99, 0.005, 0.05),
        TokenStepStat("INV-123", 0.98, 0.01, 0.08),
        TokenStepStat('", "grand_total": ', 0.99, 0.005, 0.04),
        TokenStepStat("14", 0.97, 0.02, 0.12),
        TokenStepStat("8", 0.52, 0.44, 0.92),  # Ambiguous digit!
        TokenStepStat("20.0", 0.96, 0.02, 0.14),
        TokenStepStat(', "seller_gstin": ', 0.99, 0.005, 0.04),
        TokenStepStat("null", 0.94, 0.03, 0.18),
        TokenStepStat("}", 0.99, 0.001, 0.02),
    ]
    raw_text = "".join(t.token_text for t in tokens)
    confs = extract_field_token_confidences(raw_text, tokens, ["invoice_number", "grand_total", "seller_gstin"])

    assert confs["invoice_number"].source == "whitebox_logprobs"
    assert confs["invoice_number"].min_token_prob == 0.98
    assert confs["invoice_number"].min_top1_top2_margin == 0.97

    # Weakest token inside grand_total must capture the exact ambiguous digit "8"
    assert confs["grand_total"].min_token_prob == 0.52
    assert abs(confs["grand_total"].min_top1_top2_margin - 0.08) < 1e-4
    assert confs["grand_total"].num_tokens == 3

    assert confs["seller_gstin"].min_token_prob == 0.94


def test_canonicalize_model_id_strips_local_cluster_paths(tmp_path):
    assert canonicalize_model_id("bharatgenai/Patram1.5-7B") == "bharatgenai/Patram1.5-7B"
    assert canonicalize_model_id("/scratch/hpc/models/Patram1.5-7B") == "bharatgenai/Patram1.5-7B"
    assert canonicalize_model_id(r"C:\models\Patram1.5-7B") == "bharatgenai/Patram1.5-7B"

    local_dir = tmp_path / "custom_ckpt"
    local_dir.mkdir()
    (local_dir / ".download_source.txt").write_text("source_repo=bharatgenai/Patram1.5-7B\n", encoding="utf-8")
    assert canonicalize_model_id(str(local_dir)) == "bharatgenai/Patram1.5-7B"
