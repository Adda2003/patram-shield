# PatramShield: Verifiable, Conformal Zero-Silent-Error Document Intelligence for Patram 1.5

**Hackathon:** Patram Innovision Hackathon by BharatGen — **Track 3: Zero Silent Errors**
**Core Model:** `bharatgenai/Patram1.5-7B` (Apache-2.0) | **Author:** Adarsh Kumar (IIT Delhi)

---

## 1. Problem & Impact

In Indian GST invoicing, DISCOM utility billing, and clinical pathology, a **silent error** (wrong extracted value accepted downstream) causes far more harm than flagging an uncertain field for review. Greedy VLM outputs and verbal self-confidence are poorly calibrated. **PatramShield** wraps `bharatgenai/Patram1.5-7B` to mathematically bound **Silent Error Rate (SER)** beneath a target SLA $\alpha$ (e.g., $1\%$) while maximizing straight-through automation.

## 2. 5-Layer Architecture

`Patram1.5-7B` remains the sole reader (no external OCR), augmented by four lightweight reliability layers around **OCR 3.0** and **native abstention**:

- **L0 Scan Telemetry (<20ms CPU):** Laplacian blur, contrast, ink density, skew; fast-rejects unreadable scans before GPU spend.
- **L1 Patram 1.5 + White-Box Token Logprobs:** Greedy JSON (`do_sample=False`, `output_scores=True`); maps each JSON value span to exact `min_token_prob`, `min_top1_top2_margin` ($p_{(1)}-p_{(2)}$), and entropy — isolating single-digit ambiguity (`3` vs `8`) at zero extra GPU cost.
- **L2 Deterministic Invariants (0ms GPU):** 15-char Indian GSTIN Mod-36 checksum, CGST=SGST, `subtotal+CGST+SGST=grand_total`, date order; meter math (`present-previous=units`) & tariff slab; clinical bounds + Hb flag consistency; `CORD-v2` receipt math.
- **L3 Adaptive OCR 3.0 Re-Read (Suspect Fields Only):** Skips fields passing strong invariants cleanly. Pass 2A runs first and immediately accepts `SELF_CORRECTED` if a failed hard invariant is resolved (1 extra GPU call); enhanced-image Pass 2B runs only on genuinely degraded scans when needed.
- **L4 Split Conformal Risk Control (CRC):** Combines token risk (`0.25x` discounted on clean strong-invariant pass), scan quality, invariants, and escalation into $r_i \in [0,1]$, calibrating $\hat{\tau}(\alpha)$ on held-out calibration fields via $(\sum \mathbf{1}[r_i \le \tau, e_i=1]+1)/(n_{\text{cal}}+1) \le \alpha$ so $\mathbb{E}[\text{SER}] \le \alpha$.

## 3. Experimental Setup & A100-80GB Benchmarks

All data is 100% safe (zero real PII), evaluated on `1x NVIDIA A100-SXM4-80GB`: **(1) `PatramSafe-India-90`** (`scripts/generate_dataset.py`, 90 synthetic Indian GST/Electricity/Lab docs: 30 cal / 60 test = 250 / 500 fields across clean, 5 degradations, ink-smudged abstentions, and conflict traps); **(2) Public `CORD-v2`** (`naver-clova-ix/cord-v2`, CC-BY-4.0, 100 receipts: 40 cal / 60 test = 160 / 240 fields; optional online `DocVQA` loader also ships in `public_loaders.py`); **(3) 4-Way Quantization (`bf16`/`fp16`/`int8`/`nf4`)** on 18 held-out test docs (150 fields) reusing the 250-field calibrated controller at transparent A100 pricing (`\$1.89/hr`).

<!-- GPU_RESULTS_START -->
**Verified Hardware:** `1x NVIDIA A100-SXM4-80GB` | **Model:** `bharatgenai/Patram1.5-7B` (`bf16`) | **Run UTC:** `2026-12-23T02:26:27Z`

#### PatramSafe-India-90 (Target SER $\alpha = 0.01$)

| Ablation | Silent Error Rate (SER) | Selective Acc | Automation Rate | Unreadable Abst. F1 | Error-Det. F1 | AURC | ECE | Avg GPU Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_vanilla` | 20.60% | 79.15% | 98.8% | 0.800 | 0.104 | 0.1871 | 0.1058 | 1.00 |
| `native_abstention` | 15.20% | 83.76% | 93.6% | 0.390 | 0.457 | 0.1447 | 0.0597 | 1.00 |
| `scan_and_invariants` | 2.40% | 96.83% | 75.6% | 0.210 | 0.888 | 0.0369 | 0.0708 | 0.88 |
| `logprobs_and_conformal` | 0.20% | 99.60% | 50.2% | 0.210 | 0.641 | 0.0365 | 0.0471 | 0.88 |
| `full_patram_shield` | 0.20% | 99.61% | 51.0% | 0.208 | 0.645 | 0.0356 | 0.0465 | 1.55 |

#### PatramSafe-India-90 — Multi-$\alpha$ Conformal SLA Calibration

| Target SLA ($\alpha$) | Calibrated $\hat{\tau}$ | Empirical SER | Selective Acc | Automation Rate | Guarantee ($\text{SER} \le \alpha$) |
|---:|---:|---:|---:|---:|:---:|
| 0.5% | 0.0014 | 0.20% | 99.21% | 25.2% | PASS |
| 1.0% | 0.0200 | 0.20% | 99.61% | 51.0% | PASS |
| 2.0% | 0.2529 | 0.60% | 99.18% | 73.2% | PASS |
| 5.0% | 0.9500 | 2.00% | 97.35% | 75.6% | PASS |

#### CORD-v2 (Target SER $\alpha = 0.01$)

| Ablation | Silent Error Rate (SER) | Selective Acc | Automation Rate | Unreadable Abst. F1 | Error-Det. F1 | AURC | ECE | Avg GPU Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_vanilla` | 20.42% | 75.74% | 84.2% | 0.800 | 0.608 | 0.2359 | 0.1262 | 1.00 |
| `native_abstention` | 19.17% | 76.77% | 82.5% | 0.828 | 0.646 | 0.2351 | 0.1163 | 1.00 |
| `scan_and_invariants` | 15.42% | 77.84% | 69.6% | 0.830 | 0.667 | 0.2420 | 0.1247 | 0.97 |
| `logprobs_and_conformal` | 0.42% | 96.43% | 11.7% | 0.830 | 0.599 | 0.1623 | 0.1211 | 0.97 |
| `full_patram_shield` | 0.42% | 96.00% | 10.4% | 0.808 | 0.593 | 0.1873 | 0.1346 | 2.10 |

#### GPU Speed, Cost & Quantization Effects

| Quantization | Measured GPU | GPU Rate | Peak VRAM | Median Latency | Pages / Min | Cost / 1k Pages | PatramShield SER | Automation Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16` | 1x NVIDIA A100-SXM4-80GB | \$1.89/hr | 16.48 GB | 2.79s | 21.5 | \$1.46 | 0.00% | 70.7% |
| `fp16` | 1x NVIDIA A100-SXM4-80GB | \$1.89/hr | 16.48 GB | 2.82s | 21.3 | \$1.48 | 0.00% | 70.7% |
| `int8` | 1x NVIDIA A100-SXM4-80GB | \$1.89/hr | 10.67 GB | 6.39s | 9.4 | \$3.35 | 0.00% | 68.0% |
| `nf4` | 1x NVIDIA A100-SXM4-80GB | \$1.89/hr | 13.59 GB | 3.30s | 18.2 | \$1.73 | 0.00% | 65.3% |
<!-- GPU_RESULTS_END -->

**Key Results:** On `PatramSafe-India-90`, PatramShield cuts SER **103×** (`20.60%` → **`0.20%`**), hits **99.61%** selective accuracy at **51.0%** automation ($\alpha=1\%$) and **73.2%** automation at **0.60% SER** ($\alpha=2\%$), passing **4/4** Conformal SLAs ($\alpha \in \{0.5\%,1\%,2\%,5\%\}$). Layer 3 strictly improves over Layer 4 alone on accuracy (`99.61%` vs `99.60%`), automation (`51.0%` vs `50.2%`), AURC (`0.0356` vs `0.0365`), and ECE (`0.0465` vs `0.0471`), recovering live slips (`gst_06_clean`: `36881.88 → 36681.88` in 2 calls). On public `CORD-v2`, SER drops **48.6×** (`20.42%` → **`0.42%`**) with `0.808–0.830` Unreadable Abstention F1.

## 4. Quantization, Failure Analysis & Honest Limitations

1. **4-Way Quantization (`bf16`/`fp16`/`int8`/`nf4`):** Skipping Patram 1.5's custom vision encoder, projector, `norm`, and `lm_head` via `llm_int8_skip_modules` stabilizes all 4 precisions at **0.00% SER** and **100% selective accuracy**: `bf16` (`16.48 GB`, `2.79s/pg`, `21.5 pg/min`, `\$1.46/1k`, `70.7%` auto) and `fp16` (`16.48 GB`, `2.82s/pg`, `\$1.48/1k`, `70.7%` auto) lead speed; **`int8` (`10.67 GB`, `6.39s/pg`, `\$3.35/1k`, `68.0%` auto)** and **`nf4` (`13.59 GB`, `3.30s/pg`, `18.2 pg/min`, `\$1.73/1k`, `65.3%` auto)** both fit on a single 16 GB T4 (unquantized vision layers explain VRAM above text-only 7B LLMs).
2. **Unconstrained Strings & Abstention Precision vs. Recall:** Free-text fields lacking algebraic invariants (`consumer_name`, `CORD-v2` receipts without subtotal/tax) remain hardest; on `CORD-v2`, `logprobs_and_conformal` (`11.7%` auto, `0.1623` AURC) edges out `full_patram_shield` (`10.4%` auto, `0.1873` AURC) due to sparse algebraic anchors. On `PatramSafe-India-90`, `baseline_vanilla`'s `0.800` Unreadable Abstention F1 is an artifact of hallucinating wrong values across all blurred scans (`SER=20.60%`, `FP=0` only because it barely abstains), whereas PatramShield raises **Unreadable Abstention Recall from `0.667` → `0.889`** while conservatively fast-rejecting severely blurred scans via Layer 0 at 0 GPU cost (`Error-Det. F1 = 0.888` at L2, `0.645` full CRC).
3. **Conformal Exchangeability:** Split CRC assumes calibration-test exchangeability; major domain shifts (e.g., handwritten regional scripts) require periodic recalibration on 30–50 newly audited pages.

## 5. Production Readiness & Next Steps

PatramShield ships as an installable package, reproducible CLI (`eval/run_benchmark.py`), 1-click GPU notebook, 22-test `pytest` suite, and FastAPI Audit Workbench (`api/server.py`, `web/`) with an 87-doc GPU replay cache (`24/24` dropdown samples live offline), interactive $\alpha$-SLA slider, token-prob bars, invariant checks, and re-read diffs. **Next:** add e-Way Bill & HSN-slab verifiers, Layer 3 table-crop zooming, and online weighted CRC for drift adaptation.
