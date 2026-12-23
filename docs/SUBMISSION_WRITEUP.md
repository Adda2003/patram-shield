# PatramShield: Conformal Zero-Silent-Error Document Extraction on Patram 1.5

**Hackathon:** Patram Innovision Hackathon by BharatGen (Track 3: Zero Silent Errors)
**Core Model:** `bharatgenai/Patram1.5-7B` (Apache-2.0) | **Author:** Adarsh Kumar (M.S. Research, IIT Delhi)

---

## 1. Problem

In Indian GST invoicing, DISCOM utility billing, and clinical pathology, a silent error (a wrong extracted value accepted downstream) causes far more damage than flagging an uncertain field for review. Greedy VLM decoding gives no risk bound, and verbal self-confidence is poorly calibrated. I built PatramShield around `bharatgenai/Patram1.5-7B` to bound the Silent Error Rate (SER) below an operator-chosen SLA $\alpha$ (e.g., $1\%$) while automating clean fields.

## 2. Five-Layer Architecture

`bharatgenai/Patram1.5-7B` remains the sole reader (no external OCR engine), wrapped in four lightweight verification layers built around OCR 3.0 and native abstention:

1. Layer 0 (Scan Telemetry, <20ms CPU) checks Laplacian blur, contrast, ink density, and skew to reject unreadable scans before GPU spend.
2. Layer 1 (Patram 1.5 + White-Box Token Logprobs) runs greedy JSON decoding (`do_sample=False`, `output_scores=True`) and maps each JSON value span to exact `min_token_prob`, `min_top1_top2_margin` ($p_{(1)}-p_{(2)}$), and entropy, isolating single-digit ambiguity (`3` vs `8`) at zero extra GPU cost.
3. Layer 2 (Deterministic Invariants, 0ms GPU) enforces the 15-character Indian GSTIN Mod-36 checksum, CGST=SGST, `subtotal+CGST+SGST=grand_total`, date order, meter math (`present-previous=units`) and tariff slab plausibility, clinical bounds plus Hb flag consistency, and `CORD-v2` receipt math.
4. Layer 3 (Adaptive OCR 3.0 Re-Read) runs only on suspect fields and skips fields passing strong invariants cleanly. Pass 2A runs first and immediately accepts `SELF_CORRECTED` if a failed hard invariant is resolved (1 extra GPU call); enhanced-image Pass 2B runs only on genuinely degraded scans when Pass 2A did not resolve the failure.
5. Layer 4 (Split Conformal Risk Control) combines token risk (`0.25x` discounted on clean strong-invariant passes), scan quality, invariants, and escalation outcomes into $r_i \in [0,1]$, calibrating $\hat{\tau}(\alpha)$ on held-out calibration fields via $(\sum \mathbf{1}[r_i \le \tau, e_i=1]+1)/(n_{\text{cal}}+1) \le \alpha$ so $\mathbb{E}[\text{SER}] \le \alpha$.

## 3. Experimental Setup and A100-80GB Benchmarks

All evaluation data contains zero real PII and was run on `1x NVIDIA A100-SXM4-80GB`: (1) `PatramSafe-India-90` (`scripts/generate_dataset.py`, 90 synthetic Indian GST/Electricity/Lab docs: 30 cal / 60 test = 250 / 500 fields across clean scans, 5 degradations, ink-smudged abstentions, and conflict traps); (2) public `CORD-v2` (`naver-clova-ix/cord-v2`, CC-BY-4.0, 100 receipts: 40 cal / 60 test = 160 / 240 fields; an optional online `DocVQA` loader also ships in `public_loaders.py`); and (3) a 4-way quantization sweep (`bf16`/`fp16`/`int8`/`nf4`) on 18 held-out test docs (150 fields) reusing the 250-field calibrated controller at transparent A100 pricing (`\$1.89/hr`).

<!-- GPU_RESULTS_START -->
**Hardware:** `1x NVIDIA A100-SXM4-80GB` | **Model:** `bharatgenai/Patram1.5-7B` (`bf16`) | **Run UTC:** `2026-12-23T02:26:27Z`

#### PatramSafe-India-90 (Target SER $\alpha = 0.01$)

| Ablation | Silent Error Rate (SER) | Selective Acc | Automation Rate | Unreadable Abst. F1 | Error-Det. F1 | AURC | ECE | Avg GPU Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_vanilla` | 20.60% | 79.15% | 98.8% | 0.800 | 0.104 | 0.1871 | 0.1058 | 1.00 |
| `native_abstention` | 15.20% | 83.76% | 93.6% | 0.390 | 0.457 | 0.1447 | 0.0597 | 1.00 |
| `scan_and_invariants` | 2.40% | 96.83% | 75.6% | 0.210 | 0.888 | 0.0369 | 0.0708 | 0.88 |
| `logprobs_and_conformal` | 0.20% | 99.60% | 50.2% | 0.210 | 0.641 | 0.0365 | 0.0471 | 0.88 |
| `full_patram_shield` | 0.20% | 99.61% | 51.0% | 0.208 | 0.645 | 0.0356 | 0.0465 | 1.55 |

#### PatramSafe-India-90: Multi-$\alpha$ Conformal SLA Calibration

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

On `PatramSafe-India-90`, PatramShield cuts SER by 103x (`20.60%` down to `0.20%`), reaching `99.61%` selective accuracy at `51.0%` automation ($\alpha=1\%$) and `73.2%` automation at `0.60%` SER ($\alpha=2\%$), passing 4/4 Conformal SLAs ($\alpha \in \{0.5\%,1\%,2\%,5\%\}$). Layer 3 improves over Layer 4 alone on selective accuracy (`99.61%` vs `99.60%`), automation (`51.0%` vs `50.2%`), AURC (`0.0356` vs `0.0365`), and ECE (`0.0465` vs `0.0471`), recovering live slips (`gst_06_clean`: `36881.88` corrected to `36681.88` in 2 GPU calls). On public `CORD-v2`, SER drops 48.6x (`20.42%` to `0.42%`) with `0.808-0.830` Unreadable Abstention F1.

## 4. Quantization, Failure Analysis, and Honest Limitations

Skipping Patram 1.5's custom vision encoder, projector, `norm`, and `lm_head` layers via `llm_int8_skip_modules` stabilizes all 4 precisions (`bf16`/`fp16`/`int8`/`nf4`) at `0.00%` SER and `100%` selective accuracy. `bf16` (`16.48 GB`, `2.79s/pg`, `21.5 pg/min`, `\$1.46/1k`, `70.7%` auto) and `fp16` (`16.48 GB`, `2.82s/pg`, `\$1.48/1k`, `70.7%` auto) are fastest; `int8` (`10.67 GB`, `6.39s/pg`, `\$3.35/1k`, `68.0%` auto) and `nf4` (`13.59 GB`, `3.30s/pg`, `18.2 pg/min`, `\$1.73/1k`, `65.3%` auto) both fit on a single 16 GB T4 GPU (keeping the vision layers unquantized explains why VRAM sits above text-only 7B LLMs).

Free-text fields without algebraic invariants (`consumer_name`, or `CORD-v2` receipts lacking subtotal/tax) remain the hardest failure mode. On `CORD-v2`, `logprobs_and_conformal` (`11.7%` auto, `0.1623` AURC) edges out `full_patram_shield` (`10.4%` auto, `0.1873` AURC) because sparse algebraic anchors leave Layer 3 with fewer hard checks to confirm re-reads. On `PatramSafe-India-90`, `baseline_vanilla`'s `0.800` Unreadable Abstention F1 is an artifact of hallucinating wrong values across blurred scans (`SER=20.60%`, `FP=0` only because it barely abstains). PatramShield lifts Unreadable Abstention Recall from `0.667` to `0.889` while Layer 0 conservatively rejects badly blurred scans at 0 GPU cost (`Error-Det. F1 = 0.888` at Layer 2, `0.645` with full CRC).

Split CRC also assumes calibration-test exchangeability; major domain shifts (such as handwritten regional scripts) require recalibrating $\hat{\tau}(\alpha)$ on 30-50 newly audited pages.

## 5. Codebase and Next Steps

PatramShield ships as an installable package, reproducible benchmark CLI (`eval/run_benchmark.py`), 1-click GPU notebook, 22-test `pytest` suite, and FastAPI Audit Workbench (`api/server.py`, `web/`) with an 87-doc GPU replay cache (`24/24` dropdown samples live offline), interactive $\alpha$-SLA slider, token-prob bars, invariant checks, and re-read diffs. Next steps are e-Way Bill and HSN-slab verifiers, Layer 3 table-crop zooming, and online weighted CRC for drift adaptation.
