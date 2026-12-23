# PatramShield

**Verifiable, Conformal Zero-Silent-Error Document Intelligence built around BharatGen `Patram1.5-7B`**

*Submission for the Patram Innovision Hackathon by BharatGen — Track 3: Zero Silent Errors*

---

## What PatramShield Solves

In Indian enterprise workflows (GST invoicing, DISCOM utility billing, diagnostic lab reporting), a **silent error** — an extracted value that looks syntactically valid (`Rs. 14,820.00` instead of `Rs. 14,280.00`, a misread GSTIN digit, or an abnormal haemoglobin value passed with a conflicting `NORMAL` flag) — causes far more downstream harm than an explicit abstention.

**PatramShield** wraps BharatGen's open-weight vision-language foundation model (`bharatgenai/Patram1.5-7B`) in a **5-layer verifiable selective-prediction architecture** that controls the **Silent Error Rate (SER)** with distribution-free finite-sample guarantees while keeping human review overhead minimal:

1. **Layer 0 — Pre-Flight Scan Quality Gate (<20ms CPU):** Measures 2D Laplacian blur, contrast, clipping, foreground ink density, resolution, and coarse skew angle to fast-reject unreadable/blank scans before burning GPU tokens.
2. **Layer 1 — Patram 1.5 OCR 3.0 + White-Box Token Logprobs:** Prompts `bharatgenai/Patram1.5-7B` with schema-controlled OCR 3.0 & native abstention rules (`do_sample=False`, `output_scores=True`), aligning exact per-token probabilities, **weakest-token probability (`min_token_prob`)**, **top-1 vs. top-2 probability margin (`min_top1_top2_margin`)**, and **Shannon entropy** directly to each JSON value span.
3. **Layer 2 — Deterministic Checksum, Arithmetic & Clinical Invariants:** Enforces zero-GPU domain invariants: official Indian **15-char GSTIN Mod-36 checksum**, CGST/SGST symmetry, `subtotal + CGST + SGST == grand_total`, electricity meter subtraction (`present - previous == units_consumed`) & Indian tariff slab plausibility, chronological date ordering, and clinical physiological bounds + reference-range flag consistency.
4. **Layer 3 — Adaptive OCR 3.0 Re-Read & Perturbation Self-Consistency:** Triggered **only** on suspect fields (failed hard invariants, missing values, or unverified low-confidence fields; skipped for fields already verified by a strong hard invariant). Runs a focused OCR 3.0 Pass 2A first and accepts immediately as `SELF_CORRECTED` when Pass 2A resolves a failed hard invariant; invokes enhanced-image Pass 2B only on genuinely degraded scans when Pass 2A did not already resolve the invariant.
5. **Layer 4 — Split Conformal Risk Control (CRC):** Combines white-box token uncertainty (with a `0.25x` risk discount for strong deterministic invariant verification), scan telemetry, and escalation outcomes, calibrating $\hat{\tau}(\alpha)$ on a held-out calibration split so unseen test documents satisfy finite-sample Silent Error Rate control ($\text{SER} \le \alpha$) with tri-state production routing: `AUTO_ACCEPT`, `SELF_CORRECTED`, `FLAG_REVIEW`, or `ABSTAINED`.

---

## Benchmark Suites (100% Safe Data — Zero Real PII)

Our executed `1x NVIDIA A100-SXM4-80GB` benchmarks evaluate **`bharatgenai/Patram1.5-7B`** across two complete suites plus a 4-way quantization sweep:
- **`PatramSafe-India-90`** (`scripts/generate_dataset.py`): 90 deterministically generated synthetic Indian documents (30 calibration / 60 held-out test; 250 cal / 500 test fields) across **GST Tax Invoices (30)**, **Electricity Bills (30)**, and **Clinical Lab Reports (30)** — covering clean layouts, 5 scan degradations (blur, skew, low-DPI, shadow gradient, stamp+speckle), ink-smudged abstention fields, and subtle arithmetic/checksum/flag contradiction traps. Every image carries a synthetic watermark and contains zero real PII.
- **`CORD-v2`** (`naver-clova-ix/cord-v2`, CC-BY-4.0): 100 public real-world receipts (40 calibration / 60 held-out test; 160 cal / 240 test fields) with receipt subtotal + tax = total arithmetic verification.
- **4-Way Quantization Benchmark (`bf16`, `fp16`, `int8`, `nf4`):** Measured on an 18-document strictly held-out test slice (150 fields, 6 per domain) reusing the 250-field calibrated `PatramSafe-India-90` conformal controller. Skipping Patram 1.5's custom vision encoder, projector, `norm`, and `lm_head` layers via `llm_int8_skip_modules` keeps both `int8` (10.67 GB VRAM) and `nf4` (13.59 GB VRAM) completely stable — fitting on a single 16 GB T4 GPU while maintaining **0.00% SER**.
- *Optional Online Extension:* `src/patram_shield/benchmarks/public_loaders.py` also includes a `DocVQA + Unanswerable Probes` loader (`lmms-lab/DocVQA`, Apache-2.0) for teams running online VQA abstention experiments (not included in the reported A100 tables below).

---

## Evaluation Results (`bharatgenai/Patram1.5-7B`)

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

### Key Benchmark Visuals

| Risk-Coverage Curve | Layer-by-Layer Ablation |
|---|---|
| ![Risk-Coverage Curve](results/figures/risk_coverage_curve.png) | ![Ablation SER vs Automation](results/figures/ablation_ser_coverage.png) |

| Multi-$\alpha$ Conformal SLA Guarantee | 4-Way Quantization Trade-Off (Measured A100 Cost) |
|---|---|
| ![Conformal SLA Calibration](results/figures/conformal_sla_calibration.png) | ![Quantization Pareto](results/figures/quantization_pareto.png) |

![Per-Field Selective Accuracy & Silent Error Rate](results/figures/per_field_accuracy.png)

---

## Quickstart

### 1. Local Setup & Verification (CPU)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# Generate PatramSafe-India-90 (90 synthetic documents: 30 cal / 60 test)
python scripts/generate_dataset.py

# Run full unit & integration test suite
pytest -v
```

### 2. Run the Interactive Audit Workbench UI
```bash
uvicorn api.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```
The workbench supports:
- `PATRAM_BACKEND=hf` (live local GPU `bharatgenai/Patram1.5-7B` with `PATRAM_QUANT=nf4|int8|fp16|bf16`)
- `PATRAM_BACKEND=vllm` (live vLLM OpenAI-compatible Patram 1.5 server via `VLLM_BASE_URL`)
- `PATRAM_BACKEND=replay` (offline zero-GPU replay of recorded real GPU runs in `results/cached_gpu_runs.json`)

### 3. Reproducible GPU Benchmark (One Command)
```bash
export HF_TOKEN="<YOUR_HUGGINGFACE_TOKEN>"   # Accept Apache-2.0 gate at huggingface.co/bharatgenai/Patram1.5-7B
pip install -r requirements-gpu.txt

python eval/run_benchmark.py \
  --model bharatgenai/Patram1.5-7B \
  --quantization bf16 \
  --suites synthetic cord \
  --cord-limit 120 \
  --compare-quantizations bf16,fp16,int8,nf4 \
  --output-dir results

python scripts/plot_metrics.py
python scripts/render_report.py
```

*(Pass `--suites synthetic cord docvqa` to also run the optional online `DocVQA + Unanswerable` loader.)* Or run directly in 1 click on **Kaggle (`T4 x2`)** / **Colab (`T4`)** via [`notebooks/run_patram15_gpu_eval.ipynb`](notebooks/run_patram15_gpu_eval.ipynb).

---

## Repository Structure

```text
patram-shield/
├── src/patram_shield/
│   ├── schemas.py              # Domain field specs, audit schemas, 5 ablation presets
│   ├── scan_quality.py         # Layer 0: CPU scan telemetry & deskew/contrast enhancer
│   ├── patram_backend.py       # Layer 1: Patram 1.5 HF/vLLM/Replay + white-box token logprobs
│   ├── verifiers.py            # Layer 2: GSTIN Mod-36, arithmetic, meter & clinical invariants
│   ├── escalation.py           # Layer 3: Adaptive OCR 3.0 targeted + enhanced re-read
│   ├── conformal.py            # Layer 4: Split Conformal Risk Control & Track 3 metrics
│   ├── pipeline.py             # End-to-end 5-layer PatramShieldPipeline
│   └── benchmarks/             # PatramSafe-India-90 generator + CORD-v2 / DocVQA loaders
├── eval/run_benchmark.py       # Reproducible ablation & GPU quantization evaluation CLI
├── notebooks/run_patram15_gpu_eval.ipynb  # 1-click free Kaggle/Colab GPU runner
├── api/server.py               # FastAPI server
├── web/                        # Interactive Zero-Silent-Error Audit Workbench UI
├── scripts/                    # Dataset generator, figure plotter, report updater
├── docs/                       # 2-page hackathon writeup & 3-minute demo script
└── tests/                      # Automated pytest suite
```

## License

Apache License 2.0 — compatible with `bharatgenai/Patram1.5-7B`.
