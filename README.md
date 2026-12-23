# PatramShield

Selective-prediction wrapper around BharatGen `bharatgenai/Patram1.5-7B` built for the Patram Innovision Hackathon (Track 3: Zero Silent Errors).

---

## Why Silent Errors Matter

When an automated pipeline reads `Rs. 14,820.00` instead of `Rs. 14,280.00` on a GST invoice, flips a digit in a 15-character GSTIN, or outputs an abnormal haemoglobin value alongside a `NORMAL` flag, nothing downstream crashes. The JSON is valid and quietly corrupts ledgers, billing, or patient records. An explicit abstention is easy to route to human review; a silent error is not.

PatramShield keeps `bharatgenai/Patram1.5-7B` as the sole document reader (no external OCR engine) and wraps it in five lightweight verification layers to keep the Silent Error Rate (SER) under an operator-chosen SLA $\alpha$ while keeping straight-through automation high.

## How the 5-Layer Pipeline Works

Layer 0 runs on CPU in under 20ms before any GPU call. It measures 2D Laplacian blur, contrast, clipping, foreground ink density, resolution, and coarse skew angle so blank or unreadable scans get rejected before spending GPU tokens.

Layer 1 prompts `bharatgenai/Patram1.5-7B` with OCR 3.0 formatting and explicit abstention rules (`do_sample=False`, `output_scores=True`). Instead of relying on verbal confidence, it aligns per-token probabilities directly to each JSON value span and extracts weakest-token probability (`min_token_prob`), top-1 vs. top-2 probability margin (`min_top1_top2_margin`), and Shannon entropy.

Layer 2 runs deterministic Indian domain checks at zero GPU cost: the official 15-character GSTIN Mod-36 checksum, CGST/SGST symmetry, `subtotal + CGST + SGST == grand_total`, electricity meter subtraction (`present - previous == units_consumed`) and Indian tariff slab plausibility, chronological date ordering, and clinical physiological bounds plus reference-range flag consistency.

Layer 3 runs targeted OCR 3.0 re-reads only on suspect fields (failed hard invariants, missing values, or unverified low-confidence fields). Fields that already pass a strong hard invariant are skipped. Pass 2A runs a focused re-read first and immediately marks the field `SELF_CORRECTED` when it resolves a failed hard invariant; an enhanced-image Pass 2B runs only on genuinely degraded scans when Pass 2A did not resolve the issue.

Layer 4 calibrates a Split Conformal Risk Control (CRC) threshold $\hat{\tau}(\alpha)$ on a held-out calibration split. Each field receives a risk score combining white-box token uncertainty (with a `0.25x` risk discount when a strong hard invariant passes), scan telemetry, and escalation outcomes. At test time, every field routes to `AUTO_ACCEPT`, `SELF_CORRECTED`, `FLAG_REVIEW`, or `ABSTAINED` with finite-sample Silent Error Rate control ($\text{SER} \le \alpha$).

---

## Benchmark Suites (Zero Real PII)

All reported metrics come from executed `1x NVIDIA A100-SXM4-80GB` runs of `bharatgenai/Patram1.5-7B` across two suites plus a 4-way quantization sweep:
- `PatramSafe-India-90` (`scripts/generate_dataset.py`): 90 deterministically generated synthetic Indian documents (30 calibration / 60 held-out test; 250 cal / 500 test fields) covering GST Tax Invoices (30), Electricity Bills (30), and Clinical Lab Reports (30). The set includes clean layouts, 5 scan degradations (blur, skew, low-DPI, shadow gradient, stamp+speckle), ink-smudged abstention fields, and subtle arithmetic, checksum, and clinical flag contradiction traps. Every image carries a synthetic watermark and contains zero real PII.
- `CORD-v2` (`naver-clova-ix/cord-v2`, CC-BY-4.0): 100 public real-world receipts (40 calibration / 60 held-out test; 160 cal / 240 test fields) verified with receipt `subtotal + tax = total` arithmetic.
- 4-Way Quantization Benchmark (`bf16`, `fp16`, `int8`, `nf4`): evaluated on an 18-document strictly held-out test slice (150 fields, 6 per domain) reusing the 250-field calibrated `PatramSafe-India-90` conformal controller. Keeping Patram 1.5's custom vision encoder, projector, `norm`, and `lm_head` layers unquantized via `llm_int8_skip_modules` stabilizes both `int8` (10.67 GB VRAM) and `nf4` (13.59 GB VRAM), so both fit on a single 16 GB T4 GPU while holding 0.00% SER.
- Optional online extension: `src/patram_shield/benchmarks/public_loaders.py` also includes a `DocVQA + Unanswerable Probes` loader (`lmms-lab/DocVQA`, Apache-2.0) for online VQA abstention runs (not included in the A100 tables below).

---

## Evaluation Results (`bharatgenai/Patram1.5-7B`)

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

Apache License 2.0, compatible with `bharatgenai/Patram1.5-7B`.
