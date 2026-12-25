# PatramShield

**Patram reads. PatramShield decides when a person should look.**

Track 3 (**Zero Silent Errors**) submission for the **Patram Innovision Hackathon by BharatGen**, built around `bharatgenai/Patram1.5-7B` (Apache-2.0) as the sole document reader (no external OCR). Every extracted field or QA answer is returned with one of three Track-3 statuses: **`accept`**, **`send_for_review`**, or **`abstain`**.

- **1-Click Live Judge Demo (Google Colab T4/L4/A100):** [Open `notebooks/audit_your_document.ipynb` in Colab](https://colab.research.google.com/github/Adda2003/patram-shield/blob/main/notebooks/audit_your_document.ipynb)
- **2-Page Write-Up:** [`docs/SUBMISSION_WRITEUP.md`](docs/SUBMISSION_WRITEUP.md)
- **3-Minute Demo Script:** [`docs/DEMO_VIDEO_SCRIPT.md`](docs/DEMO_VIDEO_SCRIPT.md)

---

## 1. One-Command Bit-Exact Reproduction (CPU, Zero GPU Needed)

```bash
pip install -r requirements.txt && pip install -e .
python eval/run_benchmark.py --replay
pytest -q
```

`python eval/run_benchmark.py --replay` verifies SHA-256 hashes of all 480 committed synthetic documents and replays all `730` real documents (`2,672` recorded `bharatgenai/Patram1.5-7B` A100-80GB `bf16` calls from `results/cached_gpu_runs.json`, plus zero-image-byte public evaluation metadata in `results/public_eval_metadata.json`). It reproduces every table in this README and the 2-page PDF bit-for-bit on CPU. `pytest -q` runs the `26`-test verification suite, including `tests/test_replay_reproduces_tables.py` and `test_blind_reread_prompt_has_zero_value_leakage`.

Launch the local Audit Workbench (light Indian-enterprise UI with split-screen Raw Patram vs. PatramShield, bounding-box overlays, 0 ms tolerance dial, and the 240-doc Batch Inbox):

```bash
uvicorn api.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

To run live Patram 1.5 on your own documents (including arbitrary documents via `doc_type=auto` or visual QA via `doc_type=docvqa`):

```bash
# Option A: 1-click Google Colab (T4 / L4 / A100) -> notebooks/audit_your_document.ipynb
# Option B: Local GPU (Transformers)
PATRAM_BACKEND=hf PATRAM_QUANT=bf16 HF_TOKEN=<your_token> uvicorn api.server:app --port 8000
# Option C: OpenAI-compatible vLLM server
PATRAM_BACKEND=vllm VLLM_BASE_URL=http://localhost:8000/v1 uvicorn api.server:app --port 8001
```

![PatramShield Enterprise Audit Workbench](results/figures/ui_workbench_hero.png)

---

## 2. Architecture

1. **Layer 0: Pre-Flight Scan Quality Gate (<20 ms CPU).** Measures Laplacian sharpness, contrast, ink density, and skew before calling the GPU. Blank or heavily blurred pages abstain early (`blur_hard_cutoff = 4.0`, validated so legible smartphone photos pass cleanly).
2. **Layer 1: Patram 1.5 Extraction + White-Box Token Logprobs.** Greedy JSON decoding (`do_sample=False`, `output_scores=True`) maps per-token `min_token_prob`, `min_top1_top2_margin`, and entropy directly onto each extracted field's character span at zero extra GPU cost.
3. **Layer 2: Deterministic Checks + Patram Native Markdown Parse.**
   - Indian domain verifiers check the 15-character GSTIN Mod-36 checksum, `subtotal + CGST + SGST = grand_total`, CGST=SGST symmetry, date ordering, DISCOM meter subtraction (`present - previous = units`), clinical haemoglobin range vs. printed status flag, CORD receipt math, and generic PAN/IFSC/PIN/date/amount rules for `auto` uploads.
   - Patram's native Markdown transcription checks cross-prompt agreement (JSON vs. Markdown), reconciles GST line-item tables (`qty x rate = amount`, sum vs. subtotal), and catches hidden prompt-injection instructions printed on the page.
4. **Layer 3: Strictly Blind Cropped Re-Reading (Zero Hint Leakage).** Only suspect fields escalate. We crop and upscale 1.5x the semantic page band (header, table, or totals; zero ground-truth bounding boxes) and re-read with a value-free prompt containing only field names and generic instructions, never computed sums, Pass 1 values, or expected check characters. A changed value is accepted only when a second independent view agrees and resolves a failed hard check (`3/3` accurate self-corrections on held-out test docs).
5. **Layer 4: Conditional Learn-then-Test Calibration & Track-3 Routing.** Combines frozen risk features into a score in `[0, 1]`. It then picks the largest acceptance threshold passing a Clopper-Pearson upper confidence bound on conditional error `P(wrong | accepted) <= tolerance` (with Split Conformal Risk Control joint-SER recorded alongside).

---

## 3. Real A100-80GB Benchmark Results (`bharatgenai/Patram1.5-7B`)

![Track 3 Trade-Off Curves](results/figures/tradeoff_curve_main.png)

<!-- GPU_RESULTS_START -->
**Hardware:** `1x NVIDIA A100-SXM4-80GB` | **Model:** `bharatgenai/Patram1.5-7B` (`bf16`) | **Reproduced via:** `python eval/run_benchmark.py --replay`

#### Headline Track 3 Results (Accepted Accuracy vs Human Routing)

| Benchmark Suite | Accepted Acc [95% CI] | % Accept | % Review | % Abstain | Wrong-Accepted (Raw -> Ours) | 200-Split Auto Band |
|---|---:|---:|---:|---:|---:|---:|
| PatramSafe-India-480 | 99.88% [99.6-100.0%] | 82.8% | 13.8% | 3.5% | 157 -> 2 (of 1656) | 85.9% [81-89%] |
| CORD-v2 | 96.60% [92.3-98.5%] | 81.2% | 17.1% | 1.7% | 16 -> 5 (of 147) | 71.7% [19-86%] |
| DocVQA-Val | 92.31% [81.8-97.0%] | 57.8% | 21.1% | 21.1% | 15 -> 4 (of 52) | 37.7% [0-71%] |

#### Baselines & Leave-One-Out Ablations (PatramSafe-India-480 Held-Out Test, n=240 docs)

| System / Ablation | Accepted Acc [95% CI] | % Accept | % Review | % Abstain | Wrong / Acc | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_vanilla` | 92.11% [90.8-93.2%] | 99.5% | 0.0% | 0.5% | 157/1989 | 1.00 |
| `native_abstention` | 93.57% [92.4-94.6%] | 98.0% | 0.0% | 2.1% | 126/1959 | 1.00 |
| `baseline_logprob_threshold` | 98.13% [96.9-98.9%] | 40.1% | 57.9% | 2.1% | 15/801 | 1.00 |
| `ablation_no_scan_gate` | 99.93% [99.6-100.0%] | 74.2% | 23.6% | 2.2% | 1/1483 | 2.59 |
| `ablation_no_invariants` | 98.62% [97.6-99.2%] | 47.0% | 49.6% | 3.4% | 13/940 | 2.47 |
| `ablation_no_logprobs` | 100.00% [99.7-100.0%] | 73.2% | 23.5% | 3.3% | 0/1464 | 2.45 |
| `ablation_no_reread` | 99.89% [99.6-100.0%] | 87.9% | 8.8% | 3.2% | 2/1759 | 0.97 |
| `full_patram_shield` | 99.88% [99.6-100.0%] | 82.8% | 13.8% | 3.5% | 2/1656 | 2.50 |

*Why Full mode accepts 82.8% vs. Fast single-pass (`ablation_no_reread`) 87.9%:* Full mode intentionally routes `77.6%` of prompt-injection fields to review (`12/15` injected docs fully quarantined), verifies GST line-item tables, and delivers `3/3` blind self-corrections; Fast single-pass (`0.97` calls/doc, `INR 139 / USD 1.65` per 1k pages) skips Markdown and re-reads, making it a low-cost option only for trusted non-adversarial feeds.

#### Per-Stress-Category Breakdown (PatramSafe-India-480 Test)

| Stress Category | Docs | Accepted Acc | % Accept | % Review | % Abstain | Wrong / Acc |
|---|---:|---:|---:|---:|---:|---:|
| Abstention | 15 | 100.00% | 84.0% | 3.2% | 12.8% | 0/105 |
| Bilingual Hindi | 21 | 100.00% | 96.0% | 4.0% | 0.0% | 0/168 |
| Blur | 24 | 100.00% | 54.0% | 21.0% | 25.0% | 0/108 |
| Clean | 45 | 100.00% | 97.1% | 2.9% | 0.0% | 0/364 |
| Conflict Trap | 18 | 99.00% | 66.7% | 33.3% | 0.0% | 1/100 |
| Handwritten | 21 | 100.00% | 88.0% | 12.0% | 0.0% | 0/154 |
| Phone Photo | 24 | 100.00% | 92.5% | 7.5% | 0.0% | 0/185 |
| Photocopy | 21 | 100.00% | 97.1% | 2.9% | 0.0% | 0/170 |
| Prompt Injection | 15 | 100.00% | 22.4% | 77.6% | 0.0% | 0/28 |
| Skew | 21 | 99.36% | 88.6% | 9.7% | 1.7% | 1/155 |
| Stamp Over Amount | 15 | 100.00% | 95.2% | 4.8% | 0.0% | 0/119 |

**End-to-End Per-Document Cost (`1x NVIDIA A100-SXM4-80GB`, bf16, avg 2.50 calls/doc):** median `11.64s/doc` (`5.2 pages/min`), `INR 513` (`USD 6.11`) per 1,000 pages at USD 1.89/hr.
<!-- GPU_RESULTS_END -->

### Real Held-Out Failure Gallery (Caught, Abstained, and Residual Miss)

![3-Crop Failure Gallery](results/figures/failure_gallery_3crops.png)

### Calibration Stability Across 200 Random Cal/Test Re-Splits

![200-Split Calibration Stability](results/figures/conformal_resampling_bands.png)

---

## 4. Technical Appendix: Calibration Math, Secondary Diagnostics, and Licenses

- **Conditional LTT (Clopper-Pearson):** Given `n_cal` held-out calibration pairs `(r_i, e_i)`, we scan a 20-point threshold grid `tau_1 < ... < tau_M` using Bonferroni-adjusted `delta / M` (`delta = 0.05`). We pick the largest `tau` with at least 15 accepted fields whose exact one-sided Clopper-Pearson upper bound on `P(e_i = 1 | r_i <= tau)` is `<= epsilon`. On `PatramSafe-India-480` (`n_cal = 2,000`), LTT passes cleanly at `0.5%`, `1.0%`, `2.0%`, and `5.0%`. On smaller public calibration sets (`CORD-v2` `n_cal = 120`, `DocVQA-Val` `n_cal = 60`), the finite-sample floor `1/(n_cal + 1)` prevents 1% acceptance, so we headline 5% tolerance and report full 1%-10% operating curves.
- **Secondary Diagnostics (from `results/gpu_eval_results.json`):**
  - `PatramSafe-India-480` (full vs. raw): AURC `0.0063` vs. `0.0935`; ECE `0.0628`; Document Straight-Through Rate `51.2%` at 1% tol. (`65.0%` at 2% tol.).
  - `CORD-v2` (full vs. raw): AURC `0.0383` vs. `0.0669`; Document Straight-Through Rate `71.7%` at 5% tol.
  - `DocVQA-Val` (full vs. raw): AURC `0.0810` vs. `0.2153`; ECE `0.0464` vs. `0.0782`; Document Straight-Through Rate `57.8%` at 5% tol.
- **Data & Asset Licenses (Zero Real PII, Zero Training on Benchmarks):**
  - Code: Apache-2.0 (`LICENSE`).
  - Core VLM: `bharatgenai/Patram1.5-7B` (Apache-2.0).
  - `PatramSafe-India-480`: 100% synthetic zero-PII documents rendered with bundled open-license fonts in `assets/fonts/` (DejaVu Bitstream Vera, SIL OFL `NotoSansDevanagari`, SIL OFL `Kalam`, SIL OFL `Caveat`) and pre-shaped Devanagari label sprites (`assets/hindi_labels/`).
  - Public benchmarks (evaluation only, never trained on): `naver-clova-ix/cord-v2` (CC-BY-4.0), `lmms-lab/DocVQA` (Apache-2.0).

---

## 5. Repository Layout

```text
patram-shield/
├── api/server.py                   # FastAPI Audit Workbench (Track-3 API, /api/batch, auto/QA upload)
├── assets/
│   ├── fonts/                      # Bundled DejaVu + OFL Kalam/Caveat/NotoSansDevanagari fonts
│   └── hindi_labels/               # Pre-shaped HarfBuzz Devanagari bilingual sprites
├── data/patram_safe_india_480/     # 480 deterministic zero-PII docs + SHA-256 manifest + UI bboxes
├── docs/
│   ├── SUBMISSION_WRITEUP.md       # 2-page write-up source
│   └── DEMO_VIDEO_SCRIPT.md        # 2:50 hook-first demo storyboard
├── eval/run_benchmark.py           # One-command CPU --replay + sharded GPU evaluation CLI
├── notebooks/
│   ├── audit_your_document.ipynb   # 1-click Google Colab judge demo (auto schema + QA)
│   └── run_patram15_gpu_eval.ipynb # Full GPU benchmark notebook
├── results/
│   ├── cached_gpu_runs.json        # 730-doc / 2,672-call A100 Patram 1.5 bf16 replay cache
│   ├── public_eval_metadata.json   # Zero-image-byte CORD & DocVQA metadata for fresh-clone replay
│   ├── conformal_calibration.json  # Fitted LTT + joint CRC thresholds
│   ├── gpu_eval_results.json       # Full reproduced evaluation JSON
│   └── figures/                    # Track-3 trade-off curve, UI hero, 3-crop gallery, stress bars
├── scripts/                        # generate_dataset.py, plot_metrics.py, render_report.py
├── src/patram_shield/              # Core 5-layer package
├── tests/                          # 26 automated tests incl. zero-leakage & bit-exact --replay
└── web/                            # Light Indian-enterprise UI (index.html, styles.css, app.js)
```
