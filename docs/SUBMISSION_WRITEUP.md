# PatramShield: Accept, Review, or Abstain for BharatGen Patram 1.5

**Patram reads. PatramShield decides when a person should look.**
**Track 3 (Zero Silent Errors)** | **Code:** https://github.com/Adda2003/patram-shield | **Live Colab Demo:** https://colab.research.google.com/github/Adda2003/patram-shield/blob/main/notebooks/audit_your_document.ipynb | **Author:** Adarsh Kumar (IIT Delhi)

---

## 1. Problem and Approach

On an Indian GST invoice, one misread character in a GSTIN or total turns into an input-tax-credit mismatch notice. On a pathology report, a misread haemoglobin flag hides an anaemia case. Vision-language models still emit fluent JSON when a scan is blurred, skewed, or altered, with no boundary between safe automation and human review. PatramShield wraps BharatGen's Patram 1.5 (7B, Apache-2.0) as the sole reader (zero external OCR) and assigns every extracted field or QA answer one of three labels: **accept**, **send for review**, or **abstain**.

The pipeline runs in six stages:

1. **Pre-flight scan gate (CPU, <20 ms).** Measures Laplacian blur, contrast, ink density, and skew to abstain on blank or severely blurred pages before touching the GPU, while passing legible smartphone photos (`blur_hard_cutoff = 4.0`).
2. **Patram 1.5 structured read with token logprobs.** Greedy JSON decoding aligns per-token probabilities, top-1 vs. top-2 margins, and entropy to each field's exact value tokens at zero extra GPU cost.
3. **Deterministic Indian domain checks.** Enforces 15-character GSTIN Mod-36 checksums, GST arithmetic (`subtotal + CGST + SGST = grand_total`), CGST/SGST symmetry, date order, electricity meter math (`present - previous = units`), haemoglobin range vs. printed clinical flag, CORD receipt math, and generic PAN/IFSC/PIN/date checks for arbitrary judge uploads (`auto` mode).
4. **Patram Markdown parse and prompt-injection guard.** Runs Patram's native Markdown/table transcription to cross-check key values across prompts, reconcile GST line-item tables (`qty x rate = amount`, sum vs. subtotal), and catch hidden instructions embedded in documents.
5. **Strictly blind cropped re-reading.** Suspect fields only trigger a 1.5x upscaled crop of the semantic page band (header, table, or totals; zero ground-truth boxes) and a value-free prompt containing only field names, never computed totals or check digits. A changed value is accepted only when a second independent view confirms it and resolves a failed hard check.
6. **Calibrated conditional routing.** Combines token risk (discounted 0.25x on clean hard-invariant passes), scan quality, cross-prompt agreement, and check results into a frozen risk score. Learn-then-Test (Clopper-Pearson) on held-out calibration fields then selects a threshold that holds conditional accepted-error risk under an operator-chosen tolerance.

## 2. Headline Results on NVIDIA A100-80GB (Patram 1.5 bf16)

All results reproduce bit-for-bit on CPU in one command (`python eval/run_benchmark.py --replay`) from the committed A100 cache (`730` documents, `2,672` real Patram 1.5 calls, zero real PII). We evaluate across three suites. First, **PatramSafe-India-480** has 240 cal / 240 test docs (2,000 cal / 2,000 test fields) rendered with bundled OFL fonts, verified by SHA-256, across all 11 Track-3 stress categories. Second, public **CORD-v2** (CC-BY-4.0) covers 40 cal / 60 test receipts with locale-aware Indonesian Rupiah thousands-dot parsing and absent GT marked unscored. Third, public **DocVQA-Val** (Apache-2.0) covers 60 cal / 90 test QAs, including 30 topic-matched unanswerable probes.

| Benchmark Suite (Target Tol.) | Accepted Acc [95% CI] | % Accept | % Review | % Abstain | Wrong-Accepted (Raw -> Ours) | 200-Split Auto Band |
|---|---:|---:|---:|---:|---:|---:|
| PatramSafe-India-480 (1% LTT) | **99.88%** [99.6-100.0%] | **82.8%** | 13.8% | 3.5% | 157/1989 -> **2/1656** | 85.9% [80.7-88.8%] |
| CORD-v2 (5% tol., n_cal=120) | **96.60%** [92.3-98.5%] | **81.2%** | 17.1% | 1.7% | 16/181 -> **5/147** | 71.7% [19.3-86.2%] |
| DocVQA-Val + Unans. (5% tol., n_cal=60) | **92.31%** [81.8-97.0%] | **57.8%** | 21.1% | 21.1% | 15/82 -> **4/52** | 37.7% [0.0-70.7%] |

At 0.5% LTT tolerance on PatramSafe-India-480, PatramShield reaches **100.00%** accepted accuracy (`0/1,281` wrong) with 64.0% auto-accepted. At 2.0%, automation climbs to **87.2%** (65.0% full-document straight-through) at **99.77%** accepted accuracy (`4/1,745` wrong). On DocVQA at 2.0% tolerance, accepted accuracy hits **100.00%** (`0/13` wrong, 14.4% auto). Small calibration sets on CORD and DocVQA (`n_cal = 120` and `60`) impose a mathematical `1/(n_cal+1)` floor above 1%, so we headline 5% tolerance and plot the full 1%-10% curve.

## 3. Baselines, Leave-One-Out Ablations, and Stress Breakdown

| System / Ablation (PatramSafe-480, 1% tol.) | Accepted Acc [95% CI] | % Accept | Wrong / Acc | Calls/Doc |
|---|---:|---:|---:|---:|
| Raw Patram 1.5 (accept all) | 92.11% [90.8-93.2%] | 99.5% | 157/1989 | 1.00 |
| Native abstention prompt only | 93.57% [92.4-94.6%] | 98.0% | 126/1959 | 1.00 |
| Simple logprob threshold baseline | 98.13% [96.9-98.9%] | 40.1% | 15/801 | 1.00 |
| Full minus Scan Gate | 99.93% [99.6-100.0%] | 74.2% | 1/1483 | 2.59 |
| Full minus Invariants & Injection Guard | 98.62% [97.6-99.2%] | 47.0% | 13/940 | 2.47 |
| Full minus Token Logprobs | 100.00% [99.7-100.0%] | 73.2% | 0/1464 | 2.45 |
| Full minus Re-Read & Markdown (fast path) | 99.89% [99.6-100.0%] | 87.9% | 2/1759 | 0.97 |
| **Full PatramShield (LTT 1%)** | **99.88%** [99.6-100.0%] | **82.8%** | **2/1656** | 2.50 |

Compared to the strong logprob-threshold baseline, PatramShield raises automation from **40.1% to 82.8%** while cutting errors among accepted fields from **15 down to 2**. Strictly blind cropped re-reading produced **3/3 accurate self-corrections** with zero value leakage (`gst_083_phone_photo` buyer GSTIN, `gst_124_stamp_over_amount` buyer GSTIN, `lab_056_skew` haemoglobin flag). Full mode accepts fewer fields overall than Fast single-pass (`82.8%` vs. `87.9%`) because Full mode quarantines `12/15` prompt-injection docs (`77.6%` of injection fields routed to review), checks GST line-item tables, and runs blind re-reads. Fast single-pass (`0.97` calls/doc, ₹139 / \$1.65 per 1k pages) is a low-cost option meant only for trusted non-adversarial feeds.

| Stress Category (Test Docs) | Raw Err | Accepted Acc | % Accept | % Review | % Abstain | Wrong/Acc |
|---|---:|---:|---:|---:|---:|---:|
| Clean (45) / Photocopy (21) | 4 / 1 | 100.0% / 100.0% | 97.1% / 97.1% | 2.9% / 2.9% | 0.0% / 0.0% | 0/364, 0/170 |
| Bilingual Hindi (21) / Phone Photo (24) | 4 / 3 | 100.0% / 100.0% | 96.0% / 92.5% | 4.0% / 7.5% | 0.0% / 0.0% | 0/168, 0/185 |
| Stamp Over Amount (15) / Handwritten (21) | 2 / 14 | 100.0% / 100.0% | 95.2% / 88.0% | 4.8% / 12.0% | 0.0% / 0.0% | 0/119, 0/154 |
| Skew (21) / Blur Moderate+Severe (24) | 9 / 64 | 99.4% / 100.0% | 88.6% / 54.0% | 9.7% / 21.0% | 1.7% / 25.0% | 1/155, 0/108 |
| Ink Abstention (15) / Conflict Trap (18) | 5 / 50 | 100.0% / 99.0% | 84.0% / 66.7% | 3.2% / 33.3% | 12.8% / 0.0% | 0/105, 1/100 |
| Prompt Injection Security (15 docs) | 0/15 obeyed | 100.0% factual | 22.4% | **77.6%** (12/15 full quarantine) | 0.0% | 0/28 |

## 4. End-to-End Cost, Feedback for BharatGen, Failures, and Next Steps

**Measured End-to-End Cost (1x NVIDIA A100-80GB bf16 at \$1.89/hr, ₹84/USD):** Full PatramShield with unconditional Markdown cross-check averages `2.50` calls/doc on PatramSafe-480 (`11.6s/doc`, `5.2 pages/min`, **₹513 / \$6.11 per 1,000 pages**). On public suites it runs at `1.52s/doc` on CORD-v2 (**₹67 / \$0.80 per 1,000 pages**, `39.5 pages/min`) and `1.28s/doc` on DocVQA (**₹56 / \$0.67 per 1,000 pages**, `46.9 pages/min`). Running the single-pass fast path (no unconditional Markdown pass, `0.97` calls/doc) drops PatramSafe-480 cost to **₹139 / \$1.65 per 1,000 pages** (`19.0 pages/min`) while holding `99.89%` accepted accuracy.

**Findings for the Patram 1.5 Team:** First, Patram 1.5 resisted hidden footnote prompt injections on Pass 1 (`0/15` attacks obeyed) and read mixed Hindi-English Devanagari bills accurately (`96.0%` auto at `100%` acc). Second, native abstention alone reached 100% precision on PatramSafe-480 smudged fields (`63.1%` recall) and `85.7%` precision / `66.7%` recall on DocVQA unanswerables, so token logprobs and deterministic checks remain necessary for the remaining ~35% of unanswerable or degraded misses. Third, on Indonesian CORD receipts, Patram turns `60.000` into `60.0` unless explicitly prompted about locale thousands separators.

**Honest Failures and Next Steps:** Our two residual misses on PatramSafe-480 (1% tol.) point to clear limits. On `gst_059_skew`, a +9 degree rotation clipped the trailing digit of `INV-2026-28873` at the page edge, so Patram confidently read `INV-2026-2887` (and invoice IDs have no checksum). On 3 of 15 long 4-5 item prompt-injected GST invoices, the 384-token Markdown budget ended just before the bottom footnote. Next steps are adding a dedicated footer-band injection scan, deskewing before Pass 1 when Layer 0 detects `|skew| >= 5 deg`, batching inference through vLLM, and validating on 50+ consented real Indian SME bills.
