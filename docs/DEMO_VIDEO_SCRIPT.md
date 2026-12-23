# PatramShield — 3-Minute Demo Video Script (Target: 2:45)

Run `uvicorn api.server:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000` (all 24/24 dropdown samples replay real `bharatgenai/Patram1.5-7B` A100 GPU runs from `results/cached_gpu_runs.json` with zero GPU needed locally). Record with OBS or Windows Game Bar (`Win+Alt+R`).

---

## 0:00 – 0:25 | Hook: Why Silent Errors Break Production Document AI
- **Visual:** Show the Audit Workbench header (`OFFLINE GPU REPLAY (Patram 1.5)` + `CRC Calibrated (n=250)`) with `gst_27_conflict_trap` loaded.
- **Voiceover:**
  > "Hi, I'm Adarsh Kumar. In Indian GST compliance, utility billing, and clinical lab reporting, a wrong extracted value that passes silently is far more dangerous than an explicit abstention. This is **PatramShield** — a verifiable, conformal Zero-Silent-Error architecture built around BharatGen's `Patram1.5-7B`."

## 0:25 – 0:55 | The 5-Layer Architecture
- **Visual:** Click the **5-Layer Architecture & GPU Benchmarks** tab and highlight the 5-step pipeline diagram.
- **Voiceover:**
  > "Patram 1.5 does all the reading — no brittle external OCR. Layer 0 checks blur, skew, and blank pages on CPU in under 20 milliseconds. Layer 1 prompts `Patram1.5-7B` with OCR 3.0 and abstention rules while capturing exact **white-box token log-probabilities** — weakest-token probability and top-1 vs. top-2 margin per JSON field. Layer 2 runs deterministic Indian verifiers: 15-character GSTIN Mod-36 checksums, GST arithmetic, meter math, and clinical flag consistency. Layer 3 runs a targeted OCR 3.0 re-read **only** on suspect fields, immediately accepting self-corrections that resolve a failed invariant. Finally, Layer 4 applies **Split Conformal Risk Control** to guarantee the Silent Error Rate stays below an operator's chosen SLA, like 1%."

## 0:55 – 2:00 | Live Walkthrough Across 4 Real Patram 1.5 Samples
- **Visual 1 — Clean 100% Auto-Accept (`lab_02_clean`, $\alpha = 1.0\%$):** Select `lab_02_clean` → click **Run 5-Layer Audit**. Point to **7 Auto-Accepted, 0 Flagged, 0 Abstained, 1 GPU call**, `PASS [haemoglobin_value_status_consistency]`.
  > "On a clean clinical lab report at a strict 1% Silent Error SLA, all 7 fields pass physiological bounds, flag consistency, and conformal risk control in a single GPU call — 100% straight-through automation."
- **Visual 2 — Live Self-Correction + SLA Slider (`gst_06_clean`, $\alpha = 1.0\% \rightarrow 2.0\%$):** Select `gst_06_clean` → click **Run 5-Layer Audit** at $\alpha = 1.0\%$ ($\tau = 0.0200$). Highlight the blue **`SELF_CORRECTED`** badge on `grand_total`: Pass 1 misread `36881.88`, Layer 2 caught `subtotal + CGST + SGST != grand_total`, and Layer 3 Pass 2A recovered **`36681.88`** cleanly (`risk = 0.000`, skipping Pass 2B — only 2 GPU calls total, yielding 6 Auto-Accepted + 1 Self-Corrected + 3 Flagged Review). Now drag the **Target Silent Error SLA ($\alpha$) slider** from `1.0%` to `2.0%` ($\tau = 0.2529$) and click **Run 5-Layer Audit** again → **9 Auto-Accepted + 1 Self-Corrected = 10/10 automated, 0 Flagged Review**.
  > "Watch what happens on `gst_06_clean`: Patram 1.5's first pass had a single-digit slip on the grand total — `36881.88` instead of `36681.88`. Layer 2 catches the GST arithmetic mismatch instantly, and Layer 3's focused OCR 3.0 Pass 2A self-corrects it to `36681.88` without even needing an enhanced-image pass. And when an operator dials our Conformal SLA slider from 1% to 2%, automation jumps cleanly from 70% to 100% while staying strictly under the risk bound."
- **Visual 3 — Unreadable Abstention (`lab_21_abstention`, $\alpha = 1.0\%$):** Select `lab_21_abstention` → click **Run 5-Layer Audit**. Point to the dark ink smudge over Haemoglobin and the red **`ABSTAINED`** badge on `haemoglobin_g_dl`, while all **6 legible fields stay `AUTO_ACCEPT`** (1 GPU call).
  > "On an ink-smudged lab report, Patram 1.5 abstains cleanly on the unreadable Haemoglobin value instead of guessing, while automating all 6 legible fields."
- **Visual 4 — Deterministic Conflict Trap (`gst_27_conflict_trap`, $\alpha = 1.0\%$):** Select `gst_27_conflict_trap` → click **Run 5-Layer Audit**. Point to red **`FAIL [seller_gstin_mod36]`** (`risk = 0.98`, `FLAG_REVIEW`) catching the corrupted GSTIN check digit while automating 8/10 fields (9/10 at $\alpha = 2\%$). *(Optionally also mention `lab_26_conflict_trap`, where `FAIL [haemoglobin_value_status_consistency]` flags a contradictory clinical flag.)*
  > "And on a tampered invoice with a single corrupted GSTIN check digit, Layer 2 catches the Mod-36 checksum violation deterministically with 0.98 risk — zero chance of a silent error."

## 2:00 – 2:35 | Real A100-80GB Ablations, Conformal Guarantee & 4-Way Quantization
- **Visual:** Switch to the **5-Layer Architecture & GPU Benchmarks** tab and scroll across the tables and 5 plots (`risk_coverage_curve.png`, `ablation_ser_coverage.png`, `conformal_sla_calibration.png`, `quantization_pareto.png`, `per_field_accuracy.png`).
- **Voiceover:**
  > "All numbers come directly from real `bharatgenai/Patram1.5-7B` runs on an NVIDIA A100-80GB across `PatramSafe-India-90` and public `CORD-v2`. On `PatramSafe-India-90`, PatramShield cuts Silent Error Rate **103×** — from **20.60%** down to **0.20%** — reaching **99.61% selective accuracy** at **51.0% automation** at 1% SLA, and **73.2% automation** at **0.60% SER** at 2% SLA, passing all four Conformal SLAs from 0.5% to 5%. On public `CORD-v2`, SER drops **48.6×** from **20.42%** to **0.42%**. And across all four precisions — `bf16`, `fp16`, `int8`, and `nf4` — PatramShield holds **0.00% SER** on our held-out slice: `bf16` delivers **21.5 pages per minute** at **\$1.46 per 1,000 pages** on A100, while `int8` (**10.67 GB VRAM**) and `nf4` (**13.59 GB VRAM**) both fit on a single 16 GB T4 GPU."

## 2:35 – 2:45 | Closing
- **Visual:** Show the GitHub repository & single-command reproducible CLI (`eval/run_benchmark.py`).
- **Voiceover:**
  > "PatramShield is Apache-2.0 open source, ships with 22 automated tests and a 1-click GPU notebook, and makes `Patram1.5-7B` production-ready for high-stakes Indian documents. Thanks for watching."
