# PatramShield: 3-Minute Demo Video Script (Target: 2:45)

Run `uvicorn api.server:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000`. All 24/24 dropdown samples replay real `bharatgenai/Patram1.5-7B` A100 GPU runs from `results/cached_gpu_runs.json` with zero local GPU needed. Record with OBS or Windows Game Bar (`Win+Alt+R`).

---

## 0:00-0:20 | Hook: Why Silent Errors Matter
- Visual: Show the Audit Workbench header (`OFFLINE GPU REPLAY (Patram 1.5)` and `CRC Calibrated (n=250)`) with `gst_27_conflict_trap` loaded.
- Voiceover:
  > "Hi, I'm Adarsh Kumar from IIT Delhi. On Indian GST invoices, utility bills, and lab reports, a silent extraction error causes far more harm than an abstention. I built PatramShield around BharatGen's Patram 1.5 to hold Silent Error Rate under an operator's SLA."

## 0:20-0:50 | The 5-Layer Pipeline
- Visual: Click the **5-Layer Architecture & GPU Benchmarks** tab and point across the 5-step pipeline diagram.
- Voiceover:
  > "Patram 1.5 handles all reading with no external OCR. Layer 0 rejects blank or blurry scans on CPU in under 20 milliseconds. Layer 1 prompts Patram 1.5 with OCR 3.0 and captures per-field token log-probs and top-1 vs. top-2 margins. Layer 2 checks GSTIN Mod-36, GST math, meter math, and lab flags. Layer 3 re-reads only suspect fields to self-correct failures. Layer 4 runs Split Conformal Risk Control to hold your target SLA."

## 0:50-1:55 | Live Walkthrough on 4 Real Patram 1.5 Samples
- Visual 1 (Clean 100% Auto-Accept, `lab_02_clean`, alpha = 1.0%): Select `lab_02_clean` and click **Run 5-Layer Audit**. Point to 7 Auto-Accepted, 0 Flagged, 0 Abstained, 1 GPU call, and `PASS [haemoglobin_value_status_consistency]`.
  > "On a clean lab report at a 1% SLA, all 7 fields pass physiological bounds, flag checks, and conformal risk in one GPU call: 100% automation."
- Visual 2 (Live Self-Correction and SLA Slider, `gst_06_clean`, alpha = 1.0% to 2.0%): Select `gst_06_clean` and click **Run 5-Layer Audit** at alpha = 1.0% (`tau = 0.0200`). Highlight the blue `SELF_CORRECTED` badge on `grand_total`: Pass 1 misread `36881.88`, Layer 2 caught `subtotal + CGST + SGST != grand_total`, and Layer 3 Pass 2A recovered `36681.88` cleanly (`risk = 0.000`, skipping Pass 2B, 2 GPU calls total: 6 Auto-Accepted, 1 Self-Corrected, 3 Flagged Review). Drag the **Target Silent Error SLA** slider from `1.0%` to `2.0%` (`tau = 0.2529`) and click **Run 5-Layer Audit** again to show 9 Auto-Accepted and 1 Self-Corrected (10/10 automated, 0 Flagged Review).
  > "On this GST invoice, Pass 1 misreads the grand total as 36881.88 instead of 36681.88. Layer 2 flags the math mismatch, and Layer 3 Pass 2A fixes it directly. Dialing the SLA slider from 1% to 2% raises automation from 70% to 100% under the bound."
- Visual 3 (Unreadable Abstention, `lab_21_abstention`, alpha = 1.0%): Select `lab_21_abstention` and click **Run 5-Layer Audit**. Point to the dark ink smudge over Haemoglobin and the red `ABSTAINED` badge on `haemoglobin_g_dl`, while all 6 legible fields stay `AUTO_ACCEPT` (1 GPU call).
  > "On an ink-smudged lab report, Patram 1.5 abstains on the unreadable Haemoglobin field instead of guessing, while automating all 6 legible fields."
- Visual 4 (Deterministic Conflict Trap, `gst_27_conflict_trap`, alpha = 1.0%): Select `gst_27_conflict_trap` and click **Run 5-Layer Audit**. Point to red `FAIL [seller_gstin_mod36]` (`risk = 0.98`, `FLAG_REVIEW`) catching the corrupted GSTIN check digit while automating 8/10 fields (9/10 at alpha = 2%). (Optionally mention `lab_26_conflict_trap`, where `FAIL [haemoglobin_value_status_consistency]` flags a contradictory clinical flag.)
  > "On a tampered invoice with a corrupted GSTIN check digit, Layer 2 flags the Mod-36 checksum failure at 0.98 risk, preventing a silent error."

## 1:55-2:35 | A100-80GB Ablations, Conformal Guarantee, and 4-Way Quantization
- Visual: Switch to **5-Layer Architecture & GPU Benchmarks** and scroll across the tables and 5 plots (`risk_coverage_curve.png`, `ablation_ser_coverage.png`, `conformal_sla_calibration.png`, `quantization_pareto.png`, `per_field_accuracy.png`).
- Voiceover:
  > "All benchmarks ran on Patram 1.5 on an A100-80GB. On PatramSafe-India-90, PatramShield cuts Silent Error Rate 103x, from 20.60% to 0.20%, hitting 99.61% selective accuracy and passing all four SLAs from 0.5% to 5%. On public CORD-v2, SER drops 48.6x to 0.42%. Across bf16, fp16, int8, and nf4, SER stays 0.00% on the held-out slice: bf16 costs $1.46 per 1,000 pages on A100, and int8 and nf4 both fit on a 16 GB T4."

## 2:35-2:45 | Closing
- Visual: Show the GitHub repository and reproducible CLI (`eval/run_benchmark.py`).
- Voiceover:
  > "PatramShield is Apache-2.0 open source, with 22 automated tests and a 1-click GPU notebook. Thanks for watching."
