# PatramShield: 3-Minute Demo Video Script (Target: 2:45)

Run `uvicorn api.server:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000`. All 24/24 dropdown samples replay real `bharatgenai/Patram1.5-7B` A100 GPU runs from `results/cached_gpu_runs.json` with zero local GPU needed. Record with OBS or Windows Game Bar (`Win+Alt+R`).

---

## 0:00-0:20 | Hook: Why Silent Errors Matter
- Visual: Show the Audit Workbench header (`OFFLINE GPU REPLAY (Patram 1.5)` and `CRC Calibrated (n=250)`) with `gst_27_conflict_trap` loaded.
- Voiceover:
  > "Hi, I'm Adarsh Kumar from IIT Delhi. On Indian GST invoices, electricity bills, and clinical lab reports, a wrong extracted value that passes silently causes far more damage than an explicit abstention. I built PatramShield around BharatGen's `Patram1.5-7B` to catch those errors and keep the Silent Error Rate under an operator's SLA."

## 0:20-0:50 | The 5-Layer Pipeline
- Visual: Click the **5-Layer Architecture & GPU Benchmarks** tab and point across the 5-step pipeline diagram.
- Voiceover:
  > "`Patram1.5-7B` does all the reading, with no external OCR. Layer 0 checks blur, skew, and blank pages on CPU in under 20 milliseconds. Layer 1 prompts `Patram1.5-7B` with OCR 3.0 and abstention rules while capturing exact white-box token log-probabilities: weakest-token probability and top-1 vs. top-2 margin per JSON field. Layer 2 runs deterministic Indian verifiers: 15-character GSTIN Mod-36 checksums, GST math, meter math, and clinical flag consistency. Layer 3 runs a focused OCR 3.0 re-read only on suspect fields and accepts self-corrections that fix a failed invariant. Layer 4 applies Split Conformal Risk Control so unseen pages stay below the target Silent Error Rate, like 1%."

## 0:50-1:55 | Live Walkthrough on 4 Real Patram 1.5 Samples
- Visual 1 (Clean 100% Auto-Accept, `lab_02_clean`, alpha = 1.0%): Select `lab_02_clean` and click **Run 5-Layer Audit**. Point to 7 Auto-Accepted, 0 Flagged, 0 Abstained, 1 GPU call, and `PASS [haemoglobin_value_status_consistency]`.
  > "On a clean lab report at a 1% SLA, all 7 fields pass physiological bounds, flag consistency, and conformal risk control in a single GPU call: 100% straight-through automation."
- Visual 2 (Live Self-Correction and SLA Slider, `gst_06_clean`, alpha = 1.0% to 2.0%): Select `gst_06_clean` and click **Run 5-Layer Audit** at alpha = 1.0% (`tau = 0.0200`). Highlight the blue `SELF_CORRECTED` badge on `grand_total`: Pass 1 misread `36881.88`, Layer 2 caught `subtotal + CGST + SGST != grand_total`, and Layer 3 Pass 2A recovered `36681.88` cleanly (`risk = 0.000`, skipping Pass 2B, 2 GPU calls total: 6 Auto-Accepted, 1 Self-Corrected, 3 Flagged Review). Drag the **Target Silent Error SLA** slider from `1.0%` to `2.0%` (`tau = 0.2529`) and click **Run 5-Layer Audit** again to show 9 Auto-Accepted and 1 Self-Corrected (10/10 automated, 0 Flagged Review).
  > "On `gst_06_clean`, Pass 1 had a single-digit slip on the grand total: `36881.88` instead of `36681.88`. Layer 2 catches the GST math mismatch, and Layer 3 Pass 2A fixes it to `36681.88` without an enhanced-image pass. Moving the Conformal SLA slider from 1% to 2% lifts automation from 70% to 100% under the calibrated risk bound."
- Visual 3 (Unreadable Abstention, `lab_21_abstention`, alpha = 1.0%): Select `lab_21_abstention` and click **Run 5-Layer Audit**. Point to the dark ink smudge over Haemoglobin and the red `ABSTAINED` badge on `haemoglobin_g_dl`, while all 6 legible fields stay `AUTO_ACCEPT` (1 GPU call).
  > "On an ink-smudged lab report, Patram 1.5 abstains on the unreadable Haemoglobin value instead of guessing, while automating all 6 legible fields."
- Visual 4 (Deterministic Conflict Trap, `gst_27_conflict_trap`, alpha = 1.0%): Select `gst_27_conflict_trap` and click **Run 5-Layer Audit**. Point to red `FAIL [seller_gstin_mod36]` (`risk = 0.98`, `FLAG_REVIEW`) catching the corrupted GSTIN check digit while automating 8/10 fields (9/10 at alpha = 2%). (Optionally mention `lab_26_conflict_trap`, where `FAIL [haemoglobin_value_status_consistency]` flags a contradictory clinical flag.)
  > "On a tampered invoice with one corrupted GSTIN check digit, Layer 2 catches the Mod-36 checksum failure deterministically at 0.98 risk, leaving zero chance of a silent error."

## 1:55-2:35 | A100-80GB Ablations, Conformal Guarantee, and 4-Way Quantization
- Visual: Switch to **5-Layer Architecture & GPU Benchmarks** and scroll across the tables and 5 plots (`risk_coverage_curve.png`, `ablation_ser_coverage.png`, `conformal_sla_calibration.png`, `quantization_pareto.png`, `per_field_accuracy.png`).
- Voiceover:
  > "All numbers come from real `bharatgenai/Patram1.5-7B` runs on an NVIDIA A100-80GB across `PatramSafe-India-90` and public `CORD-v2`. On `PatramSafe-India-90`, PatramShield cuts SER 103x, from 20.60% down to 0.20%, hitting 99.61% selective accuracy at 51.0% automation for a 1% SLA, and 73.2% automation at 0.60% SER for a 2% SLA, passing all four Conformal SLAs from 0.5% to 5%. On public `CORD-v2`, SER drops 48.6x from 20.42% to 0.42%. Across `bf16`, `fp16`, `int8`, and `nf4`, PatramShield holds 0.00% SER on our held-out slice: `bf16` hits 21.5 pages per minute at \$1.46 per 1,000 pages on A100, while `int8` (10.67 GB VRAM) and `nf4` (13.59 GB VRAM) both fit on a single 16 GB T4 GPU."

## 2:35-2:45 | Closing
- Visual: Show the GitHub repository and reproducible CLI (`eval/run_benchmark.py`).
- Voiceover:
  > "PatramShield is Apache-2.0 open source, ships with 22 automated tests and a 1-click GPU notebook, and makes `Patram1.5-7B` safe to deploy on high-stakes Indian documents. Thanks for watching."
