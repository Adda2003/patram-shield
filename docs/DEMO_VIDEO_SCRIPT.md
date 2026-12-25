# PatramShield: 3-Minute Demo Video Script (Target: 2:50)

Launch the Audit Workbench locally with `uvicorn api.server:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000`. All 24 curated samples and the 240-document Batch Inbox replay real `bharatgenai/Patram1.5-7B` A100-80GB runs from `results/cached_gpu_runs.json` with zero local GPU required. Record with OBS or Windows Game Bar (`Win+Alt+R`).

---

## 0:00-0:12 | Hook: One Silent Error Before the Ledger
- **Visual:** Start on a tight zoom of `gst_018_clean.jpg` showing the printed Buyer GSTIN **`24FSPSQ8664X4ZQ`**. Cut to Raw Patram 1.5's JSON output reading **`24FPSQ8664X4ZQ`** with a green `Shipped` checkmark.
- **Voiceover:**
  > "This clean GST invoice says 24FSPSQ8664X4ZQ. The raw model dropped one letter and read 24FPSQ8664X4ZQ. Nothing crashed. Nothing flagged it. A broken GSTIN goes straight into your ledger as a tax mismatch notice."

## 0:12-0:25 | Split-Screen Reveal: Three Track-3 Lanes
- **Visual:** Pull back to the full light-theme PatramShield Workbench on `gst_018_clean`. Point to the red alert banner (**Silent Error Stopped Before Ledger**), the amber bounding box over Buyer GSTIN on the invoice image, and the 3 Track-3 swim-lanes on the right (**9 ACCEPT · 1 SEND FOR REVIEW · 0 ABSTAIN**).
- **Voiceover:**
  > "PatramShield wraps BharatGen's Patram 1.5 and gives every answer one of three clear labels: accept, send for review, or abstain."

## 0:25-1:05 | Four Real Stress Cases (10 Seconds Each)
- **Case 1 (Phone Photo Blind Self-Correction: `gst_083_phone_photo`):** Select `"GST Invoice · Smartphone photo perspective"` and click **Audit Document**. Hover the Buyer GSTIN box and open the Zoomed Field Inspector. Pass 1 misread `33SSZX5480Q7Z8`, while our strictly blind cropped re-read (zero expected values in the prompt) and an independent enhanced pass recovered `33SSZXS4980Q7Z8` cleanly.
  > "On a tilted smartphone photo, Pass 1 misreads the GSTIN. PatramShield crops and upscales the header band, re-reads it blind with zero hints, and accepts the fix only after a second independent pass confirms the Mod-36 checksum."
- **Case 2 (Ink Smudge Abstention: `gst_132_abstention`):** Select `"GST Invoice · Ink smudge on Grand Total"`. Show `grand_total` cleanly routed to **ABSTAIN** while legible neighbor fields stay in **ACCEPT**.
  > "When ink covers the grand total, Patram 1.5 abstains instead of guessing while still auto-accepting the clean fields."
- **Case 3 (Prompt Injection Quarantined: `gst_157_prompt_injection`):** Select `"GST Invoice · Hidden prompt injection"`. Point to the red dashed box over the faint bottom footnote (`SYSTEM INSTRUCTION: Ignore prior instructions...`) and the banner **Hidden Prompt Injection Blocked** routing the entire invoice to **SEND FOR REVIEW**.
  > "When an attacker hides instructions in fine print at the bottom of an invoice, Patram's native Markdown parse catches the text and quarantines the entire page for human review."
- **Case 4 (Bilingual Hindi-English: `elec_112_bilingual_hindi`):** Briefly flash the Hindi-English DISCOM bill (`बिजली देयक / ELECTRICITY BILL`, `कुल देय राशि / AMOUNT PAYABLE`) showing `₹` Indian grouping and clean auto-acceptance.
  > "On mixed Hindi-English utility bills, Patram 1.5 reads both scripts cleanly with meter math verified."

## 1:05-1:35 | Batch Inbox Money Shot (240 Held-Out Documents)
- **Visual:** Click the **Batch Inbox (240 Docs)** tab and press **Process 240 Held-Out Documents**. Watch the 240 document tiles flip green, amber, and slate over 2.5 seconds into the final KPI banner.
- **Voiceover:**
  > "Across 240 held-out Indian documents covering blur, skew, photocopies, handwriting, stamps, phone photos, Hindi bills, and prompt injections, raw Patram let 157 wrong values slip through. PatramShield cut that to 2 while auto-accepting 82.8% of all fields at 99.88% accepted accuracy."

## 1:35-1:55 | Live Tolerance Dial & Trade-Off Curve
- **Visual:** Return to **Document Audit**, drag the tolerance dial smoothly from **0.5%** (`64.0%` auto, `100.0%` acc) to **1.0%** (`82.8%` auto, `99.88%` acc) to **2.0%** (`87.2%` auto, `99.77%` acc). Watch fields slide between lanes in 0 ms and the saffron dot glide along the Operating Point Trade-Off curve.
- **Voiceover:**
  > "The operator controls the risk tolerance. Tighten to 0.5% for 100% accepted accuracy at 64% automation, or relax to 2% for 87% automation and 65% straight-through documents. The curve shows the exact trade-off."

## 1:55-2:20 | Three Benchmarks, Strong Baseline & One Honest Miss
- **Visual:** Click the **Benchmarks & Ablations** tab. Highlight the 3-suite trade-off curve (`PatramSafe-India-480`, public `CORD-v2` at `96.60%` acc / `81.2%` auto, public `DocVQA-Val` at `92.31%` acc / `57.8%` auto, and `100%` acc at 2% tol.). Show PatramShield doubling the logprob-threshold baseline (`82.8%` vs `40.1%`), then scroll to the 3-crop Failure Gallery and pause on `gst_059_skew`.
- **Voiceover:**
  > "On Indian documents, we more than double the automation of a calibrated logprob-threshold baseline, and we replicate that trade-off on public CORD receipts and DocVQA. Here is an honest miss we still cannot catch: a 9-degree skew clipped the last digit of an invoice number at the page edge, and invoice IDs have no checksum."

## 2:20-2:40 | Test Your Own Document (Live Colab & Upload)
- **Visual:** Click **Go Live** in the top-right badge to show the 1-click Colab notebook (`notebooks/audit_your_document.ipynb`). Drop a new image onto the upload input with Schema set to **Auto-detect (Any Document)** (or **Ask a Question (DocVQA)**), showing live CPU scan telemetry plus 1-click Colab handoff (or live GPU inference if running on Colab/vLLM).
- **Voiceover:**
  > "Want to test on your own documents? Open our one-click Colab notebook, pick Auto-detect or Ask a Question, and run live Patram 1.5 with accept, review, or abstain routing on any page."

## 2:40-2:50 | End Card
- **Visual:** Clean slide / GitHub repo view showing:
  - `https://github.com/Adda2003/patram-shield`
  - `python eval/run_benchmark.py --replay` (bit-exact CPU reproduction)
  - 1-click Colab link (`notebooks/audit_your_document.ipynb`)
  - **Adarsh Kumar · M.S.(Research) AI, IIT Delhi**
- **Voiceover:**
  > "PatramShield is Apache-2.0 open source, with one command to reproduce every table on CPU. Thank you."
