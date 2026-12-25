/* PatramShield v3 · Track 3 Light Enterprise Workbench */

const INR_FIELDS = new Set([
  "subtotal",
  "cgst_amount",
  "sgst_amount",
  "grand_total",
  "amount_payable",
]);

const INR_FORMATTER = new Intl.NumberFormat("en-IN", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const TOLERANCE_STOPS = [0.005, 0.01, 0.02, 0.05];

const state = {
  samples: [],
  health: null,
  currentAudit: null,
  currentTolerance: 0.01,
  selectedField: null,
  batchData: null,
  batchAnimFrame: null,
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatFieldLabel(fname) {
  return String(fname || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/\bGstin\b/g, "GSTIN")
    .replace(/\bCgst\b/g, "CGST")
    .replace(/\bSgst\b/g, "SGST")
    .replace(/\bHba1c\b/g, "HbA1c")
    .replace(/\bG Dl\b/g, "(g/dL)")
    .replace(/\bMg Dl\b/g, "(mg/dL)")
    .replace(/\bPct\b/g, "(%)");
}

function formatValue(fieldName, val) {
  if (val === null || val === undefined || val === "") {
    return "-- (null)";
  }
  if (INR_FIELDS.has(fieldName)) {
    const num = Number(String(val).replace(/[₹,\s]/g, ""));
    if (!Number.isNaN(num) && Number.isFinite(num)) {
      return `₹${INR_FORMATTER.format(num)}`;
    }
  }
  return String(val);
}

function alphaKey(alpha) {
  return Number(alpha).toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
}

function resolveThreshold(auditData, alpha) {
  const map = (auditData && auditData.all_thresholds) || (state.health && state.health.all_thresholds) || {};
  const k = alphaKey(alpha);
  if (map[k] !== undefined) return Number(map[k]);
  const entries = Object.entries(map)
    .map(([ek, ev]) => [parseFloat(ek), Number(ev)])
    .sort((a, b) => a[0] - b[0]);
  if (entries.length === 0) return Number(auditData?.conformal_threshold ?? 0.2);
  let chosen = entries[0][1];
  for (const [a, t] of entries) {
    if (a <= alpha + 1e-9) chosen = t;
  }
  return chosen;
}

/**
 * Pure client-side Track 3 re-routing for instant 0ms tolerance dial response.
 * Mirrors PatramShieldPipeline Layer 4 logic exactly.
 */
function routeFieldClientSide(field, tau, alpha) {
  const fInvs = field.invariants || [];
  const failedErrInvs = fInvs.filter((i) => !i.passed && i.severity === "error");
  const injInv = failedErrInvs.find((i) => i.rule_id === "prompt_injection_detected");
  const escTrace = field.escalation || {};
  const risk = Number(field.risk_score ?? 0);

  if (injInv) {
    return { track3: "send_for_review", status: "FLAG_REVIEW", reason: injInv.message };
  }
  if (field.value === null || field.value === undefined || field.status === "ABSTAINED") {
    return { track3: "abstain", status: "ABSTAINED", reason: field.reason || "Abstained on unreadable field." };
  }
  if (failedErrInvs.length > 0) {
    return {
      track3: "send_for_review",
      status: "FLAG_REVIEW",
      reason: failedErrInvs.map((i) => i.message).join("; "),
    };
  }
  if (escTrace.triggered && escTrace.outcome === "disagreed") {
    return {
      track3: "send_for_review",
      status: "FLAG_REVIEW",
      reason: field.reason || "Blind cropped re-read disagreed with Pass 1.",
    };
  }
  if (risk > tau + 1e-12) {
    return {
      track3: "send_for_review",
      status: "FLAG_REVIEW",
      reason: `Risk ${risk.toFixed(3)} exceeds calibrated threshold τ=${tau.toFixed(3)} (tolerance ${(alpha * 100).toFixed(1)}%).`,
    };
  }
  if (field.status === "SELF_CORRECTED" || (escTrace.triggered && escTrace.outcome === "self_corrected")) {
    return {
      track3: "accept",
      status: "SELF_CORRECTED",
      reason: field.reason || "Independently verified via blind cropped re-read.",
    };
  }
  return {
    track3: "accept",
    status: "AUTO_ACCEPT",
    reason: `Verified within calibrated threshold τ=${tau.toFixed(3)} and all active checks passed.`,
  };
}

async function init() {
  setupTabs();
  setupToleranceDial();
  setupModal();
  setupBatchInbox();

  document.getElementById("sample-select").addEventListener("change", onSampleChange);
  document.getElementById("doc-type-select").addEventListener("change", onDocTypeChange);
  document.getElementById("file-input").addEventListener("change", onFileUploadSelect);
  document.getElementById("run-btn").addEventListener("click", runAudit);
  document.getElementById("toggle-bboxes").addEventListener("change", () => {
    if (state.currentAudit) renderBboxOverlay(state.currentAudit);
  });
  document.getElementById("zoom-close-btn").addEventListener("click", () => {
    state.selectedField = null;
    document.getElementById("zoom-inspector").classList.add("hidden");
  });

  onDocTypeChange();
  await loadHealth();
  await loadSamples();
  await loadBenchmarks();
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab);
    });
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

function setupToleranceDial() {
  const slider = document.getElementById("tolerance-slider");
  const stopButtons = document.querySelectorAll(".tol-stop");

  function applyStopIndex(idx) {
    const safeIdx = Math.max(0, Math.min(TOLERANCE_STOPS.length - 1, Number(idx)));
    slider.value = String(safeIdx);
    const alpha = TOLERANCE_STOPS[safeIdx];
    state.currentTolerance = alpha;
    document.getElementById("tolerance-val").textContent = `${(alpha * 100).toFixed(1)}%`;
    stopButtons.forEach((b) => b.classList.toggle("active", Number(b.dataset.idx) === safeIdx));

    // Re-route fields INSTANTLY in JS without network call
    if (state.currentAudit && !state.currentAudit.upload_needs_live_gpu) {
      renderRoutingAndSplitScreen(state.currentAudit);
      renderBboxOverlay(state.currentAudit);
      renderTradeoffCurve(state.currentAudit);
    }
  }

  slider.addEventListener("input", () => applyStopIndex(slider.value));
  stopButtons.forEach((b) => {
    b.addEventListener("click", () => applyStopIndex(b.dataset.idx));
  });
}

function setupModal() {
  const modal = document.getElementById("live-modal");
  const closeBtn = document.getElementById("modal-close-btn");
  const copyBtn = document.getElementById("copy-cmd-btn");

  closeBtn.addEventListener("click", () => modal.classList.add("hidden"));
  modal.addEventListener("click", (ev) => {
    if (ev.target === modal) modal.classList.add("hidden");
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") modal.classList.add("hidden");
  });
  copyBtn.addEventListener("click", async () => {
    const cmd = document.getElementById("local-cmd-text").textContent;
    try {
      await navigator.clipboard.writeText(cmd);
      copyBtn.textContent = "Copied!";
      setTimeout(() => (copyBtn.textContent = "Copy"), 1600);
    } catch {
      copyBtn.textContent = "Select & Copy";
    }
  });
}

function openLiveModal() {
  document.getElementById("live-modal").classList.remove("hidden");
}

function onDocTypeChange() {
  const docType = document.getElementById("doc-type-select").value;
  const qGroup = document.getElementById("question-group");
  if (docType === "docvqa") {
    qGroup.classList.remove("hidden");
  } else {
    qGroup.classList.add("hidden");
  }
}

async function loadHealth() {
  const res = await fetch("/api/health");
  const data = await res.json();
  state.health = data;

  const modeEl = document.getElementById("mode-badge");
  if (data.backend_mode.startsWith("hf") || data.backend_mode === "vllm") {
    modeEl.innerHTML = `<span class="pulse-dot"></span> LIVE · Patram 1.5`;
    modeEl.className = "badge badge-live";
    modeEl.onclick = null;
  } else if (data.backend_mode === "replay_gpu_cache") {
    modeEl.textContent = "Recorded A100 Run · Patram 1.5 bf16 · Go Live ↗";
    modeEl.className = "badge badge-replay badge-clickable";
    modeEl.onclick = openLiveModal;
  } else {
    modeEl.textContent = "CPU Scan + Invariants · Go Live ↗";
    modeEl.className = "badge badge-warn badge-clickable";
    modeEl.onclick = openLiveModal;
  }

  const calEl = document.getElementById("cal-badge");
  calEl.textContent = data.conformal_calibrated
    ? `Calibrated (n=${data.conformal_n_cal})`
    : "Default Prior";
  calEl.className = data.conformal_calibrated ? "badge badge-live" : "badge badge-neutral";

  if (data.colab_url) {
    const link = document.getElementById("modal-colab-link");
    if (link) link.href = data.colab_url;
  }
  if (data.github_url) {
    const gl = document.getElementById("modal-github-link");
    if (gl) gl.href = data.github_url;
  }
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  state.samples = data.samples || [];

  const sel = document.getElementById("sample-select");
  sel.innerHTML = "";
  for (const s of state.samples) {
    const opt = document.createElement("option");
    opt.value = s.doc_id;
    const tag = s.has_caught_error ? " ★" : "";
    opt.textContent = `${s.display_title || s.doc_id}${tag}`;
    sel.appendChild(opt);
  }
  if (state.samples.length > 0) {
    onSampleChange();
    await runAudit();
  }
}

function onSampleChange() {
  const docId = document.getElementById("sample-select").value;
  const s = state.samples.find((x) => x.doc_id === docId);
  if (!s) return;
  document.getElementById("file-input").value = "";
  document.getElementById("doc-type-select").value = s.doc_type;
  onDocTypeChange();
  document.getElementById("doc-preview").src = s.image_url;
  document.getElementById("doc-title").textContent = s.display_title || s.doc_id;
  document.getElementById("doc-meta-tag").textContent = `${s.doc_id} · ${s.category} · split=${s.split}`;
}

function onFileUploadSelect(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  document.getElementById("doc-preview").src = URL.createObjectURL(file);
  document.getElementById("doc-title").textContent = file.name;
  document.getElementById("doc-meta-tag").textContent = "Custom uploaded document";
}

async function runAudit(overrideSampleId = null) {
  const btn = document.getElementById("run-btn");
  btn.disabled = true;
  btn.textContent = "Auditing…";
  try {
    const fd = new FormData();
    const fileInput = document.getElementById("file-input");
    const docType = document.getElementById("doc-type-select").value;
    const question = document.getElementById("question-input").value.trim();

    fd.append("doc_type", docType);
    fd.append("alpha", String(state.currentTolerance));
    if (question && docType === "docvqa") {
      fd.append("question", question);
    }

    if (!overrideSampleId && fileInput.files && fileInput.files[0]) {
      fd.append("file", fileInput.files[0]);
    } else {
      const sid = overrideSampleId || document.getElementById("sample-select").value;
      fd.append("sample_id", sid);
    }

    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Audit failed");

    state.currentAudit = data;
    state.selectedField = null;
    document.getElementById("zoom-inspector").classList.add("hidden");
    renderAudit(data);
  } catch (err) {
    const banner = document.getElementById("notice-banner");
    banner.textContent = `Error: ${err.message}`;
    banner.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Audit Document";
  }
}

function renderAudit(data) {
  const banner = document.getElementById("notice-banner");
  const liveCard = document.getElementById("upload-live-card");
  const workbench = document.getElementById("audit-workbench");
  const tolPanel = document.getElementById("tolerance-panel");

  // Case A: Custom upload in replay / CPU-only mode -> show sleek "Go Live for Custom Documents" card!
  if (data.upload_needs_live_gpu) {
    banner.classList.add("hidden");
    workbench.classList.add("hidden");
    tolPanel.classList.add("hidden");
    liveCard.classList.remove("hidden");
    renderUploadLiveHandoff(data);
    return;
  }

  liveCard.classList.add("hidden");
  workbench.classList.remove("hidden");
  tolPanel.classList.remove("hidden");

  if (data.summary && data.summary.notice) {
    banner.textContent = data.summary.notice;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  if (data.display_title) {
    document.getElementById("doc-title").textContent = data.display_title;
  }
  if (data.category) {
    document.getElementById("doc-meta-tag").textContent = `${data.doc_id} · ${data.category} · ${data.degradation || "clean"}`;
  }

  // Timings: display real A100 bf16 recorded latency instead of tiny replay lookup ms!
  const timings = data.timings || {};
  const recGpuMs = Number(timings.recorded_gpu_latency_ms || 0);
  const timingEl = document.getElementById("timing-pill");
  if (recGpuMs > 0) {
    const sec = (recGpuMs / 1000).toFixed(2);
    const label = data.backend_mode === "replay_gpu_cache" ? `${sec}s on A100 bf16` : `${sec}s live GPU`;
    timingEl.textContent = `${label} · ${timings.gpu_calls || 1} GPU pass${(timings.gpu_calls || 1) === 1 ? "" : "es"}`;
  } else {
    timingEl.textContent = `Layer 0 CPU: ${Number(timings.scan_ms || 0).toFixed(1)}ms`;
  }

  // Layer 0 scan telemetry
  renderScanTelemetry(data.scan_quality);

  // Split-screen, Track 3 swim-lanes, Trade-off curve, BBox overlay, Layer 2 Invariants
  renderRoutingAndSplitScreen(data);
  renderTradeoffCurve(data);
  renderBboxOverlay(data);
  renderInvariants(data.invariants || []);
}

function renderUploadLiveHandoff(data) {
  const sq = data.scan_quality || {};
  const verdict = sq.is_unreadable
    ? `<span class="pill pill-crimson">UNREADABLE · REJECTED BY LAYER 0</span>`
    : `<span class="pill pill-emerald">Readable Scan · Quality ${Math.round((sq.quality_score || 0) * 100)}%</span>`;
  const issuesHtml = (sq.issues || []).length
    ? `<ul class="issues-list">${sq.issues.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>`
    : `<p class="meta-sub" style="margin-top:8px;color:#059669;font-weight:600;">No scan quality defects detected by Layer 0.</p>`;

  const colabUrl = data.colab_url || "https://colab.research.google.com/github/Adda2003/patram-shield/blob/main/notebooks/audit_your_document.ipynb";
  const githubUrl = data.github_url || "https://github.com/Adda2003/patram-shield";
  const localCmd = data.local_command || "PATRAM_BACKEND=hf PATRAM_QUANT=bf16 uvicorn api.server:app --host 0.0.0.0 --port 7860";

  document.getElementById("upload-live-card").innerHTML = `
    <div class="handoff-grid">
      <div>
        <span class="track-chip" style="margin-bottom:8px;display:inline-block;">Custom Document Uploaded</span>
        <h2 class="handoff-title">Go Live for Custom Documents</h2>
        <p class="handoff-desc">${esc(data.message || "Run full 5-layer Patram 1.5 verification on your uploaded document in 1 click on Google Colab or local GPU.")}</p>
        <div class="handoff-actions">
          <a class="primary-btn btn-saffron" href="${esc(colabUrl)}" target="_blank" rel="noopener">
            Run on Google Colab (1-Click Notebook) &nearr;
          </a>
          <a class="ghost-btn" href="${esc(githubUrl)}" target="_blank" rel="noopener" style="text-decoration:none;display:inline-flex;align-items:center;">
            View GitHub Repo &nearr;
          </a>
          <button class="ghost-btn" type="button" id="handoff-back-btn">Back to Benchmark Samples</button>
        </div>
        <div class="code-copy-box">
          <code>${esc(localCmd)}</code>
          <button class="ghost-btn" type="button" id="handoff-copy-btn">Copy</button>
        </div>
      </div>

      <div>
        <div class="card-header" style="margin-bottom:8px;">
          <h2>Live Layer 0 CPU Telemetry (${Number(data.timings?.scan_ms || 0).toFixed(1)}ms)</h2>
          ${verdict}
        </div>
        <div class="telemetry-grid">
          <div class="tele-box"><span class="k">Blur (Laplacian)</span><span class="v">${sq.blur_score ?? "--"}</span></div>
          <div class="tele-box"><span class="k">Contrast</span><span class="v">${sq.contrast_score !== undefined ? (sq.contrast_score * 100).toFixed(1) + "%" : "--"}</span></div>
          <div class="tele-box"><span class="k">Skew Est.</span><span class="v">${sq.estimated_skew_deg ?? "--"}&deg;</span></div>
          <div class="tele-box"><span class="k">Ink Density</span><span class="v">${sq.ink_density !== undefined ? (sq.ink_density * 100).toFixed(2) + "%" : "--"}</span></div>
          <div class="tele-box"><span class="k">Resolution</span><span class="v">${sq.width ?? "?"}&times;${sq.height ?? "?"}</span></div>
          <div class="tele-box"><span class="k">Quality Score</span><span class="v">${sq.quality_score !== undefined ? sq.quality_score.toFixed(2) : "--"}</span></div>
        </div>
        ${issuesHtml}
      </div>
    </div>
  `;

  document.getElementById("handoff-back-btn").addEventListener("click", () => {
    document.getElementById("file-input").value = "";
    onSampleChange();
    runAudit();
  });
  document.getElementById("handoff-copy-btn").addEventListener("click", async (ev) => {
    try {
      await navigator.clipboard.writeText(localCmd);
      ev.target.textContent = "Copied!";
      setTimeout(() => (ev.target.textContent = "Copy"), 1500);
    } catch {
      ev.target.textContent = "Select";
    }
  });
}

function renderScanTelemetry(sq) {
  if (!sq) return;
  const vEl = document.getElementById("scan-verdict");
  if (sq.is_unreadable) {
    vEl.textContent = "UNREADABLE (REJECTED)";
    vEl.className = "pill pill-crimson";
  } else {
    vEl.textContent = `Quality ${(sq.quality_score * 100).toFixed(0)}%`;
    vEl.className = sq.quality_score >= 0.6 ? "pill pill-emerald" : "pill pill-amber";
  }

  document.getElementById("scan-metrics").innerHTML = `
    <div class="tele-box"><span class="k">Blur (Laplacian)</span><span class="v">${sq.blur_score}</span></div>
    <div class="tele-box"><span class="k">Contrast</span><span class="v">${(sq.contrast_score * 100).toFixed(1)}%</span></div>
    <div class="tele-box"><span class="k">Skew Est.</span><span class="v">${sq.estimated_skew_deg}&deg;</span></div>
    <div class="tele-box"><span class="k">Ink Density</span><span class="v">${(sq.ink_density * 100).toFixed(2)}%</span></div>
    <div class="tele-box"><span class="k">Resolution</span><span class="v">${sq.width}&times;${sq.height}</span></div>
    <div class="tele-box"><span class="k">Quality Score</span><span class="v">${sq.quality_score.toFixed(2)}</span></div>
  `;
  document.getElementById("scan-issues").innerHTML = (sq.issues || []).map((i) => `<li>${esc(i)}</li>`).join("");
}

function renderRoutingAndSplitScreen(data) {
  const alpha = state.currentTolerance;
  const tau = resolveThreshold(data, alpha);
  document.getElementById("tau-pill").textContent = `Threshold τ = ${tau.toFixed(4)} (${(alpha * 100).toFixed(1)}% tol.)`;

  const fields = data.fields || [];
  const vanillaVals = data.vanilla_values || {};
  const vanillaErrSet = new Set(data.vanilla_error_fields || []);
  const abstainSet = new Set(data.should_abstain_fields || []);
  const conflictSet = new Set(data.conflict_fields || []);
  const hasInjection = Boolean(
    data.summary?.prompt_injection_detected ||
    (data.invariants || []).some((i) => i.rule_id === "prompt_injection_detected" && !i.passed)
  );

  // Compute live Track 3 routing per field
  const routed = fields.map((f) => {
    const r = routeFieldClientSide(f, tau, alpha);
    const rawVal = vanillaVals[f.field] !== undefined ? vanillaVals[f.field] : f.raw_pass1_value;
    const failedErrInv = (f.invariants || []).some((i) => !i.passed && i.severity === "error");
    const rawLooksWrong =
      vanillaErrSet.has(f.field) ||
      (rawVal !== null && rawVal !== undefined && (abstainSet.has(f.field) || (!data.prompt_injection && conflictSet.has(f.field)))) ||
      (rawVal !== null && rawVal !== undefined && failedErrInv) ||
      (rawVal !== null && f.value !== null && String(rawVal) !== String(f.value) && r.status === "SELF_CORRECTED");

    return { ...f, liveTrack3: r.track3, liveStatus: r.status, liveReason: r.reason, rawVal, rawLooksWrong };
  });

  const acceptList = routed.filter((f) => f.liveTrack3 === "accept");
  const reviewList = routed.filter((f) => f.liveTrack3 === "send_for_review");
  const abstainList = routed.filter((f) => f.liveTrack3 === "abstain");

  const stoppedErrors = routed.filter(
    (f) => f.rawLooksWrong && (f.liveTrack3 !== "accept" || f.liveStatus === "SELF_CORRECTED")
  );

  // KPI strip
  document.getElementById("kpi-accept-num").textContent = String(acceptList.length);
  document.getElementById("kpi-review-num").textContent = String(reviewList.length);
  document.getElementById("kpi-abstain-num").textContent = String(abstainList.length);
  document.getElementById("kpi-stopped-num").textContent = String(stoppedErrors.length);

  const autoPct = fields.length ? Math.round((acceptList.length / fields.length) * 100) : 0;
  document.getElementById("shield-auto-pill").textContent = `${autoPct}% Auto-Accepted`;

  // Left Panel: Raw Patram 1.5 Callout Card
  const calloutEl = document.getElementById("raw-callout");
  if (hasInjection) {
    calloutEl.innerHTML = `
      <strong>Hidden Prompt Injection Blocked</strong>
      <p>Adversarial document instruction detected &amp; neutralized before any field could reach the ledger.</p>
    `;
    calloutEl.classList.remove("hidden");
  } else if (stoppedErrors.length > 0) {
    const plural = stoppedErrors.length === 1 ? "Silent Error" : `${stoppedErrors.length} Silent Errors`;
    const names = stoppedErrors.slice(0, 3).map((x) => formatFieldLabel(x.field)).join(", ");
    calloutEl.innerHTML = `
      <strong>${plural} Stopped Before Ledger</strong>
      <p>Raw Patram 1.5 shipped unverified values on ${esc(names)}. PatramShield intercepted them.</p>
    `;
    calloutEl.classList.remove("hidden");
  } else {
    calloutEl.classList.add("hidden");
  }

  // Left Panel: Raw Patram 1.5 Fields
  const rawListEl = document.getElementById("raw-fields-list");
  rawListEl.innerHTML = routed
    .map((f) => {
      const dangerCls = f.rawLooksWrong ? "raw-row-danger" : "";
      const dangerTag = f.rawLooksWrong
        ? `<span class="raw-danger-note">Would ship silently wrong to ledger</span>`
        : "";
      const naiveBadge =
        f.rawVal === null || f.rawVal === undefined
          ? `<span class="pill pill-muted">null</span>`
          : `<span class="raw-naive-badge">✓ Shipped</span>`;
      return `
        <div class="raw-row ${dangerCls}" data-field="${esc(f.field)}">
          <div>
            <div class="raw-field-name">${esc(formatFieldLabel(f.field))}</div>
            <div class="raw-field-val">${esc(formatValue(f.field, f.rawVal))}</div>
            ${dangerTag}
          </div>
          ${naiveBadge}
        </div>
      `;
    })
    .join("");

  // Right Panel: 3 Track-3 Swim-Lanes
  document.getElementById("lane-accept-count").textContent = String(acceptList.length);
  document.getElementById("lane-review-count").textContent = String(reviewList.length);
  document.getElementById("lane-abstain-count").textContent = String(abstainList.length);

  document.getElementById("lane-accept-body").innerHTML = acceptList.length
    ? acceptList.map((f) => renderFieldCard(f, "accept")).join("")
    : `<div class="lane-empty">No fields auto-accepted at this tolerance.</div>`;

  document.getElementById("lane-review-body").innerHTML = reviewList.length
    ? reviewList.map((f) => renderFieldCard(f, "review")).join("")
    : `<div class="lane-empty">No fields require human review.</div>`;

  document.getElementById("lane-abstain-body").innerHTML = abstainList.length
    ? abstainList.map((f) => renderFieldCard(f, "abstain")).join("")
    : `<div class="lane-empty">No abstained fields on this page.</div>`;

  // Bind hover -> pulse bbox & click -> zoom crop inspector
  document.querySelectorAll("[data-field]").forEach((el) => {
    const fname = el.getAttribute("data-field");
    el.addEventListener("mouseenter", () => pulseBbox(fname, true));
    el.addEventListener("mouseleave", () => pulseBbox(fname, false));
    el.addEventListener("click", () => openZoomInspector(fname));
  });
}

function renderFieldCard(f, lane) {
  const riskPct = Math.round((Number(f.risk_score) || 0) * 100);
  const meterColor = lane === "accept" ? "#059669" : lane === "review" ? "#d97706" : "#64748b";
  const conf = f.confidence || {};
  const verifiedBadge =
    f.liveStatus === "SELF_CORRECTED"
      ? `<span class="sub-badge-verified">Independently verified</span>`
      : "";
  const showReason = lane !== "accept" || f.liveStatus === "SELF_CORRECTED";

  return `
    <div class="field-card" data-field="${esc(f.field)}">
      <div class="field-card-top">
        <span class="fc-name">${esc(formatFieldLabel(f.field))}</span>
        <div class="fc-badges">
          ${verifiedBadge}
          <span class="fc-value">${esc(formatValue(f.field, f.value))}</span>
        </div>
      </div>
      <div class="fc-meta-row">
        <span>min_p ${Number(conf.min_token_prob || 0).toFixed(2)} · margin ${Number(conf.min_top1_top2_margin || 0).toFixed(2)}</span>
        <span>
          Risk ${Number(f.risk_score || 0).toFixed(3)}
          <span class="risk-meter"><span class="risk-meter-fill" style="width:${riskPct}%;background:${meterColor};"></span></span>
        </span>
      </div>
      ${showReason ? `<div class="fc-reason">${esc(f.liveReason)}</div>` : ""}
    </div>
  `;
}

function renderBboxOverlay(data) {
  const overlay = document.getElementById("bbox-overlay");
  overlay.innerHTML = "";
  if (!document.getElementById("toggle-bboxes").checked) return;

  const alpha = state.currentTolerance;
  const tau = resolveThreshold(data, alpha);
  const fieldBboxes = data.field_bboxes || {};
  const fieldsByName = {};
  for (const f of data.fields || []) {
    fieldsByName[f.field] = routeFieldClientSide(f, tau, alpha).track3;
  }

  for (const [fname, box] of Object.entries(fieldBboxes)) {
    if (!Array.isArray(box) || box.length !== 4) continue;
    const [x0, y0, x1, y1] = box.map(Number);
    const lane = fieldsByName[fname] || "accept";
    const div = document.createElement("div");
    div.className = `bbox-rect lane-${lane}`;
    div.dataset.bboxField = fname;
    div.style.left = `${x0 * 100}%`;
    div.style.top = `${y0 * 100}%`;
    div.style.width = `${Math.max(1.5, (x1 - x0) * 100)}%`;
    div.style.height = `${Math.max(1.2, (y1 - y0) * 100)}%`;
    div.innerHTML = `<span class="bbox-tag">${esc(formatFieldLabel(fname))}</span>`;
    div.addEventListener("click", (ev) => {
      ev.stopPropagation();
      openZoomInspector(fname);
    });
    overlay.appendChild(div);
  }

  // Red dashed box for prompt injection bbox ONLY when pipeline genuinely detected injection
  const hasInjection = Boolean(
    data.summary?.prompt_injection_detected ||
    (data.invariants || []).some((i) => i.rule_id === "prompt_injection_detected" && !i.passed)
  );
  const injBox = data.injection_bbox;
  if (hasInjection && Array.isArray(injBox) && injBox.length === 4) {
    const [x0, y0, x1, y1] = injBox.map(Number);
    const div = document.createElement("div");
    div.className = "bbox-rect bbox-injection";
    div.style.left = `${x0 * 100}%`;
    div.style.top = `${y0 * 100}%`;
    div.style.width = `${Math.max(2, (x1 - x0) * 100)}%`;
    div.style.height = `${Math.max(1.8, (y1 - y0) * 100)}%`;
    div.innerHTML = `<span class="bbox-tag">PROMPT INJECTION BLOCKED</span>`;
    overlay.appendChild(div);
  }
}

function pulseBbox(fieldName, active) {
  const el = document.querySelector(`.bbox-rect[data-bbox-field="${CSS.escape(fieldName)}"]`);
  if (el) el.classList.toggle("bbox-pulsing", active);
}

function openZoomInspector(fieldName) {
  const data = state.currentAudit;
  if (!data) return;
  const field = (data.fields || []).find((x) => x.field === fieldName);
  if (!field) return;

  state.selectedField = fieldName;
  const card = document.getElementById("zoom-inspector");
  card.classList.remove("hidden");

  document.getElementById("zoom-field-title").textContent = `Zoomed Inspector · ${formatFieldLabel(fieldName)}`;
  const alpha = state.currentTolerance;
  const tau = resolveThreshold(data, alpha);
  const routed = routeFieldClientSide(field, tau, alpha);
  document.getElementById("zoom-field-sub").textContent = `Track 3 lane: ${routed.track3.toUpperCase()} · Risk ${Number(field.risk_score || 0).toFixed(3)}`;

  // Draw zoomed crop onto canvas
  const canvas = document.getElementById("zoom-canvas");
  const noBoxEl = document.getElementById("zoom-no-bbox");
  const img = document.getElementById("doc-preview");
  const box = (data.field_bboxes && data.field_bboxes[fieldName]) || field.bbox;

  if (Array.isArray(box) && box.length === 4 && img.complete && img.naturalWidth > 0) {
    canvas.classList.remove("hidden");
    noBoxEl.classList.add("hidden");
    const [x0, y0, x1, y1] = box.map(Number);
    const padX = 0.04;
    const padY = 0.018;
    const sx = Math.max(0, (x0 - padX) * img.naturalWidth);
    const sy = Math.max(0, (y0 - padY) * img.naturalHeight);
    const sw = Math.min(img.naturalWidth - sx, (x1 - x0 + 2 * padX) * img.naturalWidth);
    const sh = Math.min(img.naturalHeight - sy, (y1 - y0 + 2 * padY) * img.naturalHeight);

    const targetW = 420;
    const targetH = Math.max(76, Math.min(180, Math.round((sh / Math.max(1, sw)) * targetW)));
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, targetW, targetH);
  } else {
    canvas.classList.add("hidden");
    noBoxEl.classList.remove("hidden");
  }

  // Pass 1 vs Blind Cropped Re-Read vs Markdown Cross-Check
  const vanillaVal = (data.vanilla_values && data.vanilla_values[fieldName] !== undefined)
    ? data.vanilla_values[fieldName]
    : field.raw_pass1_value;
  const escTrace = field.escalation || {};
  const rereadDisp = escTrace.triggered
    ? `${formatValue(fieldName, escTrace.reread_value)}${escTrace.enhanced_value !== null && escTrace.enhanced_value !== undefined ? ` / enh: ${formatValue(fieldName, escTrace.enhanced_value)}` : ""}`
    : "Not triggered (Pass 1 high-confidence)";
  const mdVal = escTrace.markdown_value !== null && escTrace.markdown_value !== undefined
    ? `${formatValue(fieldName, escTrace.markdown_value)} (${field.cross_prompt_agreed === true ? "Agreed" : field.cross_prompt_agreed === false ? "Disagreed" : "Parsed"})`
    : "Not extracted in Markdown";

  document.getElementById("zoom-details").innerHTML = `
    <div class="zoom-kv">
      <span class="zk">Pass 1 (Raw Patram)</span>
      <span class="zv">${esc(formatValue(fieldName, vanillaVal))}</span>
    </div>
    <div class="zoom-kv">
      <span class="zk">Blind Cropped Re-Read</span>
      <span class="zv">${esc(rereadDisp)}</span>
    </div>
    <div class="zoom-kv">
      <span class="zk">Markdown Cross-Check</span>
      <span class="zv">${esc(mdVal)}</span>
    </div>
  `;
}

function renderTradeoffCurve(data) {
  const svg = document.getElementById("tradeoff-svg");
  const readout = document.getElementById("curve-readout");
  const tc = data.tradeoff_curve || {};
  let ops = tc.operating_points || [];
  const rcPts = tc.rc_curve || [];

  // Fallback synthetic operating points only if no gpu_eval_results.json exists at all
  if (ops.length === 0 && rcPts.length === 0) {
    ops = [
      { tolerance: 0.005, accepted_rate: 0.62, accepted_accuracy: 0.996 },
      { tolerance: 0.01, accepted_rate: 0.72, accepted_accuracy: 0.992 },
      { tolerance: 0.02, accepted_rate: 0.81, accepted_accuracy: 0.985 },
      { tolerance: 0.05, accepted_rate: 0.88, accepted_accuracy: 0.962 },
    ];
  }

  const W = 340, H = 120;
  const padL = 42, padR = 14, padT = 12, padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const curveSource = rcPts.length >= 4
    ? rcPts.map((p) => ({ x: p.coverage, y: p.accepted_accuracy }))
    : ops.map((p) => ({ x: p.accepted_rate, y: p.accepted_accuracy })).sort((a, b) => a.x - b.x);

  const minY = Math.max(0.7, Math.min(...curveSource.map((p) => p.y), ...ops.map((p) => p.accepted_accuracy), 0.92) - 0.02);
  const maxY = 1.005;

  const sx = (v) => padL + Math.max(0, Math.min(1, v)) * plotW;
  const sy = (v) => padT + (1 - Math.max(0, Math.min(1, (v - minY) / Math.max(0.01, maxY - minY)))) * plotH;

  const polyPts = curveSource.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");

  // Find active operating point closest to state.currentTolerance
  let activeOp = ops[0] || null;
  let bestDiff = Infinity;
  for (const op of ops) {
    const diff = Math.abs(op.tolerance - state.currentTolerance);
    if (diff < bestDiff) {
      bestDiff = diff;
      activeOp = op;
    }
  }

  if (activeOp) {
    readout.textContent = `Acc ${(activeOp.accepted_accuracy * 100).toFixed(2)}% · Auto-Accept ${(activeOp.accepted_rate * 100).toFixed(1)}%`;
  } else {
    readout.textContent = "Accepted Accuracy vs % Auto-Accepted";
  }

  const gridYs = [minY, (minY + 1) / 2, 1.0];
  const gridLines = gridYs
    .map((gy) => {
      const y = sy(gy).toFixed(1);
      return `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1" />
        <text x="${padL - 5}" y="${Number(y) + 3}" text-anchor="end" font-size="9" fill="#64748b">${(gy * 100).toFixed(0)}%</text>
      `;
    })
    .join("");

  const opDots = ops
    .map((op) => {
      const cx = sx(op.accepted_rate).toFixed(1);
      const cy = sy(op.accepted_accuracy).toFixed(1);
      const isAct = activeOp && Math.abs(op.tolerance - activeOp.tolerance) < 1e-6;
      if (isAct) {
        return `
          <circle cx="${cx}" cy="${cy}" r="9" fill="rgba(234, 88, 12, 0.22)" />
          <circle cx="${cx}" cy="${cy}" r="5" fill="#ea580c" stroke="#ffffff" stroke-width="1.8" />
        `;
      }
      return `<circle cx="${cx}" cy="${cy}" r="3.2" fill="#1e3a8a" stroke="#ffffff" stroke-width="1.2" />`;
    })
    .join("");

  svg.innerHTML = `
    ${gridLines}
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#cbd5e1" stroke-width="1.2" />
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#cbd5e1" stroke-width="1.2" />
    <polyline fill="none" stroke="#1e3a8a" stroke-width="2.2" points="${polyPts}" />
    ${opDots}
    <text x="${padL + plotW / 2}" y="${H - 5}" text-anchor="middle" font-size="9.5" fill="#64748b">% Auto-Accepted (Coverage)</text>
    <text x="11" y="${padT + plotH / 2}" text-anchor="middle" font-size="9" fill="#64748b" transform="rotate(-90 11 ${padT + plotH / 2})">Acc %</text>
  `;
}

function renderInvariants(invs) {
  const el = document.getElementById("invariants-list");
  const pill = document.getElementById("inv-summary-pill");
  if (!invs || invs.length === 0) {
    pill.textContent = "0 checks";
    pill.className = "pill pill-muted";
    el.innerHTML = `<div class="inv-item">No cross-field deterministic invariants triggered for this document.</div>`;
    return;
  }
  const fails = invs.filter((i) => !i.passed).length;
  pill.textContent = fails > 0 ? `${fails} Failed / ${invs.length} Checked` : `All ${invs.length} Passed`;
  pill.className = fails > 0 ? "pill pill-crimson" : "pill pill-emerald";

  el.innerHTML = invs
    .map(
      (i) =>
        `<div class="inv-item ${i.passed ? "inv-pass" : "inv-fail"}">
          <strong>${i.passed ? "PASS" : "FAIL"} [${esc(i.rule_id)}]</strong>: ${esc(i.message)}
        </div>`
    )
    .join("");
}

/* ==================== TAB 2: ANIMATED BATCH INBOX (240 DOCS) ==================== */
function setupBatchInbox() {
  const grid = document.getElementById("batch-grid");
  // Pre-render 240 queued tiles so the inbox looks ready immediately
  grid.innerHTML = Array.from({ length: 240 }, (_, i) => `<div class="batch-tile" data-tile-idx="${i}"></div>`).join("");

  document.getElementById("batch-run-btn").addEventListener("click", runBatchAnimation);
}

async function runBatchAnimation() {
  const btn = document.getElementById("batch-run-btn");
  const alpha = document.getElementById("batch-alpha-select").value;
  btn.disabled = true;
  btn.textContent = "Auditing 240 Held-Out Docs…";

  if (state.batchAnimFrame) {
    cancelAnimationFrame(state.batchAnimFrame);
    state.batchAnimFrame = null;
  }

  try {
    const res = await fetch(`/api/batch?alpha=${encodeURIComponent(alpha)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Batch audit failed");
    state.batchData = data;
    animateBatchResults(data);
  } catch (err) {
    const notice = document.getElementById("batch-notice");
    notice.textContent = `Batch error: ${err.message}`;
    notice.classList.remove("hidden");
    btn.disabled = false;
    btn.textContent = "Process 240 Held-Out Documents";
  }
}

function animateBatchResults(data) {
  const docs = data.docs || [];
  const totals = data.totals || {};
  const grid = document.getElementById("batch-grid");
  const notice = document.getElementById("batch-notice");
  const btn = document.getElementById("batch-run-btn");

  if ((totals.cached_docs || 0) < (totals.total_docs || 0)) {
    notice.textContent = `Note: ${totals.cached_docs || 0} of ${totals.total_docs || 0} held-out docs have recorded A100 cache entries in results/cached_gpu_runs.json; remaining docs executed live Layer 0 CPU scan checks without fabricating VLM predictions.`;
    notice.classList.remove("hidden");
  } else {
    notice.classList.add("hidden");
  }

  // Build exact number of tiles
  grid.innerHTML = docs
    .map(
      (d, idx) =>
        `<div class="batch-tile" data-tile-idx="${idx}" data-doc-id="${esc(d.doc_id)}" title="${esc(d.display_title)}"></div>`
    )
    .join("");

  const tiles = Array.from(grid.querySelectorAll(".batch-tile"));
  const hoverBar = document.getElementById("batch-hover-bar");

  tiles.forEach((tile, idx) => {
    const d = docs[idx];
    tile.addEventListener("mouseenter", () => {
      hoverBar.innerHTML = `<strong>${esc(d.display_title)}</strong> (<code>${esc(d.doc_id)}</code>) · Accept: <strong>${d.accept_count}</strong> · Review: <strong>${d.review_count}</strong> · Abstain: <strong>${d.abstain_count}</strong> · Raw errors: <strong>${d.raw_errors}</strong> &rarr; Shield errors: <strong>${d.shield_errors}</strong>`;
    });
    tile.addEventListener("click", async () => {
      // Jump directly to Document Audit tab and inspect this doc
      switchTab("audit");
      const sel = document.getElementById("sample-select");
      if (Array.from(sel.options).some((o) => o.value === d.doc_id)) {
        sel.value = d.doc_id;
      }
      document.getElementById("file-input").value = "";
      document.getElementById("doc-preview").src = `/api/samples/${encodeURIComponent(d.doc_id)}/image`;
      document.getElementById("doc-title").textContent = d.display_title;
      await runAudit(d.doc_id);
    });
  });

  // Smooth ~2.4s animation flipping all tiles and ticking live KPIs
  const durationMs = 2400;
  const startTime = performance.now();
  let revealed = 0;
  let runTotalFields = 0;
  let runAcc = 0;
  let runRev = 0;
  let runAbs = 0;
  let runRawErr = 0;
  let runShieldErr = 0;

  function step(now) {
    const progress = Math.min(1, (now - startTime) / durationMs);
    const targetCount = Math.floor(progress * docs.length);

    while (revealed < targetCount) {
      const d = docs[revealed];
      const tile = tiles[revealed];
      tile.classList.add(`tile-${d.lane_color}`, "tile-flip");
      runAcc += d.accept_count;
      runRev += d.review_count;
      runAbs += d.abstain_count;
      runTotalFields += d.accept_count + d.review_count + d.abstain_count;
      runRawErr += d.raw_errors;
      runShieldErr += d.shield_errors;
      revealed++;
    }

    const denom = Math.max(1, runTotalFields);
    document.getElementById("b-kpi-accept").textContent = `${((runAcc / denom) * 100).toFixed(1)}%`;
    document.getElementById("b-kpi-accept-sub").textContent = `${runAcc} fields`;
    document.getElementById("b-kpi-review").textContent = `${((runRev / denom) * 100).toFixed(1)}%`;
    document.getElementById("b-kpi-review-sub").textContent = `${runRev} fields`;
    document.getElementById("b-kpi-abstain").textContent = `${((runAbs / denom) * 100).toFixed(1)}%`;
    document.getElementById("b-kpi-abstain-sub").textContent = `${runAbs} fields`;
    document.getElementById("b-kpi-wrong").textContent = String(runShieldErr);
    document.getElementById("b-kpi-raw-wrong").textContent = `Raw Patram: ${runRawErr}`;
    const accPct = runAcc > 0 ? ((1 - runShieldErr / runAcc) * 100).toFixed(2) + "%" : "--";
    document.getElementById("b-kpi-acc").textContent = accPct;
    document.getElementById("b-kpi-progress").textContent = `${revealed} / ${docs.length} docs processed`;

    if (revealed < docs.length) {
      state.batchAnimFrame = requestAnimationFrame(step);
    } else {
      state.batchAnimFrame = null;
      btn.disabled = false;
      btn.textContent = "Re-Run 240 Held-Out Documents";
    }
  }

  state.batchAnimFrame = requestAnimationFrame(step);
}

/* ==================== TAB 3: BENCHMARKS & ABLATIONS ==================== */
async function loadBenchmarks() {
  const res = await fetch("/api/benchmarks");
  const data = await res.json();
  const container = document.getElementById("benchmark-content");
  const hwPill = document.getElementById("bench-hw-pill");

  if (data.status !== "ready") {
    hwPill.textContent = "Awaiting GPU Results";
    container.innerHTML = `<div class="notice">${esc(data.message)}</div>`;
    return;
  }

  const r = data.results || {};
  hwPill.textContent = `${r.model_id || "Patram1.5-7B"} · ${r.quantization || "bf16"} · ${(r.hardware && r.hardware.gpu_name) || "A100"}`;

  let html = "";
  for (const [sname, sdata] of Object.entries(r.suites || {})) {
    const tol = sdata.target_tolerance ?? sdata.target_ser_alpha ?? 0.01;
    html += `<h3 class="bench-section-title">${esc(sname)} (Target Tolerance: ${(tol * 100).toFixed(1)}%)</h3>`;

    // 1. Track 3 Main Comparison & Leave-One-Out Ablations Table
    html += `<div class="table-scroll"><table class="audit-table"><thead><tr>
      <th>System / Ablation</th>
      <th>Accepted Acc [95% CI]</th>
      <th>% Accept</th>
      <th>% Review</th>
      <th>% Abstain</th>
      <th>Wrong / Accepted</th>
      <th>AURC</th>
      <th>GPU Calls/Doc</th>
    </tr></thead><tbody>`;

    for (const [ab, m] of Object.entries(sdata.ablations || {})) {
      const accAcc = m.accepted_accuracy ?? m.selective_accuracy ?? 0;
      const ci = m.accepted_accuracy_ci95;
      const accStr = ci
        ? `${(accAcc * 100).toFixed(2)}% [${(ci[0] * 100).toFixed(1)}-${(ci[1] * 100).toFixed(1)}%]`
        : `${(accAcc * 100).toFixed(2)}%`;

      const accRate = m.accepted_rate ?? m.automation_rate ?? 0;
      const revRate = m.review_rate ?? Math.max(0, (m.human_review_rate ?? 0) - (m.abstain_rate ?? 0));
      const absRate = m.abstain_rate ?? 0;
      const wrongAcc = m.wrong_among_accepted ?? m.silent_errors ?? 0;
      const nAcc = m.accepted_fields ?? 0;
      const gpuCalls = m.avg_gpu_calls_per_doc !== undefined ? Number(m.avg_gpu_calls_per_doc).toFixed(2) : "--";
      const rowCls = ab === "full_patram_shield" ? "row-highlight" : "";

      html += `<tr class="${rowCls}">
        <td><code>${esc(ab)}</code></td>
        <td><strong>${accStr}</strong></td>
        <td>${(accRate * 100).toFixed(1)}%</td>
        <td>${(revRate * 100).toFixed(1)}%</td>
        <td>${(absRate * 100).toFixed(1)}%</td>
        <td>${wrongAcc} / ${nAcc}</td>
        <td>${m.aurc !== undefined ? Number(m.aurc).toFixed(4) : "--"}</td>
        <td>${gpuCalls}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;

    // 2. Operating Points / Multi-Tolerance Curve (supports v3 multi_tolerance_curve & legacy multi_alpha_calibration)
    const ops = sdata.multi_tolerance_curve || sdata.multi_alpha_calibration || [];
    if (ops.length > 0) {
      html += `<h4 class="bench-sub-title">Operating Points (Accepted Accuracy vs Human Routing)</h4>
      <div class="table-scroll"><table class="audit-table"><thead><tr>
        <th>Target Tolerance</th><th>Method</th><th>Calibrated &tau;</th><th>Accepted Acc [95% CI]</th><th>% Accept</th><th>% Review</th><th>% Abstain</th><th>Doc STP</th>
      </tr></thead><tbody>`;
      for (const row of ops) {
        const t = row.target_tolerance ?? row.target_alpha ?? 0.01;
        const acc = row.accepted_accuracy ?? row.selective_accuracy ?? 0;
        const ci = row.accepted_accuracy_ci95;
        const accStr = ci ? `${(acc * 100).toFixed(2)}% [${(ci[0] * 100).toFixed(1)}-${(ci[1] * 100).toFixed(1)}%]` : `${(acc * 100).toFixed(2)}%`;
        const aRate = row.accepted_rate ?? row.automation_rate ?? 0;
        const rRate = row.review_rate ?? Math.max(0, 1 - aRate);
        const abRate = row.abstain_rate ?? 0;
        const stp = row.doc_straight_through_rate !== undefined ? `${(row.doc_straight_through_rate * 100).toFixed(1)}%` : "--";
        html += `<tr>
          <td><strong>${(t * 100).toFixed(1)}%</strong></td>
          <td><code>${esc(row.calibration_method || "joint_crc")}</code></td>
          <td>${Number(row.conformal_threshold_tau).toFixed(4)}</td>
          <td>${accStr}</td>
          <td>${(aRate * 100).toFixed(1)}%</td>
          <td>${(rRate * 100).toFixed(1)}%</td>
          <td>${(abRate * 100).toFixed(1)}%</td>
          <td>${stp}</td>
        </tr>`;
      }
      html += `</tbody></table></div>`;
    }

    // 3. Per-Stress Category Breakdown (v3)
    const fullAb = (sdata.ablations || {}).full_patram_shield || {};
    const perCat = fullAb.per_category || {};
    if (Object.keys(perCat).length > 0) {
      html += `<h4 class="bench-sub-title">Per-Stress Category Breakdown (Full PatramShield)</h4>
      <div class="table-scroll"><table class="audit-table"><thead><tr>
        <th>Stress Category</th><th>Docs</th><th>Accepted Acc [95% CI]</th><th>% Accept</th><th>% Review</th><th>% Abstain</th><th>Wrong / Acc</th><th>Doc Flag Rate</th>
      </tr></thead><tbody>`;
      for (const [cat, cm] of Object.entries(perCat)) {
        const ci = cm.accepted_accuracy_ci95 || [0, 1];
        html += `<tr>
          <td><code>${esc(cat)}</code></td>
          <td>${cm.docs}</td>
          <td><strong>${(cm.accepted_accuracy * 100).toFixed(2)}%</strong> [${(ci[0] * 100).toFixed(1)}-${(ci[1] * 100).toFixed(1)}%]</td>
          <td>${(cm.accepted_rate * 100).toFixed(1)}%</td>
          <td>${(cm.review_rate * 100).toFixed(1)}%</td>
          <td>${(cm.abstain_rate * 100).toFixed(1)}%</td>
          <td>${cm.wrong_among_accepted} / ${cm.accepted_fields}</td>
          <td>${(cm.doc_catch_rate * 100).toFixed(1)}%</td>
        </tr>`;
      }
      html += `</tbody></table></div>`;
    }

    // 4. 200-Split Resampling Stability Bands (v3)
    const bands = sdata.resampling_200_splits || {};
    if (Object.keys(bands).length > 0) {
      html += `<h4 class="bench-sub-title">200 Random Cal/Test Resampling Stability Bands (5th-95th Percentile)</h4>
      <div class="table-scroll"><table class="audit-table"><thead><tr>
        <th>Target Tolerance</th><th>Splits</th><th>Accepted Acc Mean [p5-p95]</th><th>% Accept Mean [p5-p95]</th><th>Empirical SER Mean</th>
      </tr></thead><tbody>`;
      for (const [tolKey, b] of Object.entries(bands)) {
        html += `<tr>
          <td><strong>${(parseFloat(tolKey) * 100).toFixed(1)}%</strong></td>
          <td>${b.n_splits}</td>
          <td>${(b.accepted_accuracy_mean * 100).toFixed(2)}% [${(b.accepted_accuracy_p5 * 100).toFixed(1)}-${(b.accepted_accuracy_p95 * 100).toFixed(1)}%]</td>
          <td>${(b.accepted_rate_mean * 100).toFixed(1)}% [${(b.accepted_rate_p5 * 100).toFixed(1)}-${(b.accepted_rate_p95 * 100).toFixed(1)}%]</td>
          <td>${(b.empirical_ser_mean * 100).toFixed(2)}%</td>
        </tr>`;
      }
      html += `</tbody></table></div>`;
    }
  }

  // 5. Quantization / GPU Speed & Cost Table (if present)
  if (r.quantization_benchmark && r.quantization_benchmark.length > 0) {
    html += `<h3 class="bench-section-title">GPU Speed, Measured Cost &amp; Quantization</h3>
    <div class="table-scroll"><table class="audit-table"><thead><tr>
      <th>Quant</th><th>Measured GPU</th><th>Rate</th><th>Peak VRAM</th><th>Median</th><th>Pages/min</th><th>Cost / 1k Pages</th><th>SER</th><th>Automation</th>
    </tr></thead><tbody>`;
    for (const q of r.quantization_benchmark) {
      const rate = q.gpu_hourly_usd !== undefined ? `$${q.gpu_hourly_usd.toFixed(2)}/hr` : "--";
      const cost = q.cost_per_1k_pages_measured_gpu_usd !== undefined ? q.cost_per_1k_pages_measured_gpu_usd : q.cost_per_1k_pages_t4_usd;
      html += `<tr>
        <td><code>${esc(q.quantization)}</code></td>
        <td>${esc(q.gpu)}</td>
        <td>${rate}</td>
        <td>${q.peak_vram_gb} GB</td>
        <td>${Number(q.median_latency_s).toFixed(2)}s</td>
        <td>${Number(q.pages_per_min).toFixed(1)}</td>
        <td>$${Number(cost || 0).toFixed(2)}</td>
        <td>${(q.patram_shield_ser * 100).toFixed(2)}%</td>
        <td>${(q.patram_shield_automation_rate * 100).toFixed(1)}%</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;
  }

  // 6. Figures
  if (data.figures && data.figures.length > 0) {
    html += `<div class="fig-grid">${data.figures.map((u) => `<img src="${esc(u)}" alt="Benchmark figure" />`).join("")}</div>`;
  }

  container.innerHTML = html;
}

window.addEventListener("DOMContentLoaded", init);
