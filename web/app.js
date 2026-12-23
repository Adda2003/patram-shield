const state = {
  samples: [],
  health: null,
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

async function init() {
  setupTabs();
  const alphaSlider = document.getElementById("alpha-slider");
  alphaSlider.addEventListener("input", () => {
    document.getElementById("alpha-val").textContent = `${(parseFloat(alphaSlider.value) * 100).toFixed(1)}%`;
  });

  document.getElementById("sample-select").addEventListener("change", onSampleChange);
  document.getElementById("file-input").addEventListener("change", onFileUploadSelect);
  document.getElementById("run-btn").addEventListener("click", runAudit);

  await loadHealth();
  await loadSamples();
  await loadBenchmarks();
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

async function loadHealth() {
  const res = await fetch("/api/health");
  const data = await res.json();
  state.health = data;

  const modeEl = document.getElementById("mode-badge");
  if (data.backend_mode.startsWith("hf") || data.backend_mode === "vllm") {
    modeEl.textContent = `LIVE PATRAM 1.5 (${data.backend_mode})`;
    modeEl.className = "badge badge-live";
  } else if (data.backend_mode === "replay_gpu_cache") {
    modeEl.textContent = "OFFLINE GPU REPLAY (Patram 1.5)";
    modeEl.className = "badge badge-replay";
  } else {
    modeEl.textContent = "LOCAL SCAN + INVARIANT MODE (No GPU)";
    modeEl.className = "badge badge-warn";
  }

  const calEl = document.getElementById("cal-badge");
  calEl.textContent = data.conformal_calibrated
    ? `CRC Calibrated (n=${data.conformal_n_cal})`
    : "CRC Default Prior";
  calEl.className = data.conformal_calibrated ? "badge badge-live" : "badge badge-neutral";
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
    opt.textContent = `[${s.doc_type}] ${s.doc_id} (${s.category} / ${s.degradation})`;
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
  document.getElementById("doc-preview").src = s.image_url;
  document.getElementById("doc-meta-tag").textContent = `${s.category} | ${s.degradation} | split=${s.split}`;
}

function onFileUploadSelect(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  document.getElementById("doc-preview").src = URL.createObjectURL(file);
  document.getElementById("doc-meta-tag").textContent = `Uploaded: ${file.name}`;
}

async function runAudit() {
  const btn = document.getElementById("run-btn");
  btn.disabled = true;
  btn.textContent = "Auditing...";
  try {
    const fd = new FormData();
    const fileInput = document.getElementById("file-input");
    const docType = document.getElementById("doc-type-select").value;
    const alpha = document.getElementById("alpha-slider").value;
    fd.append("doc_type", docType);
    fd.append("alpha", alpha);

    if (fileInput.files && fileInput.files[0]) {
      fd.append("file", fileInput.files[0]);
    } else {
      fd.append("sample_id", document.getElementById("sample-select").value);
    }

    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Audit failed");
    renderAudit(data);
  } catch (err) {
    const banner = document.getElementById("notice-banner");
    banner.textContent = `Error: ${err.message}`;
    banner.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 5-Layer Audit";
  }
}

function renderAudit(data) {
  const banner = document.getElementById("notice-banner");
  if (data.summary && data.summary.notice) {
    banner.textContent = data.summary.notice;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }

  // Layer 0 telemetry
  const sq = data.scan_quality;
  document.getElementById("scan-verdict").textContent = sq.is_unreadable
    ? "UNREADABLE (REJECTED)"
    : `Quality ${(sq.quality_score * 100).toFixed(0)}%`;
  document.getElementById("scan-metrics").innerHTML = `
    <div class="tele-box"><span class="k">Blur (Laplacian)</span><span class="v">${sq.blur_score}</span></div>
    <div class="tele-box"><span class="k">Contrast</span><span class="v">${(sq.contrast_score * 100).toFixed(1)}%</span></div>
    <div class="tele-box"><span class="k">Skew Est.</span><span class="v">${sq.estimated_skew_deg}&deg;</span></div>
    <div class="tele-box"><span class="k">Ink Density</span><span class="v">${(sq.ink_density * 100).toFixed(2)}%</span></div>
    <div class="tele-box"><span class="k">Resolution</span><span class="v">${sq.width}&times;${sq.height}</span></div>
    <div class="tele-box"><span class="k">Quality Score</span><span class="v">${sq.quality_score.toFixed(2)}</span></div>
  `;
  const issuesEl = document.getElementById("scan-issues");
  issuesEl.innerHTML = (sq.issues || []).map((i) => `<li>${esc(i)}</li>`).join("");

  // Routing summary
  const counts = data.summary.counts || {};
  document.getElementById("tau-pill").textContent = `Conformal tau=${data.conformal_threshold} (alpha=${(data.target_ser_alpha * 100).toFixed(1)}%)`;
  document.getElementById("timing-pill").textContent = `Total ${data.timings.total_ms.toFixed(0)}ms | GPU calls: ${data.timings.gpu_calls}`;
  document.getElementById("routing-summary").innerHTML = `
    <div class="kpi kpi-green"><span class="num">${counts.AUTO_ACCEPT || 0}</span><span class="lbl">Auto-Accepted</span></div>
    <div class="kpi kpi-blue"><span class="num">${counts.SELF_CORRECTED || 0}</span><span class="lbl">Self-Corrected</span></div>
    <div class="kpi kpi-amber"><span class="num">${counts.FLAG_REVIEW || 0}</span><span class="lbl">Flagged Review</span></div>
    <div class="kpi kpi-red"><span class="num">${counts.ABSTAINED || 0}</span><span class="lbl">Abstained</span></div>
  `;

  // Fields table
  const tbody = document.getElementById("fields-tbody");
  tbody.innerHTML = "";
  for (const f of data.fields || []) {
    const riskPct = Math.round((f.risk_score || 0) * 100);
    const barColor = riskPct <= 25 ? "#10b981" : riskPct <= 60 ? "#f59e0b" : "#ef4444";
    const conf = f.confidence || {};
    const escInfo =
      f.escalation && f.escalation.triggered
        ? `<div style="margin-top:4px;color:#93c5fd;font-size:0.76rem;">OCR 3.0 Re-Read: ${esc(f.escalation.outcome)} (pass2a=${esc(f.escalation.reread_value)}, pass2b=${f.escalation.enhanced_value === null || f.escalation.enhanced_value === undefined ? "skipped" : esc(f.escalation.enhanced_value)})</div>`
        : "";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${esc(f.field)}</strong></td>
      <td><code>${f.value === null ? "null" : esc(f.value)}</code></td>
      <td><span class="status-tag st-${esc(f.status)}">${esc(f.status)}</span></td>
      <td>
        <div>Risk: <strong>${(f.risk_score || 0).toFixed(3)}</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${riskPct}%;background:${barColor};"></div></div>
        <div style="font-size:0.74rem;color:#94a3b8;">min_p=${(conf.min_token_prob || 0).toFixed(2)} | margin=${(conf.min_top1_top2_margin || 0).toFixed(2)}</div>
      </td>
      <td>
        <div>${esc(f.reason)}</div>
        ${escInfo}
      </td>
    `;
    tbody.appendChild(tr);
  }

  // Layer 2 Invariants
  const invEl = document.getElementById("invariants-list");
  const invs = data.invariants || [];
  if (invs.length === 0) {
    invEl.innerHTML = `<div class="inv-item">No cross-field invariants triggered for this payload.</div>`;
  } else {
    invEl.innerHTML = invs
      .map(
        (i) =>
          `<div class="inv-item ${i.passed ? "inv-pass" : "inv-fail"}"><strong>${i.passed ? "PASS" : "FAIL"} [${esc(i.rule_id)}]</strong>: ${esc(i.message)}</div>`
      )
      .join("");
  }
}

async function loadBenchmarks() {
  const res = await fetch("/api/benchmarks");
  const data = await res.json();
  const container = document.getElementById("benchmark-content");

  if (data.status !== "ready") {
    container.innerHTML = `
      <div class="notice">${esc(data.message)}</div>
      <p style="color:#94a3b8;font-size:0.88rem;">
        Once <code>results/gpu_eval_results.json</code> and <code>results/figures/*.png</code> are downloaded from
        <code>notebooks/run_patram15_gpu_eval.ipynb</code>, refresh this tab to view full Risk-Coverage curves,
        5-layer ablations, per-field accuracy, and FP16 / INT8 / NF4 GPU speed &amp; cost tables.
      </p>
    `;
    return;
  }

  const r = data.results;
  let html = `<p style="color:#94a3b8;">Model: <strong>${esc(r.model_id)}</strong> (${esc(r.quantization)}) | Hardware: <strong>${esc(r.hardware.gpu_name || "GPU")}</strong></p>`;
  for (const [sname, sdata] of Object.entries(r.suites || {})) {
    html += `<h3>${esc(sname)}</h3><div class="table-scroll"><table class="audit-table"><thead><tr>
      <th>Ablation</th><th>SER</th><th>Selective Acc</th><th>Automation</th><th>Unreadable Abst. F1</th><th>Error-Det. F1</th><th>AURC</th><th>ECE</th><th>GPU Calls</th>
    </tr></thead><tbody>`;
    for (const [ab, m] of Object.entries(sdata.ablations || {})) {
      const errF1 = m.error_detection_f1 !== undefined && m.error_detection_f1 !== null ? m.error_detection_f1.toFixed(3) : "--";
      const gpuCalls = m.avg_gpu_calls_per_doc !== undefined ? m.avg_gpu_calls_per_doc.toFixed(2) : "--";
      html += `<tr>
        <td><code>${esc(ab)}</code></td>
        <td>${(m.silent_error_rate * 100).toFixed(2)}%</td>
        <td>${(m.selective_accuracy * 100).toFixed(2)}%</td>
        <td>${(m.automation_rate * 100).toFixed(1)}%</td>
        <td>${m.abstention_f1.toFixed(3)}</td>
        <td>${errF1}</td>
        <td>${m.aurc.toFixed(4)}</td>
        <td>${m.ece.toFixed(4)}</td>
        <td>${gpuCalls}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;

    if (sdata.multi_alpha_calibration && sdata.multi_alpha_calibration.length > 0) {
      html += `<h4>${esc(sname)} — Multi-&alpha; Conformal SLA Calibration</h4><div class="table-scroll"><table class="audit-table"><thead><tr>
        <th>Target SLA (&alpha;)</th><th>Calibrated &tau;</th><th>Empirical SER</th><th>Selective Acc</th><th>Automation</th><th>Guarantee</th>
      </tr></thead><tbody>`;
      for (const row of sdata.multi_alpha_calibration) {
        html += `<tr>
          <td>${(row.target_alpha * 100).toFixed(1)}%</td>
          <td>${row.conformal_threshold_tau.toFixed(4)}</td>
          <td>${(row.empirical_ser * 100).toFixed(2)}%</td>
          <td>${(row.selective_accuracy * 100).toFixed(2)}%</td>
          <td>${(row.automation_rate * 100).toFixed(1)}%</td>
          <td>${row.within_guarantee ? "PASS" : "EXCEEDED"}</td>
        </tr>`;
      }
      html += `</tbody></table></div>`;
    }
  }
  if (r.quantization_benchmark && r.quantization_benchmark.length > 0) {
    html += `<h3>GPU Speed, Measured Cost &amp; Quantization</h3><div class="table-scroll"><table class="audit-table"><thead><tr>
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
        <td>${q.median_latency_s.toFixed(2)}s</td>
        <td>${q.pages_per_min.toFixed(1)}</td>
        <td>$${Number(cost || 0).toFixed(2)}</td>
        <td>${(q.patram_shield_ser * 100).toFixed(2)}%</td>
        <td>${(q.patram_shield_automation_rate * 100).toFixed(1)}%</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;
  }
  if (data.figures && data.figures.length > 0) {
    html += `<div class="fig-grid">` + data.figures.map((u) => `<img src="${esc(u)}" alt="Benchmark figure" />`).join("") + `</div>`;
  }
  container.innerHTML = html;
}

window.addEventListener("DOMContentLoaded", init);
