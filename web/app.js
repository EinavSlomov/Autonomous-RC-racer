// Warm Daylight Racing Studio — Unified Telemetry & Control Cockpit

const state = {
  running: false,
  emergencyStopped: false,
  mode: "simulator",
  driveMode: "autonomous",
  videosLoaded: false,
  manualWheelNorm: 0.0,
  manualThrottleNorm: 0.0,
  manualThrottleTarget: 0.0,
  wheelDragging: false,
  keysDown: new Set(),
};

const el = {
  statusDot: document.getElementById("status-dot"),
  healthPill: document.getElementById("health-pill"),
  runBadge: document.getElementById("run-badge"),
  btnEstop: document.getElementById("btn-estop"),
  btnStartPause: document.getElementById("btn-start-pause"),
  btnReset: document.getElementById("btn-reset"),
  btnMarkLap: document.getElementById("btn-mark-lap"),
  modeBtns: document.querySelectorAll(".mode-btn"),
  driveModeSwitcher: document.getElementById("drive-mode-switcher"),
  driveBtns: document.querySelectorAll(".drive-btn"),
  tabBtns: document.querySelectorAll(".tab-btn"),
  tabPanels: {
    race: document.getElementById("tab-race"),
    calibrate: document.getElementById("tab-calibrate"),
    logs: document.getElementById("tab-logs"),
  },
  minimapCard: document.getElementById("minimap-card"),
  selectLayout: document.getElementById("select-layout"),
  selectTheme: document.getElementById("select-theme"),
  toggleStress: document.getElementById("toggle-stress"),
  toggleBevPip: document.getElementById("toggle-bev-pip"),
  selectVideo: document.getElementById("select-video"),
  btnLoadVideo: document.getElementById("btn-load-video"),
  aiTunerBox: document.getElementById("ai-tuner-box"),
  aiSliders: document.getElementById("ai-sliders"),
  runSummaryBanner: document.getElementById("run-summary-banner"),
  summaryVerdictBadge: document.getElementById("summary-verdict-badge"),
  summaryMetricsText: document.getElementById("summary-metrics-text"),
  sliderSpeed: document.getElementById("slider-speed"),
  sliderSteer: document.getElementById("slider-steer"),
  sliderTrim: document.getElementById("slider-trim"),
  sliderCamOffset: document.getElementById("slider-cam-offset"),
  sliderSpeedScale: document.getElementById("slider-speed-scale"),
  sliderKick: document.getElementById("slider-kick"),
  sliderLatency: document.getElementById("slider-latency"),
  labelSpeed: document.getElementById("label-speed"),
  labelSteer: document.getElementById("label-steer"),
  labelTrim: document.getElementById("label-trim"),
  labelCamOffset: document.getElementById("label-cam-offset"),
  labelSpeedScale: document.getElementById("label-speed-scale"),
  labelKick: document.getElementById("label-kick"),
  labelLatency: document.getElementById("label-latency"),
  badgeCalSaved: document.getElementById("badge-cal-saved"),
  valWheel: document.getElementById("val-wheel"),
  valSpeed: document.getElementById("val-speed"),
  valErr: document.getElementById("val-err"),
  valLatency: document.getElementById("val-latency"),
  valMs: document.getElementById("val-ms"),
  valFps: document.getElementById("val-fps"),
  valLap: document.getElementById("val-lap"),
  valProgress: document.getElementById("val-progress"),
  valCurbHits: document.getElementById("val-curb-hits"),
  barCurbL: document.getElementById("bar-curb-l"),
  barCurbR: document.getElementById("bar-curb-r"),
  tunerSummary: document.getElementById("tuner-summary"),
  manualPanel: document.getElementById("manual-panel"),
  touchWheel: document.getElementById("touch-wheel"),
  wheelRing: document.querySelector(".wheel-ring"),
  labelManualWheel: document.getElementById("label-manual-wheel"),
  btnSteerLeft: document.getElementById("btn-steer-left"),
  btnSteerRight: document.getElementById("btn-steer-right"),
  labelManualThrottle: document.getElementById("label-manual-throttle"),
  gearBtns: document.querySelectorAll(".gear-btn"),
  btnManualStop: document.getElementById("btn-manual-stop"),
  overlayCanvas: document.getElementById("overlay-canvas"),
  btnOpenAnalytics: document.getElementById("btn-open-analytics"),
  btnCloseAnalytics: document.getElementById("btn-close-analytics"),
  analyticsPill: document.getElementById("analytics-pill"),
  analyticsModal: document.getElementById("analytics-modal"),
  modalModeBadge: document.getElementById("modal-mode-badge"),
  modalVerdictBadge: document.getElementById("modal-verdict-badge"),
  anSuccess: document.getElementById("an-success"),
  anLock: document.getElementById("an-lock"),
  anVision: document.getElementById("an-vision"),
  anFrames: document.getElementById("an-frames"),
  anLaps: document.getElementById("an-laps"),
  anBest: document.getElementById("an-best"),
  anLearningSvg: document.getElementById("an-learning-svg"),
  anHistoryEmpty: document.getElementById("an-history-empty"),
  anHistoryTable: document.getElementById("an-history-table"),
  anHistoryBody: document.getElementById("an-history-body"),
};

let telemetryWs = null;

async function postJson(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.ok) {
    const json = await res.json();
    if (json.mode) applyStatus(json);
    return json;
  }
  return null;
}

// Sidebar 3-tab switcher
el.tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    el.tabBtns.forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
    Object.entries(el.tabPanels).forEach(([k, panel]) => {
      if (panel) panel.classList.toggle("hidden", k !== target);
    });
  });
});

function setCurbBar(barEl, clearance) {
  if (!barEl) return;
  const pct = Math.max(4, Math.min(100, Math.round(Number(clearance ?? 1) * 100)));
  barEl.style.width = `${pct}%`;
  barEl.style.background = pct < 25 ? "#DC2626" : pct < 50 ? "#D97706" : "#15803D";
}

function applyStatus(data) {
  state.running = Boolean(data.running);
  state.emergencyStopped = Boolean(data.emergency_stopped);
  state.mode = data.mode || "simulator";
  state.driveMode = data.drive_mode || "autonomous";

  el.modeBtns.forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === state.mode));
  el.driveBtns.forEach((btn) => btn.classList.toggle("active", btn.dataset.drive === state.driveMode));

  if (el.minimapCard) el.minimapCard.classList.toggle("hidden", state.mode !== "simulator");
  if (el.btnMarkLap) el.btnMarkLap.classList.toggle("hidden", state.mode !== "live");

  const isVideoMode = state.mode === "video";
  if (el.driveModeSwitcher) el.driveModeSwitcher.classList.toggle("hidden", isVideoMode);
  if (isVideoMode && state.driveMode !== "autonomous") state.driveMode = "autonomous";

  const isManualActive = !isVideoMode && state.driveMode === "manual";
  el.manualPanel.classList.toggle("hidden", !isManualActive);
  document.body.classList.toggle("manual-active", isManualActive);
  if (el.aiSliders) el.aiSliders.classList.toggle("hidden", isManualActive);

  // Health & AC Power Pill (S13b proved battery doubles latency!)
  if (el.healthPill) {
    if (data.ac_power === false) {
      el.healthPill.textContent = "BATTERY (Plug AC!)";
      el.healthPill.className = "health-pill health-warn";
    } else if (state.mode === "live" && data.car_status) {
      const conn = data.car_status.rtsp_connected;
      el.healthPill.textContent = conn ? `${Number(data.car_status.rtsp_fps || 0).toFixed(0)} FPS • AC` : "CAR STANDBY";
      el.healthPill.className = conn ? "health-pill health-ok" : "health-pill";
    } else {
      el.healthPill.textContent = "AC OK";
      el.healthPill.className = "health-pill health-ok";
    }
  }

  // Sync selects & toggles
  if (data.layout && el.selectLayout && el.selectLayout.value !== data.layout) el.selectLayout.value = data.layout;
  if (data.surface_theme && el.selectTheme && el.selectTheme.value !== data.surface_theme) el.selectTheme.value = data.surface_theme;
  if (el.toggleStress) el.toggleStress.checked = Boolean(data.real_car_stress);
  if (el.toggleBevPip) el.toggleBevPip.checked = Boolean(data.show_bev_pip);

  if (!state.videosLoaded && Array.isArray(data.available_videos)) {
    el.selectVideo.innerHTML = "";
    data.available_videos.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      if (name === data.video_name) opt.selected = true;
      el.selectVideo.appendChild(opt);
    });
    state.videosLoaded = true;
  }

  // Status badge & dot
  el.statusDot.classList.toggle("running", state.running && !state.emergencyStopped);
  el.statusDot.classList.toggle("estop", state.emergencyStopped);
  el.btnEstop.classList.toggle("active", state.emergencyStopped);

  if (state.emergencyStopped) {
    el.runBadge.textContent = "E-STOP";
    el.runBadge.className = "badge badge-estop";
    el.btnEstop.textContent = "RELEASE";
    state.manualThrottleTarget = 0.0;
    state.manualThrottleNorm = 0.0;
  } else if (state.running) {
    if (state.driveMode === "manual") {
      el.runBadge.textContent = "MANUAL";
      el.runBadge.className = "badge badge-sage";
    } else if (data.recovering) {
      el.runBadge.textContent = "RECOVERY";
      el.runBadge.className = "badge badge-warn";
    } else if (data.cbf_active) {
      el.runBadge.textContent = "ROLLOUT SHIELD";
      el.runBadge.className = "badge badge-warn";
    } else {
      el.runBadge.textContent = "TRACKING OK";
      el.runBadge.className = "badge badge-sage";
    }
    el.btnEstop.textContent = "\u{1F6D1} STOP";
  } else {
    el.runBadge.textContent = "PAUSED";
    el.runBadge.className = "badge badge-idle";
    el.btnEstop.textContent = "\u{1F6D1} STOP";
  }

  el.btnStartPause.textContent = state.running
    ? "\u23F8 Pause"
    : state.driveMode === "manual"
      ? "\u25B6 Start Manual"
      : "\u25B6 Start";

  // Telemetry strip
  el.valWheel.textContent = `${Number(data.wheel_pct ?? 50).toFixed(1)}%`;
  el.valSpeed.textContent = `${Number(data.speed_pct ?? 0).toFixed(1)}%`;
  setCurbBar(el.barCurbL, data.left_curb_clearance);
  setCurbBar(el.barCurbR, data.right_curb_clearance);
  el.valErr.textContent = Number(data.lateral_error ?? 0).toFixed(2);
  const latMs = Number(data.est_total_latency_ms ?? 0);
  el.valLatency.textContent = `${latMs.toFixed(0)} ms`;
  el.valLatency.style.color = latMs > 200 ? "#DC2626" : latMs > 175 ? "#D97706" : "";
  el.valMs.textContent = `${Number(data.process_time_ms ?? 0).toFixed(1)} ms`;
  el.valFps.textContent = Number(data.fps ?? 0).toFixed(1);
  const elapsed = Math.min(999, Math.round(Number(data.race_elapsed_s ?? 0)));
  el.valLap.textContent = `${data.lap_count ?? 0} · ${elapsed}s`;
  if (el.valProgress) el.valProgress.textContent = `${Math.round(Number(data.lap_progress ?? 0) * 100)}% Lap`;

  if (el.valCurbHits) {
    const hits = Number(data.curb_violations ?? 0);
    el.valCurbHits.textContent = `${hits} Curb Hits`;
    el.valCurbHits.className = hits === 0 ? "badge badge-sage" : "badge badge-estop";
  }

  // Sync sliders without fighting active user drag
  if (data.max_speed_cap_pct !== undefined && document.activeElement !== el.sliderSpeed) {
    const v = Math.round(Number(data.max_speed_cap_pct));
    el.sliderSpeed.value = String(v);
    el.labelSpeed.textContent = `${v}%`;
  }
  if (data.steering_gain !== undefined && document.activeElement !== el.sliderSteer) {
    const v = Number(data.steering_gain);
    el.sliderSteer.value = String(v);
    el.labelSteer.textContent = `${v.toFixed(2)}x`;
  }
  if (data.steering_trim_pct !== undefined && document.activeElement !== el.sliderTrim) {
    const v = Number(data.steering_trim_pct);
    el.sliderTrim.value = String(v);
    el.labelTrim.textContent = `${v > 0 ? "+" : ""}${v.toFixed(1)}%`;
  }
  if (data.camera_center_offset_px !== undefined && document.activeElement !== el.sliderCamOffset) {
    const v = Number(data.camera_center_offset_px);
    el.sliderCamOffset.value = String(v);
    el.labelCamOffset.textContent = `${v > 0 ? "+" : ""}${v.toFixed(0)} px`;
  }
  if (data.speed_scale !== undefined && document.activeElement !== el.sliderSpeedScale) {
    const v = Number(data.speed_scale);
    el.sliderSpeedScale.value = String(v);
    el.labelSpeedScale.textContent = `${v.toFixed(2)}x`;
  }
  if (data.breakaway_kick_pct !== undefined && document.activeElement !== el.sliderKick) {
    const v = Math.round(Number(data.breakaway_kick_pct));
    el.sliderKick.value = String(v);
    el.labelKick.textContent = `${v}%`;
  }
  if (data.live_transport_latency_s !== undefined && document.activeElement !== el.sliderLatency) {
    const ms = Math.round(Number(data.live_transport_latency_s) * 1000);
    el.sliderLatency.value = String(ms);
    el.labelLatency.textContent = `${ms} ms`;
  }

  if (data.tuner && el.tunerSummary) {
    const runs = Number(data.tuner.runs_optimized ?? 0);
    const bestScore = data.tuner.best_run_score != null ? `${Number(data.tuner.best_run_score).toFixed(1)}%` : "--";
    el.tunerSummary.innerHTML = `<strong>${runs}</strong> runs (Best <strong>${bestScore}</strong>) &middot; ${data.tuner.last_optimization_note || "Ready"}`;
  }

  if (el.runSummaryBanner) {
    const showSummary = !state.running && data.run_summary && data.run_summary.total_frames > 0;
    el.runSummaryBanner.classList.toggle("hidden", !showSummary);
    if (showSummary) {
      const s = data.run_summary;
      el.summaryVerdictBadge.textContent = s.passed ? "PASS" : "CHECK";
      el.summaryVerdictBadge.className = s.passed ? "badge badge-sage" : "badge badge-warn";
      el.summaryMetricsText.innerHTML =
        `<strong>${s.total_frames}</strong>f &middot; Vision <strong>${s.mean_vision_ms.toFixed(1)}ms</strong> &middot; Lock <strong>${s.lane_lock_pct.toFixed(1)}%</strong> &middot; Laps <strong>${s.completed_laps}</strong> &middot; Curbs <strong>${s.curb_violation_frames ?? 0}</strong>`;
    }
  }

  updateAnalyticsModal(data);
}

function renderLearningCurve(recent) {
  if (!el.anLearningSvg) return;
  if (!recent || recent.length === 0) {
    el.anLearningSvg.innerHTML = `<text x="280" y="60" text-anchor="middle" fill="#78716C" font-size="13">Run multiple laps or sessions to plot learning progression</text>`;
    return;
  }
  const w = 560, h = 110, pad = 20;
  const pts = recent.map((r, i) => {
    const x = recent.length === 1 ? w / 2 : pad + (i / (recent.length - 1)) * (w - 2 * pad);
    const y = h - pad - (Math.max(0, Math.min(100, Number(r.score || 0))) / 100) * (h - 2 * pad);
    return { x, y, score: Number(r.score || 0), run: r.run, curbs: Number(r.curb_violations || 0) };
  });
  const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const dots = pts
    .map(
      (p) =>
        `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4.5" fill="${p.curbs > 0 ? "#DC2626" : "#1D4ED8"}"><title>Run #${p.run}: ${p.score.toFixed(1)}%</title></circle>`,
    )
    .join("");
  el.anLearningSvg.innerHTML = `
    <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#E6DEC8" stroke-width="1"/>
    <line x1="${pad}" y1="${pad}" x2="${w - pad}" y2="${pad}" stroke="#E6DEC8" stroke-dasharray="4 4" stroke-width="1"/>
    <polyline fill="none" stroke="#1D4ED8" stroke-width="2.5" points="${poly}" />
    ${dots}
  `;
}

function updateAnalyticsModal(data) {
  const s = data.run_summary;
  const t = data.tuner || {};
  if (el.modalModeBadge) el.modalModeBadge.textContent = state.mode.toUpperCase();

  let successPct = null;
  if (s && s.total_frames > 0) {
    const lockPart = Math.min(100, Number(s.lane_lock_pct || 0)) * 0.60;
    const visPart = (Number(s.mean_vision_ms || 0) <= 20 ? 100 : Math.max(0, 100 - (s.mean_vision_ms - 20) * 4)) * 0.20;
    const offRatio = Number(s.off_track_frames || 0) / Math.max(1, Number(s.total_frames));
    const trackPart = Math.max(0, 1 - offRatio * 5) * 100 * 0.20;
    successPct = Math.round(Math.max(0, Math.min(100, lockPart + visPart + trackPart)));
  } else if (t.last_run_score != null) {
    successPct = Math.round(Number(t.last_run_score));
  }

  if (el.analyticsPill) el.analyticsPill.textContent = successPct !== null ? `${successPct}%` : "--";
  if (el.anSuccess) el.anSuccess.textContent = successPct !== null ? `${successPct}%` : "--%";

  if (s && s.total_frames > 0) {
    if (el.modalVerdictBadge) {
      el.modalVerdictBadge.textContent = s.passed ? "PASS" : "CHECK";
      el.modalVerdictBadge.className = s.passed ? "badge badge-sage" : "badge badge-warn";
    }
    el.anLock.textContent = `${Number(s.lane_lock_pct).toFixed(1)}%`;
    el.anVision.textContent = `${Number(s.mean_vision_ms).toFixed(1)} / ${Number(s.p95_vision_ms ?? s.mean_vision_ms).toFixed(1)} ms`;
    el.anFrames.textContent = `${s.total_frames} (${s.sync_verified ? "1:1 OK" : "SYNC"})`;
    el.anLaps.textContent = `${s.completed_laps} / ${s.curb_violation_frames ?? 0}`;
  }
  if (el.anBest) {
    el.anBest.textContent = t.best_run_score != null ? `${Number(t.best_run_score).toFixed(1)}% (${t.runs_optimized} runs)` : "--";
  }

  const recent = Array.isArray(t.recent_runs) ? t.recent_runs : [];
  renderLearningCurve(recent);
  if (el.anHistoryTable && el.anHistoryBody && el.anHistoryEmpty) {
    const hasRows = recent.length > 0;
    el.anHistoryTable.classList.toggle("hidden", !hasRows);
    el.anHistoryEmpty.classList.toggle("hidden", hasRows);
    if (hasRows) {
      el.anHistoryBody.innerHTML = recent
        .slice()
        .reverse()
        .map(
          (r) =>
            `<tr><td>#${r.run}</td><td><strong>${Number(r.score).toFixed(1)}%</strong></td><td>${Number(r.lock_pct).toFixed(0)}%</td><td>${Number(r.mean_lat_err).toFixed(2)}</td><td>${Number(r.curb_violations ?? 0)}</td><td>${r.note || ""}</td></tr>`,
        )
        .join("");
    }
  }
}

// Modal controls
el.btnOpenAnalytics.addEventListener("click", () => el.analyticsModal.classList.remove("hidden"));
el.btnCloseAnalytics.addEventListener("click", () => el.analyticsModal.classList.add("hidden"));
el.analyticsModal.addEventListener("click", (e) => {
  if (e.target === el.analyticsModal) el.analyticsModal.classList.add("hidden");
});

// Topbar actions
el.btnStartPause.addEventListener("click", () => {
  if (!state.running && state.driveMode === "manual" && state.manualThrottleTarget === 0) setManualThrottlePct(25);
  postJson(state.running ? "/api/pause" : "/api/start");
});
el.btnReset.addEventListener("click", () => postJson("/api/reset"));
el.btnEstop.addEventListener("click", () => postJson("/api/estop", { active: !state.emergencyStopped }));
if (el.btnMarkLap) el.btnMarkLap.addEventListener("click", () => postJson("/api/lap"));
document.getElementById("btn-tuner-reset").addEventListener("click", () => postJson("/api/tuner/reset"));

el.modeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    postJson("/api/mode", { mode: btn.dataset.mode, layout: el.selectLayout.value, video_name: el.selectVideo.value || null });
  });
});

el.driveBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    await postJson("/api/drive-mode", { drive_mode: btn.dataset.drive });
  });
});

el.selectLayout.addEventListener("change", () => postJson("/api/params", { layout: el.selectLayout.value }));
el.selectTheme.addEventListener("change", () => postJson("/api/params", { surface_theme: el.selectTheme.value }));
el.toggleStress.addEventListener("change", () => postJson("/api/params", { real_car_stress: el.toggleStress.checked }));
el.toggleBevPip.addEventListener("change", () => postJson("/api/params", { show_bev_pip: el.toggleBevPip.checked }));
el.btnLoadVideo.addEventListener("click", () => postJson("/api/mode", { mode: "video", video_name: el.selectVideo.value || null }));
el.selectVideo.addEventListener("change", () => postJson("/api/params", { video_name: el.selectVideo.value }));

// Per-field debounced parameter patch (NEVER clobbers unrelated calibration fields!)
let pendingPatch = {};
let paramTimer = null;
let calBadgeTimer = null;
function flashSavedBadge() {
  if (el.badgeCalSaved) {
    el.badgeCalSaved.classList.remove("hidden");
    clearTimeout(calBadgeTimer);
    calBadgeTimer = setTimeout(() => el.badgeCalSaved.classList.add("hidden"), 1500);
  }
}

function sendParamPatch(patch, isCal = false) {
  Object.assign(pendingPatch, patch);
  clearTimeout(paramTimer);
  paramTimer = setTimeout(async () => {
    const payload = { ...pendingPatch };
    pendingPatch = {};
    await postJson("/api/params", payload);
    if (isCal) flashSavedBadge();
  }, 60);
}

el.sliderSpeed.addEventListener("input", () => {
  el.labelSpeed.textContent = `${el.sliderSpeed.value}%`;
  sendParamPatch({ max_speed_cap_pct: Number(el.sliderSpeed.value) }, false);
});
el.sliderSteer.addEventListener("input", () => {
  el.labelSteer.textContent = `${Number(el.sliderSteer.value).toFixed(2)}x`;
  sendParamPatch({ steering_gain: Number(el.sliderSteer.value) }, false);
});
el.sliderTrim.addEventListener("input", () => {
  const v = Number(el.sliderTrim.value);
  el.labelTrim.textContent = `${v > 0 ? "+" : ""}${v.toFixed(1)}%`;
  sendParamPatch({ steering_trim_pct: v }, true);
});
el.sliderCamOffset.addEventListener("input", () => {
  const v = Number(el.sliderCamOffset.value);
  el.labelCamOffset.textContent = `${v > 0 ? "+" : ""}${v.toFixed(0)} px`;
  sendParamPatch({ camera_center_offset_px: v }, true);
});
el.sliderSpeedScale.addEventListener("input", () => {
  const v = Number(el.sliderSpeedScale.value);
  el.labelSpeedScale.textContent = `${v.toFixed(2)}x`;
  sendParamPatch({ speed_scale: v }, true);
});
el.sliderKick.addEventListener("input", () => {
  el.labelKick.textContent = `${el.sliderKick.value}%`;
  sendParamPatch({ breakaway_kick_pct: Number(el.sliderKick.value) }, true);
});
el.sliderLatency.addEventListener("input", () => {
  el.labelLatency.textContent = `${el.sliderLatency.value} ms`;
  sendParamPatch({ live_transport_latency_s: Number(el.sliderLatency.value) / 1000.0 }, true);
});
document.getElementById("btn-auto-trim").addEventListener("click", async () => {
  const res = await postJson("/api/auto_trim");
  if (res) flashSavedBadge();
});

// Manual Drive + S13b Safety: automatic stop on window blur/focus loss!
let holdSteerDir = 0;
const CRUISE_IDLE_PCT = 25;

function updateWheelVisual() {
  const deg = state.manualWheelNorm * 115;
  el.wheelRing.style.transform = `rotate(${deg.toFixed(1)}deg)`;
  const pct = 50 + state.manualWheelNorm * 50;
  const dir = pct >= 52 ? "RIGHT" : pct <= 48 ? "LEFT" : "STRAIGHT";
  el.labelManualWheel.textContent = `${pct.toFixed(0)}% ${dir}`;
}

function setManualThrottlePct(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  el.labelManualThrottle.textContent = `${clamped}%`;
  state.manualThrottleTarget = clamped / 100.0;
  el.gearBtns.forEach((btn) => btn.classList.toggle("active", Number(btn.dataset.gear) === clamped));
  if (clamped > 0) ensureManualRunning();
}

function ensureManualRunning() {
  if (state.driveMode === "manual" && !state.running && !state.emergencyStopped) {
    state.running = true;
    postJson("/api/start");
  }
}

function sendManualInput() {
  if (state.driveMode !== "manual") return;
  if (telemetryWs && telemetryWs.readyState === WebSocket.OPEN) {
    telemetryWs.send(JSON.stringify({ type: "manual", wheel_norm: state.manualWheelNorm, throttle_norm: state.manualThrottleNorm }));
    return;
  }
  fetch("/api/manual", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ wheel_norm: state.manualWheelNorm, throttle_norm: state.manualThrottleNorm }),
  }).catch(() => {});
}

// Auto-stop manual drive immediately when browser tab/window loses focus (S13b safety rule!)
window.addEventListener("blur", () => {
  state.keysDown.clear();
  holdSteerDir = 0;
  state.wheelDragging = false;
  if (state.driveMode === "manual" && state.running) {
    setManualThrottlePct(0);
    state.manualThrottleNorm = 0;
    state.manualWheelNorm = 0;
    updateWheelVisual();
    sendManualInput();
  }
});

let dragStartX = 0, dragBaseWheel = 0;
el.touchWheel.addEventListener("pointerdown", (e) => {
  state.wheelDragging = true;
  dragStartX = e.clientX;
  dragBaseWheel = state.manualWheelNorm;
  el.touchWheel.setPointerCapture(e.pointerId);
});
el.touchWheel.addEventListener("pointermove", (e) => {
  if (!state.wheelDragging) return;
  state.manualWheelNorm = Math.max(-1, Math.min(1, dragBaseWheel + (e.clientX - dragStartX) / 85));
  updateWheelVisual();
  sendManualInput();
});
const releaseWheel = () => { state.wheelDragging = false; };
el.touchWheel.addEventListener("pointerup", releaseWheel);
el.touchWheel.addEventListener("pointercancel", releaseWheel);

el.gearBtns.forEach((btn) => btn.addEventListener("click", () => { setManualThrottlePct(Number(btn.dataset.gear)); sendManualInput(); }));
el.btnManualStop.addEventListener("click", () => { setManualThrottlePct(0); state.manualThrottleNorm = 0; sendManualInput(); });

el.btnSteerLeft.addEventListener("pointerdown", (e) => { e.preventDefault(); holdSteerDir = -1; });
el.btnSteerRight.addEventListener("pointerdown", (e) => { e.preventDefault(); holdSteerDir = 1; });
["pointerup", "pointerleave", "pointercancel"].forEach((ev) => {
  el.btnSteerLeft.addEventListener(ev, () => { holdSteerDir = 0; });
  el.btnSteerRight.addEventListener(ev, () => { holdSteerDir = 0; });
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && document.activeElement?.tagName !== "INPUT") {
    e.preventDefault();
    setManualThrottlePct(0);
    postJson("/api/estop", { active: !state.emergencyStopped });
    return;
  }
  if (state.driveMode !== "manual") return;
  const k = e.key.toLowerCase();
  if (k === "1") { e.preventDefault(); setManualThrottlePct(25); return; }
  if (k === "2") { e.preventDefault(); setManualThrottlePct(45); return; }
  if (k === "3") { e.preventDefault(); setManualThrottlePct(70); return; }
  if (["w", "s", "a", "d", "arrowup", "arrowdown", "arrowleft", "arrowright"].includes(k)) {
    e.preventDefault();
    state.keysDown.add(k);
    if (k === "w" || k === "arrowup") ensureManualRunning();
  }
});
window.addEventListener("keyup", (e) => {
  const k = e.key.toLowerCase();
  state.keysDown.delete(k);
  if ((k === "w" || k === "arrowup") && state.driveMode === "manual" && state.running && state.manualThrottleTarget > CRUISE_IDLE_PCT / 100.0) {
    setManualThrottlePct(CRUISE_IDLE_PCT);
  }
});

setInterval(() => {
  if (state.driveMode !== "manual") return;
  const left = state.keysDown.has("a") || state.keysDown.has("arrowleft") || holdSteerDir < 0;
  const right = state.keysDown.has("d") || state.keysDown.has("arrowright") || holdSteerDir > 0;
  const fwd = state.keysDown.has("w") || state.keysDown.has("arrowup");
  const brake = state.keysDown.has("s") || state.keysDown.has("arrowdown");

  if (left && !right) state.manualWheelNorm = Math.max(-1, state.manualWheelNorm - 0.28);
  else if (right && !left) state.manualWheelNorm = Math.min(1, state.manualWheelNorm + 0.28);
  else if (!state.wheelDragging) {
    state.manualWheelNorm *= 0.62;
    if (Math.abs(state.manualWheelNorm) < 0.015) state.manualWheelNorm = 0;
  }

  if (fwd) {
    state.manualThrottleTarget = Math.min(1, state.manualThrottleTarget + 0.03);
    el.labelManualThrottle.textContent = `${Math.round(state.manualThrottleTarget * 100)}%`;
  } else if (brake) {
    setManualThrottlePct(0);
  }

  const maxStep = 1.2 * 0.025;
  const diff = state.manualThrottleTarget - state.manualThrottleNorm;
  if (diff > 0) state.manualThrottleNorm = Math.min(state.manualThrottleTarget, state.manualThrottleNorm + maxStep);
  else if (diff < 0) state.manualThrottleNorm = Math.max(state.manualThrottleTarget, state.manualThrottleNorm - maxStep);

  updateWheelVisual();
  sendManualInput();
}, 25);

// Zero-buffer binary WebSocket video canvas renderer (1-frame-max, drop-stale!)
function connectVideoStream() {
  if (!el.overlayCanvas) return;
  const ctx = el.overlayCanvas.getContext("2d");
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/video`);
  ws.binaryType = "blob";

  let rendering = false;
  let pendingBlob = null;

  async function renderBlob(blob) {
    rendering = true;
    try {
      const bitmap = await createImageBitmap(blob);
      if (el.overlayCanvas.width !== bitmap.width || el.overlayCanvas.height !== bitmap.height) {
        el.overlayCanvas.width = bitmap.width;
        el.overlayCanvas.height = bitmap.height;
      }
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
    } catch (_) {
    } finally {
      rendering = false;
      if (pendingBlob) {
        const next = pendingBlob;
        pendingBlob = null;
        renderBlob(next);
      }
    }
  }

  ws.onmessage = (evt) => {
    if (!(evt.data instanceof Blob)) return;
    if (rendering) pendingBlob = evt.data;
    else renderBlob(evt.data);
  };
  ws.onclose = () => setTimeout(connectVideoStream, 1000);
}

function connectTelemetry() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
  telemetryWs = ws;
  ws.onmessage = (evt) => {
    try { applyStatus(JSON.parse(evt.data)); } catch (_) {}
  };
  ws.onclose = () => {
    if (telemetryWs === ws) telemetryWs = null;
    setTimeout(connectTelemetry, 1000);
  };
}

fetch("/api/status").then((r) => r.json()).then(applyStatus).catch(() => {});
connectVideoStream();
connectTelemetry();
