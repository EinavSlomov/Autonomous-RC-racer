// Warm Daylight Racing Studio — Frontend Controller (Autonomous + Manual)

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
  runBadge: document.getElementById("run-badge"),
  btnEstop: document.getElementById("btn-estop"),
  btnStartPause: document.getElementById("btn-start-pause"),
  btnReset: document.getElementById("btn-reset"),
  modeBtns: document.querySelectorAll(".mode-btn"),
  driveModeSwitcher: document.getElementById("drive-mode-switcher"),
  driveBtns: document.querySelectorAll(".drive-btn"),
  pilotSwitcher: document.getElementById("pilot-switcher"),
  pilotBtns: document.querySelectorAll(".pilot-btn"),
  layoutField: document.getElementById("layout-field"),
  videoField: document.getElementById("video-field"),
  btnLoadVideo: document.getElementById("btn-load-video"),
  selectLayout: document.getElementById("select-layout"),
  selectVideo: document.getElementById("select-video"),
  selectPilot: document.getElementById("select-pilot"),
  aiTunerBox: document.getElementById("ai-tuner-box"),
  aiSliders: document.getElementById("ai-sliders"),
  runSummaryBanner: document.getElementById("run-summary-banner"),
  summaryVerdictBadge: document.getElementById("summary-verdict-badge"),
  summaryMetricsText: document.getElementById("summary-metrics-text"),
  sliderSpeed: document.getElementById("slider-speed"),
  sliderSteer: document.getElementById("slider-steer"),
  sliderExpo: document.getElementById("slider-expo"),
  sliderTrim: document.getElementById("slider-trim"),
  sliderSpeedScale: document.getElementById("slider-speed-scale"),
  labelSpeed: document.getElementById("label-speed"),
  labelSteer: document.getElementById("label-steer"),
  labelExpo: document.getElementById("label-expo"),
  labelTrim: document.getElementById("label-trim"),
  labelSpeedScale: document.getElementById("label-speed-scale"),
  badgeCalSaved: document.getElementById("badge-cal-saved"),
  valWheel: document.getElementById("val-wheel"),
  valSpeed: document.getElementById("val-speed"),
  valConf: document.getElementById("val-conf"),
  valErr: document.getElementById("val-err"),
  valMs: document.getElementById("val-ms"),
  valLap: document.getElementById("val-lap"),
  valFps: document.getElementById("val-fps"),
  valProgress: document.getElementById("val-progress"),
  minimapCard: document.getElementById("minimap-card"),
  steerNeedle: document.getElementById("steer-needle"),
  tunerSummary: document.getElementById("tuner-summary"),
  manualPanel: document.getElementById("manual-panel"),
  touchWheel: document.getElementById("touch-wheel"),
  wheelRing: document.querySelector(".wheel-ring"),
  labelManualWheel: document.getElementById("label-manual-wheel"),
  btnSteerLeft: document.getElementById("btn-steer-left"),
  btnSteerRight: document.getElementById("btn-steer-right"),
  labelManualThrottle: document.getElementById("label-manual-throttle"),
  gearBtns: document.querySelectorAll(".gear-btn"),
};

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

function applyStatus(data) {
  state.running = Boolean(data.running);
  state.emergencyStopped = Boolean(data.emergency_stopped);
  state.mode = data.mode || "simulator";
  state.driveMode = data.drive_mode || "autonomous";

  el.modeBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === state.mode);
  });
  el.driveBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.drive === state.driveMode);
  });

  if (el.layoutField) el.layoutField.classList.toggle("hidden", state.mode !== "simulator");
  if (el.minimapCard) el.minimapCard.classList.toggle("hidden", state.mode !== "simulator");

  // Hide Manual Drive in Recorded Video mode
  const isVideoMode = state.mode === "video";
  if (el.driveModeSwitcher) el.driveModeSwitcher.classList.toggle("hidden", isVideoMode);
  if (isVideoMode && state.driveMode !== "autonomous") {
    state.driveMode = "autonomous";
  }

  const isManualActive = !isVideoMode && state.driveMode === "manual";
  if (el.pilotSwitcher) el.pilotSwitcher.classList.toggle("hidden", isManualActive || state.mode === "live");
  el.manualPanel.classList.toggle("hidden", !isManualActive);
  document.body.classList.toggle("manual-active", isManualActive);

  // Collapse AI-only tuning sliders while Manual Drive console is active (keep drawer openable for ZIP logs!)
  if (el.aiTunerBox) el.aiTunerBox.classList.toggle("hidden", isManualActive);
  if (el.aiSliders) el.aiSliders.classList.toggle("hidden", isManualActive);

  // Show Run Summary Banner when paused after recording frames
  if (el.runSummaryBanner) {
    const showSummary = !state.running && data.run_summary && data.run_summary.total_frames > 0;
    el.runSummaryBanner.classList.toggle("hidden", !showSummary);
    if (showSummary) {
      const s = data.run_summary;
      el.summaryVerdictBadge.textContent = s.passed ? "PASS" : "CHECK";
      el.summaryVerdictBadge.className = s.passed ? "badge badge-sage" : "badge badge-idle";
      el.summaryMetricsText.innerHTML =
        `<strong>${s.total_frames}</strong> frames &middot; Vision <strong>${s.mean_vision_ms.toFixed(2)} ms</strong> &middot; Lane Lock <strong>${s.lane_lock_pct.toFixed(1)}%</strong> &middot; Laps <strong>${s.completed_laps}</strong> &middot; Off-Track <strong>${s.off_track_frames}</strong>`;
    }
  }

  if (data.layout && el.selectLayout.value !== data.layout) {
    el.selectLayout.value = data.layout;
  }
  if (data.pilot_mode) {
    if (el.selectPilot && el.selectPilot.value !== data.pilot_mode) {
      el.selectPilot.value = data.pilot_mode;
    }
    el.pilotBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.pilot === data.pilot_mode);
    });
  }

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

  el.statusDot.classList.toggle("running", state.running && !state.emergencyStopped);
  el.statusDot.classList.toggle("estop", state.emergencyStopped);
  el.btnEstop.classList.toggle("active", state.emergencyStopped);

  if (state.emergencyStopped) {
    el.runBadge.textContent = "E-STOP ACTIVE";
    el.runBadge.className = "badge badge-estop";
    el.btnEstop.textContent = "RELEASE E-STOP";
    state.manualThrottleTarget = 0.0;
    state.manualThrottleNorm = 0.0;
  } else if (state.running) {
    if (state.driveMode === "manual") {
      el.runBadge.textContent = "MANUAL DRIVE";
      el.runBadge.className = "badge badge-sage";
    } else {
      el.runBadge.textContent = data.recovering ? "RECOVERING" : "RUNNING AI";
      el.runBadge.className = data.recovering ? "badge badge-idle" : "badge badge-sage";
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

  const wheel = Number(data.wheel_pct ?? 50);
  const speed = Number(data.speed_pct ?? 0);
  el.valWheel.textContent = `${wheel.toFixed(1)}%`;
  el.valSpeed.textContent = `${speed.toFixed(1)}%`;
  el.valConf.textContent = Number(data.confidence ?? 0).toFixed(2);
  if (el.valErr) el.valErr.textContent = Number(data.lateral_error ?? 0).toFixed(2);
  if (el.valMs) el.valMs.textContent = `${Number(data.process_time_ms ?? 0).toFixed(1)} ms`;
  if (el.valProgress) el.valProgress.textContent = `${Math.round(Number(data.lap_progress ?? 0) * 100)}% Lap`;
  el.valLap.textContent = String(data.lap_count ?? 0);
  el.valFps.textContent = Number(data.fps ?? 0).toFixed(1);
  el.steerNeedle.style.left = `${Math.max(0, Math.min(100, wheel))}%`;

  if (data.steering_trim_pct !== undefined && el.sliderTrim && document.activeElement !== el.sliderTrim) {
    const tVal = Number(data.steering_trim_pct);
    el.sliderTrim.value = String(Math.round(tVal));
    el.labelTrim.textContent = `${tVal > 0 ? "+" : ""}${Math.round(tVal)}%`;
  }
  if (data.max_speed_cap_pct !== undefined && el.sliderSpeed && document.activeElement !== el.sliderSpeed) {
    const spVal = Math.max(20, Math.min(45, Math.round(Number(data.max_speed_cap_pct))));
    el.sliderSpeed.value = String(spVal);
    el.labelSpeed.textContent = `${spVal}%`;
  }
  if (data.steering_gain !== undefined && el.sliderSteer && document.activeElement !== el.sliderSteer) {
    const stVal = Number(data.steering_gain);
    el.sliderSteer.value = String(stVal);
    el.labelSteer.textContent = `${stVal.toFixed(2)}x`;
  }

  if (data.tuner) {
    const sp = Number(data.tuner.current_speed_multiplier ?? 1).toFixed(2);
    const la = Number(data.tuner.current_lookahead_offset_m ?? 0).toFixed(2);
    const sign = Number(la) >= 0 ? "+" : "";
    el.tunerSummary.innerHTML =
      `Adaptive Multiplier: <strong>${sp}x</strong> &middot; Lookahead: <strong>${sign}${la} m</strong> &middot; Laps Tuned: <strong>${data.tuner.total_laps_tuned ?? 0}</strong>`;
  }
}

// Top bar & control actions
el.btnStartPause.addEventListener("click", () => {
  if (!state.running && state.driveMode === "manual" && state.manualThrottleTarget === 0) {
    setManualThrottlePct(22);
  }
  postJson(state.running ? "/api/pause" : "/api/start");
});
el.btnReset.addEventListener("click", () => postJson("/api/reset"));
const btnTunerReset = document.getElementById("btn-tuner-reset");
if (btnTunerReset) {
  btnTunerReset.addEventListener("click", () => postJson("/api/tuner/reset"));
}
el.btnEstop.addEventListener("click", () => {
  postJson("/api/estop", { active: !state.emergencyStopped });
});

el.modeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    postJson("/api/mode", {
      mode: btn.dataset.mode,
      layout: el.selectLayout.value,
      video_name: el.selectVideo.value || null,
    });
  });
});

el.driveBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const targetDrive = btn.dataset.drive;
    state.driveMode = targetDrive;
    el.driveBtns.forEach((b) => b.classList.toggle("active", b.dataset.drive === targetDrive));
    el.manualPanel.classList.toggle("hidden", targetDrive !== "manual");
    document.body.classList.toggle("manual-active", targetDrive === "manual");
    await postJson("/api/drive-mode", { drive_mode: targetDrive });
  });
});

el.selectLayout.addEventListener("change", () => {
  postJson("/api/params", { layout: el.selectLayout.value });
});
if (el.btnLoadVideo) {
  el.btnLoadVideo.addEventListener("click", () => {
    postJson("/api/mode", {
      mode: "video",
      video_name: el.selectVideo.value || null,
    });
  });
}
el.selectVideo.addEventListener("change", () => {
  postJson("/api/params", { video_name: el.selectVideo.value });
});
if (el.selectPilot) {
  el.selectPilot.addEventListener("change", () => {
    postJson("/api/params", { pilot_mode: el.selectPilot.value });
  });
}
el.pilotBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    postJson("/api/params", { pilot_mode: btn.dataset.pilot });
  });
});

// Sliders (AI Cruise Speed, Turn Sharpness, Straight Alignment Trim)
let paramTimer = null;
let calBadgeTimer = null;
function flashSavedBadge() {
  if (el.badgeCalSaved) {
    el.badgeCalSaved.classList.remove("hidden");
    clearTimeout(calBadgeTimer);
    calBadgeTimer = setTimeout(() => {
      el.badgeCalSaved.classList.add("hidden");
    }, 1500);
  }
}

function sendSliders() {
  clearTimeout(paramTimer);
  paramTimer = setTimeout(async () => {
    await postJson("/api/params", {
      max_speed_cap_pct: Number(el.sliderSpeed.value),
      steering_gain: Number(el.sliderSteer.value),
      steering_trim_pct: Number(el.sliderTrim.value),
    });
    flashSavedBadge();
  }, 60);
}

if (el.sliderSpeed) {
  el.sliderSpeed.addEventListener("input", () => {
    el.labelSpeed.textContent = `${el.sliderSpeed.value}%`;
    sendSliders();
  });
}
if (el.sliderSteer) {
  el.sliderSteer.addEventListener("input", () => {
    el.labelSteer.textContent = `${Number(el.sliderSteer.value).toFixed(2)}x`;
    sendSliders();
  });
}
if (el.sliderTrim) {
  el.sliderTrim.addEventListener("input", () => {
    const v = Number(el.sliderTrim.value);
    el.labelTrim.textContent = `${v > 0 ? "+" : ""}${v.toFixed(0)}%`;
    sendSliders();
  });
}
const btnAutoTrim = document.getElementById("btn-auto-trim");
if (btnAutoTrim) {
  btnAutoTrim.addEventListener("click", async () => {
    const res = await postJson("/api/auto_trim");
    if (res) flashSavedBadge();
  });
}

// Manual Drive: Touch Steering Wheel + Tap Buttons + Spring-Back + WASD/123
let holdSteerDir = 0;

function updateWheelVisual() {
  const deg = state.manualWheelNorm * 115;
  el.wheelRing.style.transform = `rotate(${deg.toFixed(1)}deg)`;
  if (el.labelManualWheel) {
    const pct = 50 + state.manualWheelNorm * 50;
    const dir = pct >= 52 ? "RIGHT" : pct <= 48 ? "LEFT" : "STRAIGHT";
    el.labelManualWheel.textContent = `${pct.toFixed(0)}% ${dir}`;
  }
}

const CRUISE_IDLE_PCT = 25;

function setManualThrottlePct(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  el.labelManualThrottle.textContent = `${clamped}%`;
  state.manualThrottleTarget = clamped / 100.0;
  el.gearBtns.forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.gear) === clamped);
  });
  if (clamped > 0) ensureManualRunning();
}

function sendManualInput() {
  if (state.driveMode !== "manual") return;
  fetch("/api/manual", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      wheel_norm: state.manualWheelNorm,
      throttle_norm: state.manualThrottleNorm,
    }),
  }).catch(() => {});
}

let dragStartX = 0;
let dragBaseWheel = 0;
el.touchWheel.addEventListener("pointerdown", (e) => {
  state.wheelDragging = true;
  dragStartX = e.clientX;
  dragBaseWheel = state.manualWheelNorm;
  el.touchWheel.setPointerCapture(e.pointerId);
});
el.touchWheel.addEventListener("pointermove", (e) => {
  if (!state.wheelDragging) return;
  const dx = e.clientX - dragStartX;
  state.manualWheelNorm = Math.max(-1, Math.min(1, dragBaseWheel + dx / 85));
  updateWheelVisual();
});
const releaseWheel = () => {
  state.wheelDragging = false;
};
el.touchWheel.addEventListener("pointerup", releaseWheel);
el.touchWheel.addEventListener("pointercancel", releaseWheel);

function ensureManualRunning() {
  if (state.driveMode === "manual" && !state.running && !state.emergencyStopped) {
    state.running = true;
    if (state.manualThrottleTarget === 0) {
      state.manualThrottleTarget = CRUISE_IDLE_PCT / 100.0;
      el.labelManualThrottle.textContent = `${CRUISE_IDLE_PCT}%`;
      el.gearBtns.forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.gear) === CRUISE_IDLE_PCT);
      });
    }
    postJson("/api/start");
  }
}

el.gearBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    setManualThrottlePct(Number(btn.dataset.gear));
  });
});

if (el.btnSteerLeft) {
  el.btnSteerLeft.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    holdSteerDir = -1;
  });
  const clearSteer = () => { holdSteerDir = 0; };
  el.btnSteerLeft.addEventListener("pointerup", clearSteer);
  el.btnSteerLeft.addEventListener("pointerleave", clearSteer);
  el.btnSteerLeft.addEventListener("pointercancel", clearSteer);
}
if (el.btnSteerRight) {
  el.btnSteerRight.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    holdSteerDir = 1;
  });
  const clearSteer = () => { holdSteerDir = 0; };
  el.btnSteerRight.addEventListener("pointerup", clearSteer);
  el.btnSteerRight.addEventListener("pointerleave", clearSteer);
  el.btnSteerRight.addEventListener("pointercancel", clearSteer);
}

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
  if ((k === "w" || k === "arrowup") && state.driveMode === "manual" && state.running) {
    // Settle smoothly to Cruise Idle (22%) instead of dropping to 0%
    if (state.manualThrottleTarget > CRUISE_IDLE_PCT / 100.0) {
      setManualThrottlePct(CRUISE_IDLE_PCT);
    }
  }
});

// Smooth 25Hz manual input loop + spring-back auto-centering
setInterval(() => {
  if (state.driveMode !== "manual") return;

  const left = state.keysDown.has("a") || state.keysDown.has("arrowleft") || holdSteerDir < 0;
  const right = state.keysDown.has("d") || state.keysDown.has("arrowright") || holdSteerDir > 0;
  const fwd = state.keysDown.has("w") || state.keysDown.has("arrowup");
  const brake = state.keysDown.has("s") || state.keysDown.has("arrowdown");

  if (left && !right) {
    state.manualWheelNorm = Math.max(-1, state.manualWheelNorm - 0.14);
  } else if (right && !left) {
    state.manualWheelNorm = Math.min(1, state.manualWheelNorm + 0.14);
  } else if (!state.wheelDragging) {
    // Smooth spring-back toward center
    state.manualWheelNorm *= 0.72;
    if (Math.abs(state.manualWheelNorm) < 0.015) state.manualWheelNorm = 0;
  }

  if (fwd) {
    state.manualThrottleTarget = Math.min(1, state.manualThrottleTarget + 0.02);
    const pct = Math.round(state.manualThrottleTarget * 100);
    el.labelManualThrottle.textContent = `${pct}%`;
  } else if (brake) {
    setManualThrottlePct(0);
  }

  // Smooth time-based throttle ramping (~40%/s between gears)
  const dt = 0.04;
  const maxStep = 0.40 * dt;
  const diff = state.manualThrottleTarget - state.manualThrottleNorm;
  if (diff > 0) {
    state.manualThrottleNorm = Math.min(state.manualThrottleTarget, state.manualThrottleNorm + maxStep);
  } else if (diff < 0) {
    state.manualThrottleNorm = Math.max(state.manualThrottleTarget, state.manualThrottleNorm - maxStep);
  }

  updateWheelVisual();
  sendManualInput();
}, 40);

// WebSocket telemetry
function connectTelemetry() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
  ws.onmessage = (evt) => {
    try {
      applyStatus(JSON.parse(evt.data));
    } catch (_) {}
  };
  ws.onclose = () => setTimeout(connectTelemetry, 1500);
}

fetch("/api/status").then((r) => r.json()).then(applyStatus).catch(() => {});
connectTelemetry();
