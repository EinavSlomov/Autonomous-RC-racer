// Warm Daylight Racing Studio — Frontend Controller (Autonomous + Manual + 1-Scan QR)

const state = {
  running: false,
  emergencyStopped: false,
  mode: "simulator",
  driveMode: "autonomous",
  videosLoaded: false,
  manualWheelNorm: 0.0,
  manualThrottleNorm: 0.0,
  manualThrottleTarget: 0.0,
  keyAccelerating: false,
  wheelDragging: false,
  gyroEnabled: false,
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
  labelSpeed: document.getElementById("label-speed"),
  labelSteer: document.getElementById("label-steer"),
  labelExpo: document.getElementById("label-expo"),
  valWheel: document.getElementById("val-wheel"),
  valSpeed: document.getElementById("val-speed"),
  valConf: document.getElementById("val-conf"),
  valLap: document.getElementById("val-lap"),
  valFps: document.getElementById("val-fps"),
  steerNeedle: document.getElementById("steer-needle"),
  tunerSummary: document.getElementById("tuner-summary"),
  manualPanel: document.getElementById("manual-panel"),
  touchWheel: document.getElementById("touch-wheel"),
  wheelRing: document.querySelector(".wheel-ring"),
  labelManualWheel: document.getElementById("label-manual-wheel"),
  btnSteerLeft: document.getElementById("btn-steer-left"),
  btnSteerRight: document.getElementById("btn-steer-right"),
  sliderManualThrottle: document.getElementById("slider-manual-throttle"),
  labelManualThrottle: document.getElementById("label-manual-throttle"),
  touchThrottlePad: document.getElementById("touch-throttle-pad"),
  throttlePadFill: document.getElementById("throttle-pad-fill"),
  pedalBtns: document.querySelectorAll(".pedal-btn"),
  btnGyro: document.getElementById("btn-gyro"),
  btnConnectPhone: document.getElementById("btn-connect-phone"),
  btnCloseQr: document.getElementById("btn-close-qr"),
  qrModal: document.getElementById("qr-modal"),
  qrContainer: document.getElementById("qr-container"),
  qrUrlText: document.getElementById("qr-url-text"),
  qrUrlLink: document.getElementById("qr-url-link"),
  btnCopyUrl: document.getElementById("btn-copy-url"),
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

  el.layoutField.classList.toggle("hidden", state.mode !== "simulator");
  el.videoField.classList.toggle("hidden", state.mode !== "video");

  // Hide Manual Drive in Recorded Video mode
  const isVideoMode = state.mode === "video";
  if (el.driveModeSwitcher) el.driveModeSwitcher.classList.toggle("hidden", isVideoMode);
  if (isVideoMode && state.driveMode !== "autonomous") {
    state.driveMode = "autonomous";
  }

  const isManualActive = !isVideoMode && state.driveMode === "manual";
  if (el.pilotSwitcher) el.pilotSwitcher.classList.toggle("hidden", isManualActive);
  el.manualPanel.classList.toggle("hidden", !isManualActive);
  document.body.classList.toggle("manual-active", isManualActive);

  // Collapse AI-only tuning sliders while Manual Drive console is active
  if (el.aiTunerBox) el.aiTunerBox.classList.toggle("hidden", isManualActive);
  if (el.aiSliders) el.aiSliders.classList.toggle("hidden", isManualActive);
  const tuningDrawer = document.getElementById("tuning-drawer");
  if (tuningDrawer && isManualActive) tuningDrawer.open = false;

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
  el.valLap.textContent = String(data.lap_count ?? 0);
  el.valFps.textContent = Number(data.fps ?? 0).toFixed(1);
  el.steerNeedle.style.left = `${Math.max(0, Math.min(100, wheel))}%`;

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

// Sliders (Max Speed Cap, Steering Gain, Steering Expo)
let paramTimer = null;
function sendSliders() {
  clearTimeout(paramTimer);
  paramTimer = setTimeout(() => {
    postJson("/api/params", {
      max_speed_cap_pct: Number(el.sliderSpeed.value),
      steering_gain: Number(el.sliderSteer.value),
      steering_expo: Number(el.sliderExpo.value),
    });
  }, 50);
}

el.sliderSpeed.addEventListener("input", () => {
  el.labelSpeed.textContent = `${el.sliderSpeed.value}%`;
  sendSliders();
});
el.sliderSteer.addEventListener("input", () => {
  el.labelSteer.textContent = `${Number(el.sliderSteer.value).toFixed(2)}x`;
  sendSliders();
});
el.sliderExpo.addEventListener("input", () => {
  el.labelExpo.textContent = `${Number(el.sliderExpo.value).toFixed(2)}`;
  sendSliders();
});

// 1-Scan QR Code Modal
el.btnConnectPhone.addEventListener("click", async () => {
  el.qrModal.classList.remove("hidden");
  el.qrContainer.textContent = "Generating QR code...";
  try {
    const res = await fetch("/api/connect-info");
    if (res.ok) {
      const info = await res.json();
      el.qrContainer.innerHTML = info.qr_svg || "";
      if (el.qrUrlText) el.qrUrlText.value = info.url;
      el.qrUrlLink.href = info.url;
      el.qrUrlLink.textContent = info.url;
    } else {
      el.qrContainer.textContent = "Server returned an error fetching connect info.";
    }
  } catch (_) {
    el.qrContainer.textContent = "Could not load QR code.";
  }
});
el.btnCloseQr.addEventListener("click", () => el.qrModal.classList.add("hidden"));
el.qrModal.addEventListener("click", (evt) => {
  if (evt.target === el.qrModal) el.qrModal.classList.add("hidden");
});
if (el.btnCopyUrl) {
  el.btnCopyUrl.addEventListener("click", async () => {
    const text = el.qrUrlText ? el.qrUrlText.value : el.qrUrlLink.href;
    try {
      await navigator.clipboard.writeText(text);
      el.btnCopyUrl.textContent = "Copied!";
      setTimeout(() => { el.btnCopyUrl.textContent = "Copy Link"; }, 1500);
    } catch (_) {
      if (el.qrUrlText) el.qrUrlText.select();
    }
  });
}

// Manual Drive: Touch Steering Wheel + Tap Buttons + Spring-Back + WASD + Gyro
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

const CRUISE_IDLE_PCT = 22;

function setManualThrottlePct(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  el.sliderManualThrottle.value = String(clamped);
  el.labelManualThrottle.textContent = `${clamped}%`;
  if (el.throttlePadFill) el.throttlePadFill.style.height = `${clamped}%`;
  state.manualThrottleTarget = clamped / 100.0;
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
      el.sliderManualThrottle.value = String(CRUISE_IDLE_PCT);
      el.labelManualThrottle.textContent = `${CRUISE_IDLE_PCT}%`;
      if (el.throttlePadFill) el.throttlePadFill.style.height = `${CRUISE_IDLE_PCT}%`;
    }
    postJson("/api/start");
  }
}

el.sliderManualThrottle.addEventListener("input", () => {
  setManualThrottlePct(Number(el.sliderManualThrottle.value));
});
if (el.touchThrottlePad) {
  let padDragging = false;
  const updateFromPad = (clientY) => {
    const rect = el.touchThrottlePad.getBoundingClientRect();
    const ratio = (rect.bottom - clientY) / Math.max(1, rect.height);
    setManualThrottlePct(ratio * 100);
  };
  el.touchThrottlePad.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    padDragging = true;
    el.touchThrottlePad.setPointerCapture(e.pointerId);
    updateFromPad(e.clientY);
  });
  el.touchThrottlePad.addEventListener("pointermove", (e) => {
    if (!padDragging) return;
    updateFromPad(e.clientY);
  });
  const endPad = () => { padDragging = false; };
  el.touchThrottlePad.addEventListener("pointerup", endPad);
  el.touchThrottlePad.addEventListener("pointercancel", endPad);
}
el.pedalBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    setManualThrottlePct(Number(btn.dataset.throttle));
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
    postJson("/api/estop", { active: !state.emergencyStopped });
    return;
  }
  if (state.driveMode !== "manual") return;
  const k = e.key.toLowerCase();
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

// Optional Phone Tilt / Gyro steering
el.btnGyro.addEventListener("click", async () => {
  if (!state.gyroEnabled && typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
    try {
      const perm = await DeviceOrientationEvent.requestPermission();
      if (perm !== "granted") return;
    } catch (_) {
      return;
    }
  }
  state.gyroEnabled = !state.gyroEnabled;
  el.btnGyro.classList.toggle("active", state.gyroEnabled);
  el.btnGyro.textContent = state.gyroEnabled ? "Phone Tilt: ON" : "Enable Phone Tilt";
});

window.addEventListener("deviceorientation", (e) => {
  if (!state.gyroEnabled || state.driveMode !== "manual" || state.wheelDragging) return;
  const tilt = Number(e.gamma ?? 0); // -90..90 deg
  state.manualWheelNorm = Math.max(-1, Math.min(1, tilt / 35));
  updateWheelVisual();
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
  } else if (!state.wheelDragging && !state.gyroEnabled) {
    // Smooth spring-back toward center
    state.manualWheelNorm *= 0.72;
    if (Math.abs(state.manualWheelNorm) < 0.015) state.manualWheelNorm = 0;
  }

  if (fwd) {
    state.manualThrottleTarget = Math.min(1, state.manualThrottleTarget + 0.02);
    const pct = Math.round(state.manualThrottleTarget * 100);
    el.sliderManualThrottle.value = String(pct);
    el.labelManualThrottle.textContent = `${pct}%`;
    if (el.throttlePadFill) el.throttlePadFill.style.height = `${pct}%`;
  } else if (brake) {
    setManualThrottlePct(0);
  }

  // Smooth time-based throttle ramping (~35%/s accel, ~45%/s decel)
  const dt = 0.04;
  const maxUp = 0.35 * dt;
  const maxDown = 0.45 * dt;
  const diff = state.manualThrottleTarget - state.manualThrottleNorm;
  if (diff > 0) {
    state.manualThrottleNorm = Math.min(state.manualThrottleTarget, state.manualThrottleNorm + maxUp);
  } else if (diff < 0) {
    state.manualThrottleNorm = Math.max(state.manualThrottleTarget, state.manualThrottleNorm - maxDown);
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
