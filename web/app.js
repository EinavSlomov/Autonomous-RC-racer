// Warm Daylight Racing Studio — Frontend Controller

const state = {
  running: false,
  emergencyStopped: false,
  mode: "simulator",
  videosLoaded: false,
};

const el = {
  statusDot: document.getElementById("status-dot"),
  runBadge: document.getElementById("run-badge"),
  btnEstop: document.getElementById("btn-estop"),
  btnStartPause: document.getElementById("btn-start-pause"),
  btnReset: document.getElementById("btn-reset"),
  modeBtns: document.querySelectorAll(".mode-btn"),
  layoutField: document.getElementById("layout-field"),
  videoField: document.getElementById("video-field"),
  selectLayout: document.getElementById("select-layout"),
  selectVideo: document.getElementById("select-video"),
  sliderSpeed: document.getElementById("slider-speed"),
  sliderSteer: document.getElementById("slider-steer"),
  labelSpeed: document.getElementById("label-speed"),
  labelSteer: document.getElementById("label-steer"),
  valWheel: document.getElementById("val-wheel"),
  valSpeed: document.getElementById("val-speed"),
  valConf: document.getElementById("val-conf"),
  valLap: document.getElementById("val-lap"),
  valFps: document.getElementById("val-fps"),
  steerNeedle: document.getElementById("steer-needle"),
  tunerSummary: document.getElementById("tuner-summary"),
};

async function postJson(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.ok) {
    applyStatus(await res.json());
  }
}

function applyStatus(data) {
  state.running = Boolean(data.running);
  state.emergencyStopped = Boolean(data.emergency_stopped);
  state.mode = data.mode || "simulator";

  // Mode buttons & source fields
  el.modeBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === state.mode);
  });
  el.layoutField.classList.toggle("hidden", state.mode !== "simulator");
  el.videoField.classList.toggle("hidden", state.mode !== "video");

  if (data.layout && el.selectLayout.value !== data.layout) {
    el.selectLayout.value = data.layout;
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

  // Run & E-Stop badges
  el.statusDot.classList.toggle("running", state.running && !state.emergencyStopped);
  el.statusDot.classList.toggle("estop", state.emergencyStopped);
  el.btnEstop.classList.toggle("active", state.emergencyStopped);

  if (state.emergencyStopped) {
    el.runBadge.textContent = "E-STOP ACTIVE";
    el.runBadge.className = "badge badge-estop";
    el.btnEstop.textContent = "RELEASE E-STOP";
  } else if (state.running) {
    el.runBadge.textContent = data.recovering ? "RECOVERING" : "RUNNING";
    el.runBadge.className = data.recovering ? "badge badge-idle" : "badge badge-sage";
    el.btnEstop.textContent = "EMERGENCY STOP";
  } else {
    el.runBadge.textContent = "PAUSED";
    el.runBadge.className = "badge badge-idle";
    el.btnEstop.textContent = "EMERGENCY STOP";
  }

  el.btnStartPause.textContent = state.running ? "Pause" : "Start Autonomous";

  // Telemetry metrics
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

// Event listeners
el.btnStartPause.addEventListener("click", () => {
  postJson(state.running ? "/api/pause" : "/api/start");
});

el.btnReset.addEventListener("click", () => postJson("/api/reset"));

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

el.selectLayout.addEventListener("change", () => {
  postJson("/api/params", { layout: el.selectLayout.value });
});

el.selectVideo.addEventListener("change", () => {
  postJson("/api/params", { video_name: el.selectVideo.value });
});

let paramTimer = null;
function sendSliders() {
  clearTimeout(paramTimer);
  paramTimer = setTimeout(() => {
    postJson("/api/params", {
      max_speed_cap_pct: Number(el.sliderSpeed.value),
      steering_gain: Number(el.sliderSteer.value),
    });
  }, 60);
}

el.sliderSpeed.addEventListener("input", () => {
  el.labelSpeed.textContent = `${el.sliderSpeed.value}%`;
  sendSliders();
});

el.sliderSteer.addEventListener("input", () => {
  el.labelSteer.textContent = `${Number(el.sliderSteer.value).toFixed(2)}x`;
  sendSliders();
});

// WebSocket telemetry with automatic polling fallback
function connectTelemetry() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
  ws.onmessage = (evt) => {
    try {
      applyStatus(JSON.parse(evt.data));
    } catch (_) {}
  };
  ws.onclose = () => {
    setTimeout(connectTelemetry, 1500);
  };
}

fetch("/api/status")
  .then((r) => r.json())
  .then(applyStatus)
  .catch(() => {});
connectTelemetry();
