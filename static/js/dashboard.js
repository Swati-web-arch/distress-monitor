/**
 * Distress Monitor — Dashboard Logic
 * Polls facial expression, movement features, voice analyzer telemetry, and dataset recording state.
 */
document.addEventListener("DOMContentLoaded", () => {
  const hudClock = document.getElementById("hud-clock");
  const dotFaceStatus = document.getElementById("dot-face-status");
  const valFaceStatus = document.getElementById("val-face-status");
  const dotMicStatus = document.getElementById("dot-mic-status");
  const valMicStatus = document.getElementById("val-mic-status");
  const dotRecStatus = document.getElementById("dot-rec-status");
  const valRecStatus = document.getElementById("val-rec-status");

  // Vision & expression readouts
  const hudGazeText = document.getElementById("hud-gaze-text");
  const hudBlinkRate = document.getElementById("hud-blink-rate");
  const valTempleMotion = document.getElementById("val-temple-motion");
  const valTempleLR = document.getElementById("val-temple-lr");
  const valBrowFurrow = document.getElementById("val-brow-furrow");
  const valMouthWidth = document.getElementById("val-mouth-width");
  const valMouthAsym = document.getElementById("val-mouth-asym");
  const valEyeState = document.getElementById("val-eye-state");
  const valEyeDur = document.getElementById("val-eye-dur");
  const valHeadTilt = document.getElementById("val-head-tilt");
  const valBodyState = document.getElementById("val-body-state");
  const valBodySub = document.getElementById("val-body-sub");
  const gestureChips = document.querySelectorAll(".gesture-chip");
  const valGestureActive = document.getElementById("val-gesture-active");

  // Sensor warning banner ("Can't see / Can't hear")
  const sensorWarningBanner = document.getElementById("sensor-warning-banner");
  const sensorWarningText = document.getElementById("sensor-warning-text");

  // Voice analyzer readouts & controls
  const btnToggleMic = document.getElementById("btn-toggle-mic");
  const btnUploadAudio = document.getElementById("btn-upload-audio");
  const inputAudioFile = document.getElementById("input-audio-file");
  const voiceStatusStrip = document.getElementById("voice-status-strip");
  const voiceStatusText = document.getElementById("voice-status-text");
  const voiceCanvas = document.getElementById("voiceCanvas");
  const voiceCtx = voiceCanvas.getContext("2d");
  const voiceLevelTag = document.getElementById("voice-level-tag");
  const valVoiceLoudness = document.getElementById("val-voice-loudness");
  const valVoiceDbfs = document.getElementById("val-voice-dbfs");
  const valVoicePitch = document.getElementById("val-voice-pitch");
  const valVoicePitchSub = document.getElementById("val-voice-pitch-sub");
  const valVoiceFreq = document.getElementById("val-voice-freq");
  const valVoiceFreqSub = document.getElementById("val-voice-freq-sub");
  const valVoiceCadence = document.getElementById("val-voice-cadence");
  const valVoicePatternSub = document.getElementById("val-voice-pattern-sub");

  // Discomfort score & live graph
  const discomfortPod = document.getElementById("discomfort-pod");
  const discomfortBaselineTag = document.getElementById("discomfort-baseline-tag");
  const discomfortScoreBadge = document.getElementById("discomfort-score-badge");
  const discomfortStateTag = document.getElementById("discomfort-state-tag");
  const ledBarFace = document.getElementById("led-bar-face");
  const ledBarSound = document.getElementById("led-bar-sound");
  const ledBarMovement = document.getElementById("led-bar-movement");
  const valScoreFace = document.getElementById("val-score-face");
  const valScoreSound = document.getElementById("val-score-sound");
  const valScoreMovement = document.getElementById("val-score-movement");
  const discomfortCanvas = document.getElementById("discomfortCanvas");
  const discomfortCtx = discomfortCanvas.getContext("2d");
  const graphThreshTag = document.getElementById("graph-thresh-tag");
  const discomfortSignalsSummary = document.getElementById("discomfort-signals-summary");
  const inputAlertThresh = document.getElementById("input-alert-thresh");

  // Emoji status & caregiver alert UI
  const chipEmojiStatus = document.getElementById("chip-emoji-status");
  const valStatusEmoji = document.getElementById("val-status-emoji");
  const valStatusLabel = document.getElementById("val-status-label");
  const btnToggleChime = document.getElementById("btn-toggle-chime");
  const caregiverAlertPopup = document.getElementById("caregiver-alert-popup");
  const alertPopupEmoji = document.getElementById("alert-popup-emoji");
  const alertPopupBadge = document.getElementById("alert-popup-badge");
  const alertPopupScore = document.getElementById("alert-popup-score");
  const alertPopupReason = document.getElementById("alert-popup-reason");
  const btnAlertAttended = document.getElementById("btn-alert-attended");
  const btnAlertFalse = document.getElementById("btn-alert-false");
  const alertHistoryList = document.getElementById("alert-history-list");
  const alertHistoryCount = document.getElementById("alert-history-count");

  // Dataset recorder
  const btnToggleRec = document.getElementById("btn-toggle-rec");
  const recSampleTag = document.getElementById("rec-sample-tag");
  const recStatusMsg = document.getElementById("rec-status-msg");
  const labelChips = document.querySelectorAll(".label-chip");
  const inputCustomLabel = document.getElementById("input-custom-label");
  const btnApplyLabel = document.getElementById("btn-apply-label");

  // Controls
  const btnResetCal = document.getElementById("btn-reset-cal");
  const btnMaximize = document.getElementById("btn-maximize-stream");
  const btnExitTheater = document.getElementById("btn-exit-theater");

  let selectedLabel = "calm";
  let isRecording = false;
  let audioWaveform = new Array(64).fill(0);
  let discomfortHistory = new Array(90).fill(0);
  let alertThreshold = 60;
  let audioActiveOnServer = false;
  let audioSource = "STANDBY";
  let localAudioNotice = "";
  let localAudioNoticeUntil = 0;

  let chimeEnabled = true;
  let alertAudioCtx = null;
  let lastChimeTime = 0;
  let lastAlertHistorySig = "";
  let activeAlertId = null;

  function playAlertChime() {
    if (!chimeEnabled) return;
    const nowMs = Date.now();
    if (nowMs - lastChimeTime < 7500) return;
    lastChimeTime = nowMs;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!alertAudioCtx) alertAudioCtx = new Ctx();
      if (alertAudioCtx.state === "suspended") {
        alertAudioCtx.resume().catch(() => {});
      }
      const t0 = alertAudioCtx.currentTime;
      [660, 880].forEach((freq, idx) => {
        const osc = alertAudioCtx.createOscillator();
        const gain = alertAudioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, t0 + idx * 0.16);
        gain.gain.setValueAtTime(0.001, t0 + idx * 0.16);
        gain.gain.exponentialRampToValueAtTime(0.14, t0 + idx * 0.16 + 0.03);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + idx * 0.16 + 0.24);
        osc.connect(gain);
        gain.connect(alertAudioCtx.destination);
        osc.start(t0 + idx * 0.16);
        osc.stop(t0 + idx * 0.16 + 0.25);
      });
    } catch (e) {}
  }

  const LED_SEG_COUNT = 24;
  function initLedBar(container) {
    container.innerHTML = "";
    const segs = [];
    for (let i = 0; i < LED_SEG_COUNT; i++) {
      const seg = document.createElement("span");
      seg.className = "led-seg";
      container.appendChild(seg);
      segs.push(seg);
    }
    return segs;
  }
  const faceSegs = initLedBar(ledBarFace);
  const soundSegs = initLedBar(ledBarSound);
  const moveSegs = initLedBar(ledBarMovement);

  function updateLedBar(segs, score) {
    const activeCount = Math.round((Math.max(0, Math.min(100, score)) / 100) * segs.length);
    for (let i = 0; i < segs.length; i++) {
      if (i < activeCount) {
        const cls = i >= 15 ? "on-high" : (i >= 9 ? "on-mid" : "on-low");
        segs[i].className = `led-seg ${cls}`;
      } else {
        segs[i].className = "led-seg";
      }
    }
  }

  function setLocalNotice(msg, ms = 4500) {
    localAudioNotice = msg;
    localAudioNoticeUntil = Date.now() + ms;
    voiceStatusText.textContent = msg;
  }

  // Browser microphone Web Audio state
  let browserMicActive = false;
  let mediaStream = null;
  let audioCtx = null;
  let processorNode = null;
  let sourceNode = null;
  let muteGainNode = null;
  let pcmChunkQueue = [];
  let pcmSampleCount = 0;

  setInterval(() => {
    hudClock.textContent = new Date().toTimeString().split(" ")[0];
  }, 1000);

  function renderVoiceMeter() {
    const w = voiceCanvas.width;
    const h = voiceCanvas.height;
    voiceCtx.fillStyle = "#0e0e0e";
    voiceCtx.fillRect(0, 0, w, h);

    voiceCtx.strokeStyle = "rgba(68, 71, 72, 0.25)";
    voiceCtx.lineWidth = 1;
    for (let y = 21; y < h; y += 21) {
      voiceCtx.beginPath();
      voiceCtx.moveTo(0, y);
      voiceCtx.lineTo(w, y);
      voiceCtx.stroke();
    }

    const n = audioWaveform.length || 64;
    const slotW = w / n;
    const barW = Math.max(3, slotW - 3);
    for (let i = 0; i < n; i++) {
      const level = Math.max(0, Math.min(100, Number(audioWaveform[i] || 0)));
      const barH = Math.max(2, (level / 100) * (h - 14));
      const x = i * slotW + 1.5;
      const y = h - barH - 4;
      voiceCtx.fillStyle = level > 65 ? "#f87171" : (level > 30 ? "#67e8f9" : "#4ade80");
      if (level < 2) voiceCtx.fillStyle = "rgba(142, 145, 146, 0.35)";
      voiceCtx.fillRect(x, y, barW, barH);
    }

    requestAnimationFrame(renderVoiceMeter);
  }
  requestAnimationFrame(renderVoiceMeter);

  function renderDiscomfortGraph() {
    const w = discomfortCanvas.width;
    const h = discomfortCanvas.height;
    const padTop = 14;
    const padBot = 12;
    const plotH = h - padTop - padBot;

    discomfortCtx.fillStyle = "#0e0e0e";
    discomfortCtx.fillRect(0, 0, w, h);

    // Subtle grid lines at 25, 50, 75
    discomfortCtx.strokeStyle = "rgba(68, 71, 72, 0.22)";
    discomfortCtx.lineWidth = 1;
    for (const pct of [25, 50, 75]) {
      const gy = padTop + (1 - pct / 100) * plotH;
      discomfortCtx.beginPath();
      discomfortCtx.moveTo(0, gy);
      discomfortCtx.lineTo(w, gy);
      discomfortCtx.stroke();
    }

    // Dashed alert threshold line
    const threshY = padTop + (1 - Math.max(0, Math.min(100, alertThreshold)) / 100) * plotH;
    discomfortCtx.save();
    discomfortCtx.setLineDash([6, 5]);
    discomfortCtx.strokeStyle = "rgba(249, 115, 22, 0.78)";
    discomfortCtx.lineWidth = 1.5;
    discomfortCtx.beginPath();
    discomfortCtx.moveTo(0, threshY);
    discomfortCtx.lineTo(w, threshY);
    discomfortCtx.stroke();
    discomfortCtx.restore();

    const pts = discomfortHistory;
    const n = pts.length;
    if (n > 1) {
      const stepX = w / (n - 1);
      // Area fill under line
      discomfortCtx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = i * stepX;
        const val = Math.max(0, Math.min(100, Number(pts[i] || 0)));
        const y = padTop + (1 - val / 100) * plotH;
        if (i === 0) discomfortCtx.moveTo(x, y);
        else discomfortCtx.lineTo(x, y);
      }
      discomfortCtx.lineTo(w, h - padBot);
      discomfortCtx.lineTo(0, h - padBot);
      discomfortCtx.closePath();
      const grad = discomfortCtx.createLinearGradient(0, padTop, 0, h);
      grad.addColorStop(0, "rgba(249, 115, 22, 0.28)");
      grad.addColorStop(1, "rgba(249, 115, 22, 0.02)");
      discomfortCtx.fillStyle = grad;
      discomfortCtx.fill();

      // Main score polyline
      discomfortCtx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = i * stepX;
        const val = Math.max(0, Math.min(100, Number(pts[i] || 0)));
        const y = padTop + (1 - val / 100) * plotH;
        if (i === 0) discomfortCtx.moveTo(x, y);
        else discomfortCtx.lineTo(x, y);
      }
      const latestVal = Number(pts[n - 1] || 0);
      discomfortCtx.strokeStyle = latestVal >= alertThreshold ? "#fb923c" : "#e5e2e1";
      discomfortCtx.lineWidth = 2.2;
      discomfortCtx.stroke();

      // Threshold crossing / live endpoint dot
      const lastX = (n - 1) * stepX;
      const lastY = padTop + (1 - Math.max(0, Math.min(100, latestVal)) / 100) * plotH;
      discomfortCtx.beginPath();
      discomfortCtx.arc(lastX - 3, lastY, latestVal >= alertThreshold ? 5 : 3.5, 0, Math.PI * 2);
      discomfortCtx.fillStyle = latestVal >= alertThreshold ? "#f97316" : "#67e8f9";
      discomfortCtx.fill();
    }

    requestAnimationFrame(renderDiscomfortGraph);
  }
  requestAnimationFrame(renderDiscomfortGraph);

  async function pollTelemetry() {
    try {
      const resp = await fetch("/api/telemetry");
      if (resp.ok) {
        updateUI(await resp.json());
      }
    } catch (e) {}
    setTimeout(pollTelemetry, 80);
  }
  pollTelemetry();

  function updateUI(data) {
    // Face scan status
    const faceOk = !!data.face_detected;
    dotFaceStatus.className = faceOk ? "pill-dot dot-online" : "pill-dot dot-warning";
    valFaceStatus.textContent = faceOk ? "TRACKED" : "SEARCHING";

    // Vision features
    hudGazeText.textContent = data.current_gaze || "CENTER";
    hudBlinkRate.textContent = `${Math.round(data.blink_rate_per_min || 0)} /MIN`;

    valTempleMotion.textContent = Number(data.temple_motion || 0).toFixed(2);
    valTempleLR.textContent = `L ${Number(data.left_temple_motion || 0).toFixed(2)} / R ${Number(data.right_temple_motion || 0).toFixed(2)}`;
    valBrowFurrow.textContent = Number(data.brow_furrow || 0).toFixed(2);
    valMouthWidth.textContent = Number(data.mouth_width_ratio || 0).toFixed(2);
    valMouthAsym.textContent = `Asym ${Number(data.mouth_asymmetry || 0).toFixed(2)}`;
    valEyeState.textContent = data.eye_state || (data.blink_active ? "CLOSED" : "OPEN");
    valEyeDur.textContent = `${Number(data.blink_duration || 0).toFixed(2)}s · Sqz ${Math.round(Number(data.eye_squeeze || 0) * 100)}%`;
    valHeadTilt.textContent = `${Number(data.head_tilt_deg || 0).toFixed(1)}°`;
    valBodyState.textContent = data.body_state || "CALM";
    valBodySub.textContent = `Restless ${Math.round(Number(data.body_restlessness || 0) * 100)}% · Jerk ${Math.round(Number(data.body_jerk || 0) * 100)}% · Guard ${Math.round(Number(data.body_guarding || 0) * 100)}%`;

    const curGesture = data.hand_gesture || "NONE";
    gestureChips.forEach(chip => chip.classList.toggle("active", chip.dataset.gesture === curGesture));
    valGestureActive.textContent = curGesture !== "NONE"
      ? `${data.hand_gesture_label || curGesture} (${Math.round(Number(data.hand_gesture_confidence || 0) * 100)}%)`
      : "HOLD HAND BESIDE FACE";

    // Explicit "Can't see / Can't hear" warnings
    const rawWarnings = Array.isArray(data.sensor_warnings) ? data.sensor_warnings : [];
    const visibleWarnings = rawWarnings.filter(w => !(browserMicActive && w.toLowerCase().includes("can't hear")));
    if (visibleWarnings.length > 0) {
      sensorWarningBanner.hidden = false;
      sensorWarningText.textContent = `SENSOR WARNING: ${visibleWarnings.join("  •  ")}`;
    } else {
      sensorWarningBanner.hidden = true;
    }

    // Discomfort score & live graph
    const faceScore = Number(data.face_score || 0);
    const soundScore = Number(data.sound_score || 0);
    const moveScore = Number(data.movement_score || 0);
    const discomfortScore = Number(data.discomfort_score || 0);
    alertThreshold = Number(data.alert_threshold || 60);

    updateLedBar(faceSegs, faceScore);
    updateLedBar(soundSegs, soundScore);
    updateLedBar(moveSegs, moveScore);
    valScoreFace.textContent = Math.round(faceScore);
    valScoreSound.textContent = Math.round(soundScore);
    valScoreMovement.textContent = Math.round(moveScore);

    discomfortScoreBadge.textContent = `${Math.round(discomfortScore)} / 100`;
    graphThreshTag.textContent = `THRESHOLD: ${Math.round(alertThreshold)}`;
    if (document.activeElement !== inputAlertThresh) {
      inputAlertThresh.value = Math.round(alertThreshold);
    }

    if (Array.isArray(data.discomfort_history) && data.discomfort_history.length > 1) {
      discomfortHistory = data.discomfort_history;
    }

    const statusEmoji = data.status_emoji || "🙂";
    const statusLabel = (data.status_label || "Calm").toUpperCase();
    const statusCode = data.status_code || "calm";

    valStatusEmoji.textContent = statusEmoji;
    valStatusLabel.textContent = statusLabel;
    chipEmojiStatus.className = `pill-chip status-emoji-chip status-${statusCode}`;

    const exceeded = !!data.threshold_exceeded;
    discomfortPod.classList.toggle("is-alert", exceeded || !!data.alert_active);
    discomfortStateTag.textContent = `${statusEmoji} ${statusLabel}`;
    if (statusCode === "pain") {
      discomfortStateTag.className = "pill-tag font-mono state-distress";
    } else if (statusCode === "cant_see") {
      discomfortStateTag.className = "pill-tag font-mono state-cant_see";
    } else if (statusCode === "uneasy") {
      discomfortStateTag.className = "pill-tag font-mono state-uneasy";
    } else {
      discomfortStateTag.className = "pill-tag font-mono state-calm";
    }

    discomfortBaselineTag.textContent = data.baseline_ready
      ? "BED 01 · PERSONAL BASELINE ACTIVE"
      : "BED 01 · CALIBRATING CALM BASELINE...";

    const activeSignals = [
      ...(Array.isArray(data.face_signs) ? data.face_signs : []),
      ...(Array.isArray(data.sound_signs) ? data.sound_signs : []),
      ...(Array.isArray(data.movement_signs) ? data.movement_signs : []),
    ];
    if (activeSignals.length > 0) {
      discomfortSignalsSummary.textContent = `Signals: ${activeSignals.join(" + ")}`;
    } else if (data.cant_see_face) {
      discomfortSignalsSummary.textContent = "Warning: Cannot see patient's face clearly";
    } else if (data.sound_distress_label && data.sound_distress_label !== "Silent") {
      discomfortSignalsSummary.textContent = `Audio: ${data.sound_distress_label}`;
    } else {
      discomfortSignalsSummary.textContent = "Signals: Calm resting state";
    }

    // Real-time Caregiver Alert Pop-up & Chime
    activeAlertId = data.active_alert_id || null;
    if (data.alert_active) {
      caregiverAlertPopup.hidden = false;
      alertPopupEmoji.textContent = statusEmoji;
      alertPopupBadge.textContent = data.alert_tags || "POSSIBLE PAIN ALERT";
      alertPopupScore.textContent = `SCORE ${Math.round(discomfortScore)}/100`;
      alertPopupReason.textContent = data.alert_reason || "Elevated discomfort signals detected. Please check.";
      playAlertChime();
    } else {
      caregiverAlertPopup.hidden = true;
    }

    // Alert History rendering (only rebuild DOM when changed)
    const history = Array.isArray(data.alert_history) ? data.alert_history : [];
    const sig = JSON.stringify(history.map(h => [h.id, h.status, h.duration_sec, h.score, h.care_outcome, h.care_note]));
    if (sig !== lastAlertHistorySig) {
      lastAlertHistorySig = sig;
      alertHistoryCount.textContent = `${history.length} EVENT${history.length === 1 ? "" : "S"}`;
      alertHistoryList.innerHTML = "";
      if (history.length === 0) {
        const emptyEl = document.createElement("div");
        emptyEl.className = "alert-history-empty";
        emptyEl.textContent = "No alerts triggered yet.";
        alertHistoryList.appendChild(emptyEl);
      } else {
        history.forEach(item => {
          const row = document.createElement("div");
          row.className = "alert-history-item";

          const timeEl = document.createElement("span");
          timeEl.style.color = "var(--outline)";
          timeEl.textContent = item.time_str || "";

          const reasonEl = document.createElement("span");
          reasonEl.className = "alert-history-reason";
          reasonEl.title = item.reason || "";
          reasonEl.textContent = item.reason || "";

          row.appendChild(timeEl);
          row.appendChild(reasonEl);

          if (item.care_outcome) {
            const careBadge = document.createElement("span");
            careBadge.className = `care-outcome-pill co-${item.care_outcome}`;
            careBadge.textContent = item.care_note || item.care_outcome.toUpperCase();
            row.appendChild(careBadge);
          }

          const badge = document.createElement("span");
          const st = item.status || "resolved";
          badge.className = `alert-status-pill st-${st}`;
          badge.textContent = st.replace("_", " ").toUpperCase();
          row.appendChild(badge);
          alertHistoryList.appendChild(row);
        });
      }
    }

    // Voice analyzer telemetry
    audioActiveOnServer = !!data.audio_active;
    audioSource = data.audio_source || "STANDBY";
    const isLiveMic = browserMicActive || audioActiveOnServer;
    const isFile = audioSource === "FILE";

    if (browserMicActive) {
      dotMicStatus.className = "pill-dot dot-online";
      valMicStatus.textContent = "LIVE (BROWSER)";
    } else if (audioSource === "SERVER_MIC" && audioActiveOnServer) {
      dotMicStatus.className = "pill-dot dot-online";
      valMicStatus.textContent = "LIVE (SERVER)";
    } else if (isFile) {
      dotMicStatus.className = "pill-dot dot-warning";
      valMicStatus.textContent = "FILE";
    } else {
      dotMicStatus.className = "pill-dot";
      valMicStatus.textContent = "STANDBY";
    }

    btnToggleMic.textContent = isLiveMic ? "STOP MIC" : "START MIC";
    btnToggleMic.classList.toggle("active-online", isLiveMic);

    voiceStatusStrip.classList.toggle("strip-live", isLiveMic);
    voiceStatusStrip.classList.toggle("strip-file", !isLiveMic && isFile);
    if (localAudioNotice && Date.now() < localAudioNoticeUntil) {
      voiceStatusText.textContent = localAudioNotice;
    } else if (data.audio_error) {
      voiceStatusText.textContent = data.audio_error;
    } else if (isFile && data.audio_file_name) {
      voiceStatusText.textContent = `FILE (${data.audio_file_name}): ${data.voice_pattern_summary || "Analyzed"}`;
    } else if (isLiveMic) {
      voiceStatusText.textContent = `${valMicStatus.textContent}: ${data.voice_pattern_summary || "Listening..."}`;
    } else {
      voiceStatusText.textContent = data.voice_pattern_summary || "Microphone standby. Start mic or analyze a WAV file.";
    }

    if (Array.isArray(data.audio_waveform) && data.audio_waveform.length > 0) {
      audioWaveform = data.audio_waveform;
    }

    const soundActive = !!data.audio_sound_detected;
    voiceLevelTag.textContent = soundActive ? "VOICE ACTIVE" : "SILENT";
    voiceLevelTag.classList.toggle("level-active", soundActive);

    valVoiceLoudness.textContent = data.voice_loudness_label || "Silent";
    const dbfsVal = Number(data.voice_active_dbfs ?? -100).toFixed(1);
    const scoreVal = Math.round(Number(data.voice_loudness_score || 0));
    valVoiceDbfs.textContent = `${dbfsVal} dBFS · ${scoreVal}/100`;

    valVoicePitch.textContent = data.voice_has_pitch
      ? `${Number(data.voice_pitch_hz || 0).toFixed(1)} Hz`
      : "Unvoiced";
    valVoicePitchSub.textContent = data.voice_has_pitch
      ? `${data.voice_pitch_trend || "Steady"} · ${(data.voice_pitch_level || "").split("(")[0].trim()}`
      : (data.voice_pitch_level || "No pitched voice");

    valVoiceFreq.textContent = `${Math.round(Number(data.voice_dominant_freq_hz || 0))} Hz`;
    valVoiceFreqSub.textContent = `Centroid ${Math.round(Number(data.voice_spectral_centroid_hz || 0))} Hz`;

    valVoiceCadence.textContent = data.voice_cadence_label || "None";
    const jitter = Number(data.voice_jitter_pct || 0).toFixed(1);
    const bursts = data.voice_burst_count || 0;
    valVoicePatternSub.textContent = `Jitter ${jitter}% · ${bursts} bursts`;

    // Recording status
    const rec = data.recording || {};
    isRecording = !!rec.recording;
    dotRecStatus.className = isRecording ? "pill-dot dot-danger" : "pill-dot";
    valRecStatus.textContent = isRecording ? `REC (${rec.label})` : "IDLE";
    recSampleTag.textContent = `${rec.sample_count || 0} SAMPLES`;
    btnToggleRec.textContent = isRecording ? "STOP RECORDING" : "START RECORDING";
    btnToggleRec.classList.toggle("active-danger", isRecording);

    if (isRecording) {
      recStatusMsg.textContent = `Recording "${rec.label}" -> ./data/${rec.file}`;
    } else if (rec.files && rec.files.length > 0) {
      const latest = rec.files[0];
      recStatusMsg.textContent = `Latest dataset: ${latest.name} (${latest.size_kb} KB) — ${rec.files.length} file(s) in ./data/`;
    }
  }

  // Browser Microphone PCM Capture (downsampled to 16 kHz Int16 chunks)
  function downsampleTo16k(input, inputRate, targetRate = 16000) {
    if (inputRate === targetRate) return input;
    const ratio = inputRate / targetRate;
    const outLen = Math.floor(input.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      let count = 0;
      for (let j = start; j < end; j++) {
        sum += input[j];
        count++;
      }
      out[i] = count > 0 ? sum / count : (input[start] || 0);
    }
    return out;
  }

  function floatToInt16Base64(floatSamples) {
    const buf = new ArrayBuffer(floatSamples.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < floatSamples.length; i++) {
      const s = Math.max(-1, Math.min(1, floatSamples[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    const bytes = new Uint8Array(buf);
    let binary = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    return btoa(binary);
  }

  async function flushPcmChunks() {
    if (pcmSampleCount < 4000) return;
    const merged = new Float32Array(pcmSampleCount);
    let offset = 0;
    for (const part of pcmChunkQueue) {
      merged.set(part, offset);
      offset += part.length;
    }
    pcmChunkQueue = [];
    pcmSampleCount = 0;

    try {
      await fetch("/api/audio/chunk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pcm16_b64: floatToInt16Base64(merged),
          sample_rate: 16000,
        }),
      });
    } catch (e) {}
  }

  async function startBrowserMic() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLocalNotice("Browser microphone API unavailable on this origin.");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
      muteGainNode = audioCtx.createGain();
      muteGainNode.gain.value = 0;

      pcmChunkQueue = [];
      pcmSampleCount = 0;
      processorNode.onaudioprocess = evt => {
        if (!browserMicActive) return;
        const raw = evt.inputBuffer.getChannelData(0);
        const down = downsampleTo16k(raw, audioCtx.sampleRate, 16000);
        pcmChunkQueue.push(down);
        pcmSampleCount += down.length;
        if (pcmSampleCount >= 4000) {
          flushPcmChunks();
        }
      };

      sourceNode.connect(processorNode);
      processorNode.connect(muteGainNode);
      muteGainNode.connect(audioCtx.destination);
      browserMicActive = true;
      localAudioNotice = "";
    } catch (err) {
      await stopBrowserMic(false);
      setLocalNotice(`Mic permission/init failed: ${err.message || err}`);
    }
  }

  async function stopBrowserMic(notifyServer = true) {
    browserMicActive = false;
    pcmChunkQueue = [];
    pcmSampleCount = 0;
    if (processorNode) { try { processorNode.disconnect(); } catch (e) {} processorNode = null; }
    if (sourceNode) { try { sourceNode.disconnect(); } catch (e) {} sourceNode = null; }
    if (muteGainNode) { try { muteGainNode.disconnect(); } catch (e) {} muteGainNode = null; }
    if (audioCtx) { try { await audioCtx.close(); } catch (e) {} audioCtx = null; }
    if (mediaStream) {
      mediaStream.getTracks().forEach(t => t.stop());
      mediaStream = null;
    }
    if (notifyServer) {
      try { await fetch("/api/audio/mic/stop", { method: "POST" }); } catch (e) {}
    }
  }

  btnToggleMic.addEventListener("click", async () => {
    if (browserMicActive) {
      await stopBrowserMic(true);
      return;
    }
    if (audioActiveOnServer) {
      await fetch("/api/audio/mic/stop", { method: "POST" });
      return;
    }
    try {
      const resp = await fetch("/api/audio/mic/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (resp.ok) {
        const res = await resp.json();
        if (res.mode === "BROWSER_MIC_REQUIRED") {
          await startBrowserMic();
        }
      }
    } catch (e) {
      await startBrowserMic();
    }
  });

  btnUploadAudio.addEventListener("click", () => inputAudioFile.click());
  inputAudioFile.addEventListener("change", async () => {
    const file = inputAudioFile.files && inputAudioFile.files[0];
    if (!file) return;
    if (browserMicActive) {
      await stopBrowserMic(false);
    }
    const form = new FormData();
    form.append("file", file);
    setLocalNotice(`Analyzing ${file.name}...`, 2000);
    try {
      const resp = await fetch("/api/audio/analyze_file", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        setLocalNotice(`Audio analysis error: ${data.message || resp.statusText}`);
      } else {
        localAudioNotice = "";
      }
    } catch (err) {
      setLocalNotice(`Audio upload failed: ${err.message || err}`);
    } finally {
      inputAudioFile.value = "";
    }
  });

  // Dataset label selection
  function selectLabel(lbl) {
    selectedLabel = lbl.trim().toLowerCase() || "calm";
    labelChips.forEach(c => c.classList.toggle("active", c.dataset.label === selectedLabel));
    if (isRecording) {
      fetch("/api/recording/label", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: selectedLabel }),
      });
    }
  }

  labelChips.forEach(chip => {
    chip.addEventListener("click", () => selectLabel(chip.dataset.label));
  });

  btnApplyLabel.addEventListener("click", () => {
    if (inputCustomLabel.value.trim()) {
      selectLabel(inputCustomLabel.value.trim());
    }
  });

  btnToggleRec.addEventListener("click", async () => {
    const endpoint = isRecording ? "/api/recording/stop" : "/api/recording/start";
    await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: selectedLabel }),
    });
  });

  // Alert threshold slider
  inputAlertThresh.addEventListener("change", () => {
    const val = Number(inputAlertThresh.value || 60);
    alertThreshold = val;
    graphThreshTag.textContent = `THRESHOLD: ${Math.round(val)}`;
    fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alert_threshold: val }),
    });
  });

  // Caregiver alert chime & acknowledge buttons
  btnToggleChime.addEventListener("click", () => {
    chimeEnabled = !chimeEnabled;
    btnToggleChime.textContent = chimeEnabled ? "ALERT SOUND: ON" : "ALERT SOUND: MUTED";
    btnToggleChime.classList.toggle("active-online", chimeEnabled);
    if (chimeEnabled) {
      // Unlock AudioContext on user gesture
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (Ctx && !alertAudioCtx) alertAudioCtx = new Ctx();
        if (alertAudioCtx && alertAudioCtx.state === "suspended") alertAudioCtx.resume();
      } catch (e) {}
    }
  });

  async function ackAlert(action) {
    try {
      await fetch("/api/alerts/ack", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: activeAlertId, action }),
      });
      caregiverAlertPopup.hidden = true;
    } catch (e) {}
  }
  btnAlertAttended.addEventListener("click", () => ackAlert("attended"));
  btnAlertFalse.addEventListener("click", () => ackAlert("false_alarm"));

  // Recalibrate & Theater Mode
  btnResetCal.addEventListener("click", () => fetch("/api/calibration/reset", { method: "POST" }));
  btnMaximize.addEventListener("click", () => document.body.classList.toggle("stream-maximized"));
  btnExitTheater.addEventListener("click", () => document.body.classList.remove("stream-maximized"));
  window.addEventListener("keydown", e => {
    if (e.key === "Escape") document.body.classList.remove("stream-maximized");
  });
});
