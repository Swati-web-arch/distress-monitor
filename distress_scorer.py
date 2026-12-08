#!/usr/bin/env python3
"""
Multimodal Discomfort & Pain Scorer
-----------------------------------
Fuses facial pain cues (eye squeezing, brow furrow/lowering, nose wrinkling,
upper-lip raise/mouth stretch), acoustic distress cues (moaning, crying,
screaming), and movement cues relative to each patient's personal calm baseline.
"""

from collections import deque
import threading
import time
import numpy as np


class DistressScorer:
    """Thread-safe multimodal discomfort scorer with calm baseline & live history."""

    def __init__(self, alert_threshold: float = 60.0, history_len: int = 90):
        self.alert_threshold = float(alert_threshold)
        self.history_len = int(history_len)
        self._lock = threading.RLock()

        # Personal calm baseline (median of first ~25 valid face frames)
        self._baseline_samples_required = 25
        self._baseline_buf = {
            "brow_furrow": [],
            "nose_wrinkle": [],
            "mouth_width_ratio": [],
            "mouth_nose_ratio": [],
            "temple_motion": [],
        }
        self.baseline_ready = False
        self.baseline = {
            "brow_furrow": 5.0,
            "nose_wrinkle": 5.0,
            "mouth_width_ratio": 0.72,
            "mouth_nose_ratio": 0.56,
            "temple_motion": 1.2,
        }

        self.face_score = 0.0
        self.sound_score = 0.0
        self.movement_score = 0.0
        self.discomfort_score = 0.0
        self.sound_label = "Silent"
        self.face_signs = []
        self.sound_signs = []
        self.movement_signs = []

        # Emoji, sensor warnings & status summary
        self.status_emoji = "🙂"
        self.status_label = "Calm"
        self.status_code = "calm"
        self._face_missing_since = None
        self.cant_see_face = False
        self.cant_see_reason = ""
        self.cant_hear_audio = False
        self.cant_hear_reason = ""
        self.sensor_warnings = []

        # Real-time alert & history state
        self.alert_trigger_sec = 2.0
        self.face_missing_warn_sec = 1.5
        self._sustained_start_time = None
        self._below_clear_start_time = None
        self._alert_cooldown_until = 0.0
        self.alert_active = False
        self.active_alert_id = None
        self.alert_duration_sec = 0.0
        self.alert_reason = ""
        self.alert_tags = ""
        self._next_alert_seq = 1
        self.alert_history = deque(maxlen=25)

        # Held hand-gesture request tracking
        self._gesture_hold_name = "NONE"
        self._gesture_hold_start = 0.0
        self._last_gesture_logged = ("NONE", 0.0)
        self.active_gesture = "NONE"
        self.active_gesture_label = "None"

        self._prev_head_tilt = None
        self._last_history_time = 0.0
        self._history = deque([0.0] * self.history_len, maxlen=self.history_len)

    def reset_baseline(self) -> None:
        """Resets personal calm baseline so the next calm frames recalibrate."""
        with self._lock:
            for k in self._baseline_buf:
                self._baseline_buf[k] = []
            self.baseline_ready = False
            self.face_score = 0.0
            self.movement_score = 0.0
            self.discomfort_score = 0.0
            self.face_signs = []
            self.movement_signs = []
            self._sustained_start_time = None
            self._below_clear_start_time = None
            self.alert_active = False
            self.active_alert_id = None
            self.alert_duration_sec = 0.0
            self.alert_reason = ""
            self.alert_tags = ""
            self._prev_head_tilt = None
            self._gesture_hold_name = "NONE"
            self._gesture_hold_start = 0.0
            self.active_gesture = "NONE"
            self.active_gesture_label = "None"

    def set_threshold(self, threshold: float) -> float:
        with self._lock:
            self.alert_threshold = float(np.clip(threshold, 20.0, 95.0))
            return self.alert_threshold

    def _update_baseline_locked(self, vision: dict) -> None:
        if not vision.get("face_detected"):
            return

        if not self.baseline_ready:
            for key in self._baseline_buf:
                self._baseline_buf[key].append(float(vision.get(key, 0.0)))
            if len(self._baseline_buf["brow_furrow"]) >= self._baseline_samples_required:
                for key, vals in self._baseline_buf.items():
                    s = sorted(vals)
                    self.baseline[key] = float(s[len(s) // 2])
                self.baseline_ready = True
            return

        # Slow adaptation only when patient looks calm (prevents drifting into pain state)
        if self.face_score < 22.0:
            alpha = 0.015
            for key in self.baseline:
                val = float(vision.get(key, self.baseline[key]))
                self.baseline[key] = (1.0 - alpha) * self.baseline[key] + alpha * val

    @staticmethod
    def _score_sound(audio: dict) -> tuple[float, str, list[str]]:
        """Classifies distress vocalizations (moaning, crying, screaming) and returns [0..100]."""
        if not audio.get("audio_sound_detected", False):
            return 0.0, "Silent", []

        loud = float(audio.get("voice_loudness_score", 0.0))
        if loud < 8.0:
            return 0.0, "Silent", []

        active_dbfs = float(audio.get("voice_active_dbfs", -100.0))
        has_pitch = bool(audio.get("voice_has_pitch", False))
        pitch_hz = float(audio.get("voice_pitch_hz", 0.0))
        clarity = float(audio.get("voice_pitch_clarity", 0.0))
        centroid = float(audio.get("voice_spectral_centroid_hz", 0.0))
        flatness = float(audio.get("voice_spectral_flatness", 1.0))
        zcr = float(audio.get("voice_zcr_mean", 0.0))
        activity = float(audio.get("voice_activity_pct", 0.0))
        bursts = int(audio.get("voice_burst_count", 0))
        mean_burst_sec = float(audio.get("voice_mean_burst_sec", 0.0))
        cadence = float(audio.get("voice_cadence_rate", 0.0))
        jitter = float(audio.get("voice_jitter_pct", 0.0))
        shimmer = float(audio.get("voice_shimmer_pct", 0.0))
        pitch_range_st = float(audio.get("voice_pitch_range_st", 0.0))

        # 1. Screaming / sharp high-intensity distress
        if (loud >= 60.0 or active_dbfs >= -19.0) and (
            pitch_hz >= 265.0 or centroid >= 1350.0 or loud >= 78.0
        ):
            score = 72.0 + min(28.0, (loud - 58.0) * 0.75 + max(0.0, pitch_hz - 240.0) * 0.06)
            return float(np.clip(score, 0.0, 100.0)), "Screaming", ["screaming"]

        # 2. Crying / sobbing (repeated rhythmic bursts + high pitch or vocal tremor)
        is_crying = (
            loud >= 26.0
            and (bursts >= 2 or cadence >= 0.85)
            and (jitter >= 2.2 or shimmer >= 7.0 or (has_pitch and pitch_hz >= 210.0))
        )
        if is_crying:
            instability = min(24.0, jitter * 3.0 + shimmer * 1.1)
            score = 46.0 + min(24.0, (loud - 22.0) * 0.55) + instability
            return float(np.clip(score, 0.0, 100.0)), "Crying", ["crying"]

        # 3. Moaning / groaning (must be sustained, low-ZCR tonal vocalization — NOT brief casual speech like "hi")
        is_tonal = (has_pitch or clarity >= 0.34) and flatness < 0.30
        is_sustained_moan = (mean_burst_sec >= 0.55) or (activity >= 48.0 and cadence <= 1.9)
        is_casual_speech_inflection = (
            mean_burst_sec < 0.48 and activity < 45.0
        ) or (cadence > 2.2 and pitch_range_st > 4.0)
        is_moaning = (
            is_tonal
            and is_sustained_moan
            and not is_casual_speech_inflection
            and loud >= 18.0
            and (pitch_hz == 0.0 or 65.0 <= pitch_hz <= 250.0)
            and zcr < 0.095
        )
        if is_moaning:
            dur_bonus = min(18.0, max(0.0, activity - 40.0) * 0.35)
            tremor_bonus = min(14.0, jitter * 2.8 + shimmer * 0.7)
            score = 38.0 + min(26.0, (loud - 16.0) * 0.58) + dur_bonus + tremor_bonus
            return float(np.clip(score, 0.0, 100.0)), "Moaning", ["moaning"]

        # 4. Casual speech ("hi", conversation) or mild ambient noise -> stays Calm
        ambient = min(16.0, loud * 0.18)
        return float(ambient), "Ambient / Speech", []

    def update(self, vision: dict, audio: dict) -> dict:
        """Updates multimodal scores from latest vision & audio telemetry."""
        now = time.time()
        with self._lock:
            self._update_baseline_locked(vision)

            # --- 1. Face Pain Score (0-100) ---
            face_signs = []
            if vision.get("face_detected"):
                eye_squeeze = float(vision.get("eye_squeeze", 0.0))
                brow_delta = max(0.0, float(vision.get("brow_furrow", 0.0)) - self.baseline["brow_furrow"] - 1.2)
                nose_delta = max(0.0, float(vision.get("nose_wrinkle", 0.0)) - self.baseline["nose_wrinkle"] - 1.2)
                lip_raise = max(0.0, self.baseline["mouth_nose_ratio"] - float(vision.get("mouth_nose_ratio", 0.0)))
                mouth_stretch = max(0.0, float(vision.get("mouth_width_ratio", 0.0)) - self.baseline["mouth_width_ratio"])
                mouth_asym = max(0.0, float(vision.get("mouth_asymmetry", 0.0)) - 0.03)

                c_eye = float(np.clip(((eye_squeeze - 0.32) / 0.68) * 36.0, 0.0, 36.0))
                c_brow = float(np.clip((brow_delta / 4.8) * 24.0, 0.0, 24.0))
                c_nose = float(np.clip((nose_delta / 4.5) * 18.0, 0.0, 18.0))
                grimace_drive = max(0.0, (lip_raise * 2.2 + mouth_stretch * 1.6 + mouth_asym * 1.4) - 0.06)
                c_mouth = float(np.clip((grimace_drive / 0.20) * 24.0, 0.0, 24.0))

                raw_face = float(np.clip(c_eye + c_brow + c_nose + c_mouth, 0.0, 100.0))
                self.face_score = 0.60 * self.face_score + 0.40 * raw_face

                if c_eye >= 12.0:
                    face_signs.append("eye squeezing")
                if c_brow >= 8.0:
                    face_signs.append("brow lowering")
                if c_nose >= 6.5:
                    face_signs.append("nose wrinkling")
                if c_mouth >= 8.5:
                    face_signs.append("grimacing")
            else:
                # Decay gently if face briefly lost
                self.face_score = 0.85 * self.face_score

            self.face_signs = face_signs

            # --- 2. Sound Distress Score (0-100) ---
            raw_sound, sound_label, sound_signs = self._score_sound(audio)
            if raw_sound >= self.sound_score:
                self.sound_score = 0.40 * self.sound_score + 0.60 * raw_sound
            else:
                self.sound_score = 0.82 * self.sound_score + 0.18 * raw_sound
            self.sound_label = sound_label
            self.sound_signs = sound_signs

            # --- 3. Movement Score (body restlessness, sudden jerks, guarding + temple/head) ---
            move_signs = []
            body_restless = float(vision.get("body_restlessness", 0.0))
            body_jerk = float(vision.get("body_jerk", 0.0))
            body_guard = float(vision.get("body_guarding", 0.0))

            if vision.get("face_detected"):
                self._face_missing_since = None
                self.cant_see_face = False
                temple_delta = max(0.0, float(vision.get("temple_motion", 0.0)) - self.baseline["temple_motion"] - 0.8)
                tilt = float(vision.get("head_tilt_deg", 0.0))
                tilt_vel = max(0.0, (abs(tilt - self._prev_head_tilt) if self._prev_head_tilt is not None else 0.0) - 1.5)
                self._prev_head_tilt = tilt
                head_move = float(np.clip((temple_delta / 5.5) * 40.0 + (tilt_vel / 8.0) * 30.0, 0.0, 45.0))
            else:
                self._prev_head_tilt = None
                head_move = 0.0
                if self._face_missing_since is None:
                    self._face_missing_since = now
                self.cant_see_face = (now - self._face_missing_since) >= self.face_missing_warn_sec

            body_move_pts = max(body_restless * 82.0, body_jerk * 90.0, body_guard * 76.0)
            raw_move = float(np.clip(max(body_move_pts, head_move + body_move_pts * 0.45), 0.0, 100.0))
            self.movement_score = 0.58 * self.movement_score + 0.42 * raw_move

            if body_jerk >= 0.55:
                move_signs.append("sudden jerk")
            if body_guard >= 0.45:
                move_signs.append("guarding a body part")
            if body_restless >= 0.42 or (self.movement_score >= 46.0 and not move_signs):
                move_signs.append("moving restlessly")
            self.movement_signs = move_signs

            # --- 3b. Explicit "Can't see / Can't hear" sensor warnings ---
            warnings = []
            cam_ok = bool(vision.get("camera_connected", True))
            brightness = float(vision.get("frame_brightness", 120.0))
            if not cam_ok:
                self.cant_see_face = True
                self.cant_see_reason = "Camera disconnected"
                warnings.append("Can't see: camera disconnected")
            elif brightness < 20.0:
                self.cant_see_face = True
                self.cant_see_reason = "Camera too dark or covered"
                warnings.append("Can't see: camera too dark or covered")
            elif self.cant_see_face:
                self.cant_see_reason = "Patient face not in view"
                warnings.append("Can't see: patient face not in view")
            else:
                self.cant_see_reason = ""

            audio_src = audio.get("audio_source", "STANDBY")
            if audio_src == "STANDBY":
                self.cant_hear_audio = True
                self.cant_hear_reason = "Microphone is off (click START MIC)"
                warnings.append("Can't hear: microphone is off")
            else:
                self.cant_hear_audio = False
                self.cant_hear_reason = ""
            self.sensor_warnings = warnings

            # --- 4. Combined Discomfort Score (Noisy-OR + multimodal synergy) ---
            f = float(np.clip(self.face_score / 100.0, 0.0, 1.0))
            s = float(np.clip(self.sound_score / 100.0, 0.0, 1.0))
            m = float(np.clip(self.movement_score / 100.0, 0.0, 1.0))

            noisy_or = 1.0 - (1.0 - 0.85 * f) * (1.0 - 0.85 * s) * (1.0 - 0.65 * m)
            synergy = 0.12 * (min(f, s) + 0.5 * min(f, m))
            raw_combined = float(np.clip((noisy_or + synergy) * 100.0, 0.0, 100.0))
            self.discomfort_score = 0.55 * self.discomfort_score + 0.45 * raw_combined

            # --- 5. Sustained Alert State Machine, Plain-Text Reason & Care Outcome ---
            self._update_alert_state_locked(now)
            self._update_care_outcomes_locked(now)
            self._update_gesture_locked(vision, now)

            # --- 6. Emoji Status (Calm / Uneasy / Possible pain / Can't see) ---
            if self.alert_active or self.discomfort_score >= self.alert_threshold:
                self.status_emoji = "😣"
                self.status_label = "Possible pain"
                self.status_code = "pain"
            elif self.cant_see_face:
                self.status_emoji = "❓"
                self.status_label = "Can't see"
                self.status_code = "cant_see"
            elif self.discomfort_score >= self.alert_threshold * 0.55:
                self.status_emoji = "😟"
                self.status_label = "Uneasy"
                self.status_code = "uneasy"
            else:
                self.status_emoji = "🙂"
                self.status_label = "Calm"
                self.status_code = "calm"

            # Append history sample at ~10 Hz
            if (now - self._last_history_time) >= 0.10:
                self._last_history_time = now
                self._history.append(round(float(self.discomfort_score), 1))

            return self.get_state()

    @staticmethod
    def _format_cue_phrase(cues: list[str], duration_sec: float) -> tuple[str, str]:
        """Builds plain, observational alert text without guessing medical causes."""
        dur = max(1, int(round(duration_sec)))
        if not cues:
            return (
                f"Elevated discomfort signals for {dur}s. Please check.",
                "DISCOMFORT DETECTED",
            )

        # Keep up to 3 clearest cues so alert text stays scannable at a glance
        top = cues[:3]
        if len(top) == 1:
            joined = top[0]
        elif len(top) == 2:
            joined = f"{top[0]} and {top[1]}"
        else:
            joined = f"{', '.join(top[:-1])} and {top[-1]}"

        reason = f"{joined[0].upper()}{joined[1:]} for {dur}s. Please check."
        tags = " + ".join(c.upper() for c in top)
        return reason, tags

    def _collect_observed_cues_locked(self) -> list[str]:
        cues = []
        # Summarize facial cues cleanly (prefer "grimacing" + top upper-face sign)
        if "grimacing" in self.face_signs:
            cues.append("grimacing")
        for sign in self.face_signs:
            if sign != "grimacing" and len(cues) < 2:
                cues.append(sign)
        for sign in self.sound_signs:
            cues.append(sign)
        for sign in self.movement_signs:
            cues.append(sign)
        return cues

    def _update_alert_state_locked(self, now: float) -> None:
        if self.discomfort_score >= self.alert_threshold:
            self._below_clear_start_time = None
            if self._sustained_start_time is None:
                self._sustained_start_time = now
            sustained_sec = now - self._sustained_start_time
            self.alert_duration_sec = sustained_sec

            cues = self._collect_observed_cues_locked()
            reason, tags = self._format_cue_phrase(cues, sustained_sec)
            self.alert_reason = reason
            self.alert_tags = tags

            if sustained_sec >= self.alert_trigger_sec and now >= self._alert_cooldown_until:
                if not self.alert_active:
                    self.alert_active = True
                    alert_id = f"ALT-{self._next_alert_seq:03d}"
                    self._next_alert_seq += 1
                    self.active_alert_id = alert_id
                    self.alert_history.appendleft({
                        "id": alert_id,
                        "timestamp": round(now, 3),
                        "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
                        "score": round(float(self.discomfort_score), 1),
                        "reason": reason,
                        "tags": tags,
                        "duration_sec": round(sustained_sec, 1),
                        "status": "active",
                    })
                elif self.alert_history and self.alert_history[0]["id"] == self.active_alert_id:
                    # Keep duration & peak score live on the active alert entry
                    entry = self.alert_history[0]
                    entry["duration_sec"] = round(sustained_sec, 1)
                    entry["score"] = max(entry["score"], round(float(self.discomfort_score), 1))
                    entry["reason"] = reason
                    entry["tags"] = tags
        else:
            if self.discomfort_score < self.alert_threshold * 0.85:
                if self._below_clear_start_time is None:
                    self._below_clear_start_time = now
                if (now - self._below_clear_start_time) >= 1.5:
                    self._sustained_start_time = None
                    self.alert_duration_sec = 0.0
                    if self.alert_active:
                        self.alert_active = False
                        if self.active_alert_id:
                            for entry in self.alert_history:
                                if entry["id"] == self.active_alert_id and entry["status"] == "active":
                                    entry["status"] = "resolved"
                                    break
                        self.active_alert_id = None

    def acknowledge_alert(self, alert_id: str | None = None, action: str = "attended") -> dict:
        """Marks an active or historical alert as 'attended' or 'false_alarm'."""
        norm_action = "false_alarm" if action == "false_alarm" else "attended"
        now = time.time()
        with self._lock:
            target_id = alert_id or self.active_alert_id
            updated = None
            for entry in self.alert_history:
                if target_id is None or entry["id"] == target_id:
                    entry["status"] = norm_action
                    entry["ack_time_str"] = time.strftime("%H:%M:%S", time.localtime(now))
                    if norm_action == "attended":
                        entry["pre_care_score"] = round(float(max(entry.get("score", 0.0), self.discomfort_score)), 1)
                        entry["post_care_score"] = round(float(self.discomfort_score), 1)
                        entry["attended_ts"] = now
                        entry["care_outcome"] = "monitoring"
                        entry["care_note"] = "Tracking if care helped..."
                    updated = dict(entry)
                    break

            if target_id is None or target_id == self.active_alert_id:
                self.alert_active = False
                self.active_alert_id = None
                self._alert_cooldown_until = now + 8.0
                self._sustained_start_time = None

            return {"updated": updated, "state": self.get_state()}

    def _update_care_outcomes_locked(self, now: float) -> None:
        """Tracks Standout #10: whether discomfort dropped after caregiver attended."""
        for entry in self.alert_history:
            if entry.get("status") != "attended" or entry.get("care_outcome") != "monitoring":
                continue
            attended_ts = float(entry.get("attended_ts", now))
            elapsed = now - attended_ts
            pre_s = float(entry.get("pre_care_score", entry.get("score", 60.0)))
            curr_s = round(float(self.discomfort_score), 1)
            entry["post_care_score"] = min(float(entry.get("post_care_score", curr_s)), curr_s)

            if elapsed >= 3.5 and curr_s <= max(28.0, pre_s - 18.0) and curr_s < self.alert_threshold * 0.65:
                entry["care_outcome"] = "helped"
                entry["care_note"] = f"Helped ({int(round(pre_s))} -> {int(round(curr_s))})"
            elif elapsed >= 15.0:
                if curr_s < pre_s - 12.0:
                    entry["care_outcome"] = "helped"
                    entry["care_note"] = f"Improved ({int(round(pre_s))} -> {int(round(curr_s))})"
                else:
                    entry["care_outcome"] = "needs_recheck"
                    entry["care_note"] = f"Still elevated ({int(round(pre_s))} -> {int(round(curr_s))})"

    def _update_gesture_locked(self, vision: dict, now: float) -> None:
        g = str(vision.get("hand_gesture", "NONE") or "NONE")
        g_lbl = str(vision.get("hand_gesture_label", "None") or "None")
        if g == "NONE":
            self._gesture_hold_name = "NONE"
            self._gesture_hold_start = 0.0
            self.active_gesture = "NONE"
            self.active_gesture_label = "None"
            return

        if g != self._gesture_hold_name:
            self._gesture_hold_name = g
            self._gesture_hold_start = now
            self.active_gesture = "NONE"
            self.active_gesture_label = "None"
            return

        held_sec = now - self._gesture_hold_start
        if held_sec >= 0.7:
            self.active_gesture = g
            self.active_gesture_label = g_lbl
            last_g, last_t = self._last_gesture_logged
            if g != last_g or (now - last_t) >= 6.0:
                self._last_gesture_logged = (g, now)
                alert_id = f"GST-{self._next_alert_seq:03d}"
                self._next_alert_seq += 1
                self.alert_history.appendleft({
                    "id": alert_id,
                    "timestamp": round(now, 3),
                    "time_str": time.strftime("%H:%M:%S", time.localtime(now)),
                    "score": round(float(self.discomfort_score), 1),
                    "reason": f"Patient gesture: {g_lbl}",
                    "tags": g,
                    "duration_sec": round(held_sec, 1),
                    "status": "gesture",
                })

    def get_state(self) -> dict:
        with self._lock:
            return {
                "face_score": round(float(self.face_score), 1),
                "sound_score": round(float(self.sound_score), 1),
                "movement_score": round(float(self.movement_score), 1),
                "discomfort_score": round(float(self.discomfort_score), 1),
                "alert_threshold": round(float(self.alert_threshold), 1),
                "threshold_exceeded": bool(self.discomfort_score >= self.alert_threshold),
                "sound_distress_label": self.sound_label,
                "face_signs": list(self.face_signs),
                "sound_signs": list(self.sound_signs),
                "movement_signs": list(self.movement_signs),
                "baseline_ready": self.baseline_ready,
                "cant_see_face": self.cant_see_face,
                "cant_see_reason": self.cant_see_reason,
                "cant_hear_audio": self.cant_hear_audio,
                "cant_hear_reason": self.cant_hear_reason,
                "sensor_warnings": list(self.sensor_warnings),
                "status_emoji": self.status_emoji,
                "status_label": self.status_label,
                "status_code": self.status_code,
                "alert_active": self.alert_active,
                "active_alert_id": self.active_alert_id,
                "alert_reason": self.alert_reason,
                "alert_tags": self.alert_tags,
                "alert_duration_sec": round(float(self.alert_duration_sec), 1),
                "active_gesture": self.active_gesture,
                "active_gesture_label": self.active_gesture_label,
                "alert_history": list(self.alert_history),
                "discomfort_history": list(self._history),
            }
