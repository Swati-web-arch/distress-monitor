#!/usr/bin/env python3
"""
Audio & Voice Monitor
---------------------
Bridges the `voice_analyzer` package with the Distress Monitor Flask hub.

Supports:
  1. Continuous server-side microphone capture via `sounddevice` (if installed).
  2. Live browser-streamed PCM chunks via `/api/audio/chunk` (works without `sounddevice`).
  3. On-demand audio file analysis via `VoiceAnalyzer.analyze_file()`.
"""

from collections import deque
import os
import threading
import time
import numpy as np

from voice_analyzer import VoiceAnalysisResult, VoiceAnalyzer, load_audio_file
from voice_analyzer.audio_input import resample_audio
from voice_analyzer.config import ANALYSIS_SAMPLE_RATE

try:
    import sounddevice as sd  # type: ignore
    HAS_SOUNDDEVICE = True
except ImportError:
    sd = None
    HAS_SOUNDDEVICE = False


def _default_audio_state() -> dict:
    return {
        "audio_active": False,
        "audio_source": "STANDBY",
        "server_mic_available": HAS_SOUNDDEVICE,
        "audio_sound_detected": False,
        "voice_loudness_label": "Silent",
        "voice_loudness_score": 0.0,
        "voice_active_dbfs": -100.0,
        "voice_peak_dbfs": -100.0,
        "voice_stability_label": "No Active Signal",
        "voice_has_pitch": False,
        "voice_pitch_hz": 0.0,
        "voice_pitch_level": "Unvoiced / None Detected",
        "voice_pitch_trend": "Not Applicable",
        "voice_intonation_label": "Not Applicable",
        "voice_pitch_clarity": 0.0,
        "voice_pitch_range_st": 0.0,
        "voice_pitch_std_st": 0.0,
        "voice_voiced_ratio": 0.0,
        "voice_dominant_freq_hz": 0.0,
        "voice_spectral_centroid_hz": 0.0,
        "voice_spectral_flatness": 0.0,
        "voice_zcr_mean": 0.0,
        "voice_frequency_profile": "No Active Signal",
        "voice_cadence_label": "None",
        "voice_rhythm_label": "Silent",
        "voice_pattern_summary": "Microphone standby. Start mic or analyze a WAV file.",
        "voice_activity_pct": 0.0,
        "voice_burst_count": 0,
        "voice_mean_burst_sec": 0.0,
        "voice_cadence_rate": 0.0,
        "voice_jitter_pct": 0.0,
        "voice_shimmer_pct": 0.0,
        "audio_waveform": [0.0] * 64,
        "audio_file_name": "",
        "audio_error": "",
    }


def _dbfs_to_level(dbfs: float) -> float:
    """Maps [-65.0 dBFS, -5.0 dBFS] to [0.0, 100.0] for live meter display."""
    return round(float(np.clip((dbfs - (-65.0)) / 60.0 * 100.0, 0.0, 100.0)), 1)


def result_to_telemetry(result: VoiceAnalysisResult) -> dict:
    """Flattens a VoiceAnalysisResult into dashboard- and CSV-ready telemetry fields."""
    loud = result.loudness
    pitch = result.pitch
    freq = result.frequency
    pat = result.voice_pattern

    return {
        "audio_sound_detected": not loud.is_silent,
        "voice_loudness_label": loud.loudness_label,
        "voice_loudness_score": round(float(loud.loudness_score), 1),
        "voice_active_dbfs": round(float(loud.active_dbfs), 2),
        "voice_peak_dbfs": round(float(loud.peak_dbfs), 2),
        "voice_stability_label": loud.stability_label,
        "voice_has_pitch": bool(pitch.has_pitch),
        "voice_pitch_hz": round(float(pitch.median_pitch_hz), 1),
        "voice_pitch_level": pitch.pitch_level,
        "voice_pitch_trend": pitch.pitch_trend,
        "voice_intonation_label": pitch.intonation_label,
        "voice_pitch_clarity": round(float(pitch.pitch_clarity), 3),
        "voice_pitch_range_st": round(float(pitch.pitch_range_semitones), 2),
        "voice_pitch_std_st": round(float(pitch.pitch_std_semitones), 2),
        "voice_voiced_ratio": round(float(pitch.voiced_ratio), 3),
        "voice_dominant_freq_hz": round(float(freq.dominant_freq_hz), 1),
        "voice_spectral_centroid_hz": round(float(freq.spectral_centroid_hz), 1),
        "voice_spectral_flatness": round(float(freq.spectral_flatness), 4),
        "voice_zcr_mean": round(float(freq.zcr_mean), 4),
        "voice_frequency_profile": freq.frequency_profile,
        "voice_cadence_label": pat.cadence_label,
        "voice_rhythm_label": pat.rhythm_label,
        "voice_pattern_summary": pat.pattern_summary,
        "voice_activity_pct": round(float(pat.speech_activity_pct), 1),
        "voice_burst_count": int(pat.speech_burst_count),
        "voice_mean_burst_sec": round(float(pat.mean_burst_duration_sec), 3),
        "voice_cadence_rate": round(float(pat.cadence_bursts_per_sec), 2),
        "voice_jitter_pct": round(float(pat.jitter_pct), 2),
        "voice_shimmer_pct": round(float(pat.shimmer_pct), 2),
    }


class AudioMonitor:
    """Thread-safe rolling-window acoustic analyzer backed by `voice_analyzer`."""

    def __init__(
        self,
        sample_rate: int = ANALYSIS_SAMPLE_RATE,
        window_sec: float = 2.0,
        analysis_interval_sec: float = 0.25,
    ):
        self.sample_rate = int(sample_rate)
        self.window_samples = max(int(round(window_sec * self.sample_rate)), self.sample_rate)
        self.analysis_interval_sec = float(analysis_interval_sec)

        self.analyzer = VoiceAnalyzer(target_sample_rate=self.sample_rate)
        self._lock = threading.RLock()
        self._buffer = np.zeros(self.window_samples, dtype=np.float32)
        self._samples_seen = 0
        self._dirty = False
        self._waveform = deque([0.0] * 64, maxlen=64)
        self._state = _default_audio_state()
        self._stream = None
        self._last_analysis_time = 0.0

    def get_state(self) -> dict:
        with self._lock:
            state = dict(self._state)
            state["audio_waveform"] = list(self._waveform)
            return state

    def start_server_mic(self, device_index: int | None = None) -> tuple[bool, str]:
        """Attempts to open a continuous `sounddevice` input stream."""
        if not HAS_SOUNDDEVICE:
            msg = "sounddevice is not installed on server; use Browser Mic or WAV upload."
            with self._lock:
                self._state["server_mic_available"] = False
                self._state["audio_error"] = msg
            return False, msg

        self.stop_mic()
        try:
            dev_info = sd.query_devices(device_index, kind="input")
            native_sr = int(round(dev_info.get("default_samplerate", self.sample_rate))) or self.sample_rate

            def _callback(indata, frames, time_info, status):  # noqa: ARG001
                mono = np.mean(indata, axis=1) if indata.ndim > 1 else indata[:, 0]
                self.push_samples(mono, sample_rate=native_sr, source="SERVER_MIC")

            stream = sd.InputStream(
                samplerate=native_sr,
                channels=1,
                dtype="float32",
                blocksize=max(256, int(round(native_sr * 0.1))),
                device=device_index,
                callback=_callback,
            )
            stream.start()
            with self._lock:
                self._stream = stream
                self._reset_buffer_locked()
                self._state["audio_active"] = True
                self._state["audio_source"] = "SERVER_MIC"
                self._state["audio_error"] = ""
            return True, f"Server microphone active ({native_sr} Hz)"
        except Exception as exc:
            msg = f"Server mic unavailable: {exc}"
            with self._lock:
                self._stream = None
                self._state["audio_error"] = msg
            return False, msg

    def stop_mic(self) -> None:
        """Stops any active server or browser mic capture and resets to standby."""
        stream_to_close = None
        with self._lock:
            stream_to_close = self._stream
            self._stream = None
            self._reset_buffer_locked()
            self._state = _default_audio_state()
            self._waveform = deque([0.0] * 64, maxlen=64)

        if stream_to_close is not None:
            try:
                stream_to_close.stop()
                stream_to_close.close()
            except Exception:
                pass

    def _reset_buffer_locked(self) -> None:
        self._buffer.fill(0.0)
        self._samples_seen = 0
        self._dirty = False

    def push_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        source: str = "BROWSER_MIC",
    ) -> None:
        """Appends live audio samples to the rolling analysis window."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return
        if int(sample_rate) != self.sample_rate:
            arr = resample_audio(arr, int(sample_rate), self.sample_rate)

        chunk_rms = float(np.sqrt(np.mean(arr ** 2)))
        chunk_dbfs = float(20.0 * np.log10(max(chunk_rms, 1e-10)))
        level = _dbfs_to_level(chunk_dbfs)

        with self._lock:
            if len(arr) >= self.window_samples:
                self._buffer[:] = arr[-self.window_samples :]
            else:
                shift = len(arr)
                self._buffer[:-shift] = self._buffer[shift:]
                self._buffer[-shift:] = arr
            self._samples_seen = min(self.window_samples, self._samples_seen + len(arr))
            self._dirty = True
            self._waveform.append(level)
            self._state["audio_active"] = True
            self._state["audio_source"] = source
            self._state["audio_file_name"] = ""
            self._state["audio_error"] = ""

    def push_pcm16_bytes(self, raw_bytes: bytes, sample_rate: int = ANALYSIS_SAMPLE_RATE) -> None:
        """Decodes little-endian signed 16-bit PCM bytes from browser microphone."""
        if not raw_bytes:
            return
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self.push_samples(pcm, sample_rate=sample_rate, source="BROWSER_MIC")

    def analyze_file(self, filepath: str, display_name: str | None = None) -> dict:
        """Runs full `VoiceAnalyzer` inspection on an audio file and updates state."""
        samples, sr = load_audio_file(filepath)
        result = self.analyzer.analyze_array(samples, sr, source_path=filepath)
        telemetry = result_to_telemetry(result)

        # Populate waveform preview from file frame dBFS
        frame_dbfs = result.audio.frame_dbfs
        if len(frame_dbfs) > 0:
            idx = np.linspace(0, len(frame_dbfs) - 1, 64).astype(int)
            bars = [_dbfs_to_level(float(frame_dbfs[i])) for i in idx]
        else:
            bars = [0.0] * 64

        self.stop_mic()
        with self._lock:
            self._waveform = deque(bars, maxlen=64)
            self._state.update(telemetry)
            self._state["audio_active"] = False
            self._state["audio_source"] = "FILE"
            self._state["audio_file_name"] = display_name or os.path.basename(filepath)
            self._state["audio_error"] = ""
            return self.get_state()

    def step_analysis(self) -> bool:
        """Analyzes the rolling live mic buffer if new audio arrived and interval elapsed."""
        now = time.time()
        with self._lock:
            if not self._state["audio_active"] or not self._dirty:
                return False
            if self._samples_seen < int(0.25 * self.sample_rate):
                return False
            if (now - self._last_analysis_time) < self.analysis_interval_sec:
                return False
            snapshot = self._buffer[-self._samples_seen :].copy()
            self._dirty = False
            self._last_analysis_time = now

        result = self.analyzer.analyze_array(snapshot, self.sample_rate, source_path="<microphone>")
        telemetry = result_to_telemetry(result)

        with self._lock:
            if self._state["audio_active"]:
                self._state.update(telemetry)
        return True

    def run_worker(self) -> None:
        """Background loop driving periodic rolling-buffer voice analysis."""
        while True:
            try:
                self.step_analysis()
            except Exception as exc:
                with self._lock:
                    self._state["audio_error"] = str(exc)
            time.sleep(0.05)
