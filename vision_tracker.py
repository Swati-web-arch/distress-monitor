#!/usr/bin/env python3
"""
Vision, Facial Expression & Temple Movement Scanner
---------------------------------------------------
Uses OpenCV YuNet ONNX (and optional MediaPipe FaceLandmarker) to:
  1. Detect face bounding box and facial keypoints (eyes, nose, mouth corners)
  2. Track blink events & closure durations (for distress & ocular metrics)
  3. Extract scale-invariant facial expression & temple-region movement features
     suitable for distress-detection model training and real-time inference.
"""

import os
import time
import math
from collections import deque
import cv2
import numpy as np

# Optional MediaPipe Tasks API for 478-point 3D mesh & geometric EAR
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


class VisionTracker:
    """Real-time face, blink, expression, and temple-ROI movement scanner."""

    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def __init__(self, camera_index=0, model_path=None, mp_model_path=None):
        self.camera_index = camera_index
        self.cap = None
        self._last_camera_attempt = 0.0
        self._camera_retry_interval = 4.0
        self._camera_warned = False
        self._read_fail_count = 0

        base_dir = os.path.dirname(os.path.abspath(__file__))
        if model_path is None:
            model_path = os.path.join(base_dir, "models", "face_detection_yunet.onnx")
        if mp_model_path is None:
            mp_model_path = os.path.join(base_dir, "models", "face_landmarker.task")

        self.model_path = model_path
        self.mp_model_path = mp_model_path
        self.detector = None
        self.mp_landmarker = None

        self._init_detector()
        self._init_mediapipe()

        # Eye / gaze / blink state
        self.current_gaze = "CENTER"
        self.blink_detected = False
        self.last_blink_time = 0.0
        self.glance_start_time = 0.0
        self.active_glance = None
        self.gaze_ratio = 0.50
        self.face_detected = False

        # Adaptive open-eye openness/contrast calibration
        self.calibration_samples_required = 25
        self.calibration_samples = []
        self.calibration_complete = False
        self.open_baseline_contrast = 35.0
        self.close_ratio = 0.60
        self.open_ratio = 0.74
        self.contrast_close_thresh = 21.0
        self.contrast_open_thresh = 26.0
        self.last_raw_contrast = 0.0
        self.smoothed_openness = 35.0
        self.eye_openness_ratio = 1.0
        self.eye_squeeze_score = 0.0
        self.baseline_periorbital_energy = 0.0
        self._periorbital_cal_samples = []

        # Geometric EAR thresholds (used when MediaPipe is available)
        self.ear_close_thresh = 0.21
        self.ear_open_thresh = 0.26
        self.current_ear = 0.0
        self.smoothed_ear = 0.30

        # Multi-frame blink state machine
        self.blink_consecutive_frames_req = 2
        self.open_consecutive_frames_req = 2
        self.min_intentional_blink_sec = 0.06
        self.blink_debounce_sec = 0.08

        self.raw_closed_frames = 0
        self.raw_open_frames = 0
        self.is_eye_closed = False
        self.closure_start_time = 0.0
        self.current_blink_duration = 0.0
        self.last_completed_blink_duration = 0.0
        self._blink_timestamps = deque()

        # Expression & temple-region feature state
        self._prev_left_temple_patch = None
        self._prev_right_temple_patch = None
        self._prev_brow_patch = None
        self._prev_nose_patch = None

        self.mouth_width_ratio = 0.0
        self.mouth_asymmetry = 0.0
        self.mouth_nose_ratio = 0.0
        self.head_tilt_deg = 0.0
        self.left_temple_motion = 0.0
        self.right_temple_motion = 0.0
        self.temple_motion_score = 0.0
        self.brow_furrow_score = 0.0
        self.nose_wrinkle_score = 0.0
        self.blink_rate_per_min = 0.0
        self._last_face_time = 0.0

        # Body movement state (restlessness, sudden jerks, guarding)
        self._prev_body_patch = None
        self._calm_body_patch = None
        self._calm_body_samples = []
        self._prev_face_center = None
        self._body_motion_ema = 1.0
        self._body_motion_hist = deque()
        self.body_motion_score = 0.0
        self.body_restlessness = 0.0
        self.body_jerk = 0.0
        self.body_guarding = 0.0
        self.body_state = "CALM"
        self.frame_brightness = 120.0

        # Four simple hand gestures state (exposure-invariant background subtraction in fixed side zones)
        self._gesture_bg = {}  # zone_idx -> (bg_y, bg_ab)
        self._gesture_bg_frames = {}
        self._gesture_hist = deque(maxlen=8)
        self.hand_gesture = "NONE"
        self.hand_gesture_label = "None"
        self.hand_gesture_confidence = 0.0

    def reset_calibration(self):
        """Resets open-eye openness calibration baseline and temple ROI history."""
        self.calibration_samples = []
        self._periorbital_cal_samples = []
        self.calibration_complete = False
        self.open_baseline_contrast = 35.0
        self.baseline_periorbital_energy = 0.0
        self.contrast_close_thresh = max(3.0, self.open_baseline_contrast * self.close_ratio)
        self.contrast_open_thresh = max(4.0, self.open_baseline_contrast * self.open_ratio)
        self.smoothed_openness = self.open_baseline_contrast
        self.eye_openness_ratio = 1.0
        self.eye_squeeze_score = 0.0
        self.nose_wrinkle_score = 0.0
        self.raw_closed_frames = 0
        self.raw_open_frames = 0
        self.is_eye_closed = False
        self.closure_start_time = 0.0
        self.current_blink_duration = 0.0
        self._prev_left_temple_patch = None
        self._prev_right_temple_patch = None
        self._prev_brow_patch = None
        self._prev_nose_patch = None
        self._prev_body_patch = None
        self._calm_body_patch = None
        self._calm_body_samples = []
        self._prev_face_center = None
        self._body_motion_ema = 1.0
        self._body_motion_hist.clear()
        self.body_motion_score = 0.0
        self.body_restlessness = 0.0
        self.body_jerk = 0.0
        self.body_guarding = 0.0
        self.body_state = "CALM"
        self._gesture_bg = {}
        self._gesture_bg_frames = {}
        self._gesture_hist.clear()
        self.hand_gesture = "NONE"
        self.hand_gesture_label = "None"
        self.hand_gesture_confidence = 0.0
        print("[AI] VisionTracker calibration reset.")

    def _update_calibration(self, raw_openness, periorbital_energy=None):
        """Collects open-eye openness samples and adapts thresholds to lighting."""
        if self.calibration_complete:
            if not self.is_eye_closed and raw_openness >= self.contrast_open_thresh:
                self.open_baseline_contrast = 0.98 * self.open_baseline_contrast + 0.02 * raw_openness
                self.contrast_close_thresh = max(3.0, self.open_baseline_contrast * self.close_ratio)
                self.contrast_open_thresh = max(
                    self.contrast_close_thresh + 1.5,
                    self.open_baseline_contrast * self.open_ratio,
                )
                if periorbital_energy is not None and self.baseline_periorbital_energy > 0:
                    self.baseline_periorbital_energy = (
                        0.98 * self.baseline_periorbital_energy + 0.02 * periorbital_energy
                    )
            return

        self.calibration_samples.append(raw_openness)
        if periorbital_energy is not None:
            self._periorbital_cal_samples.append(periorbital_energy)

        if len(self.calibration_samples) >= self.calibration_samples_required:
            sorted_samples = sorted(self.calibration_samples)
            # 70th percentile resists occasional natural blinks during calibration
            open_ref = sorted_samples[int(len(sorted_samples) * 0.70)]
            self.open_baseline_contrast = max(5.0, float(open_ref))
            self.contrast_close_thresh = max(3.0, round(self.open_baseline_contrast * self.close_ratio, 2))
            self.contrast_open_thresh = max(
                self.contrast_close_thresh + 1.5,
                round(self.open_baseline_contrast * self.open_ratio, 2),
            )
            if self._periorbital_cal_samples:
                s_peri = sorted(self._periorbital_cal_samples)
                self.baseline_periorbital_energy = max(1.0, float(s_peri[len(s_peri) // 2]))
            self.calibration_complete = True
            print(
                f"[AI] Calibration complete. Open Baseline: {self.open_baseline_contrast:.1f}, "
                f"Close Thresh: {self.contrast_close_thresh:.1f}, Open Thresh: {self.contrast_open_thresh:.1f}"
            )

    def _init_detector(self):
        """Initializes OpenCV YuNet face detector."""
        if os.path.exists(self.model_path) and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.detector = cv2.FaceDetectorYN.create(
                    self.model_path, "", (320, 240),
                    score_threshold=0.48, nms_threshold=0.3, top_k=1
                )
                print("[AI] YuNet Deep Learning Face & Expression AI Initialized.")
            except Exception as e:
                print(f"[WARN] Could not init YuNet: {e}")
                self.detector = None
        else:
            self.detector = None

    def _init_mediapipe(self):
        """Initializes optional MediaPipe FaceLandmarker for geometric 3D landmarks."""
        if not HAS_MEDIAPIPE:
            print("[AI] MediaPipe not installed; using YuNet landmarks + contrast tracking.")
            self.mp_landmarker = None
            return

        if not os.path.exists(self.mp_model_path):
            print(f"[WARN] MediaPipe model task file not found at {self.mp_model_path}")
            self.mp_landmarker = None
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=self.mp_model_path)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.mp_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            print("[AI] MediaPipe FaceLandmarker (Geometric EAR) Initialized.")
        except Exception as e:
            print(f"[WARN] Could not init MediaPipe FaceLandmarker: {e}")
            self.mp_landmarker = None

    @staticmethod
    def calculate_ear(landmarks_pts):
        """Calculates Eye Aspect Ratio (EAR) from 6 eye points."""
        v1 = math.hypot(landmarks_pts[1][0] - landmarks_pts[5][0], landmarks_pts[1][1] - landmarks_pts[5][1])
        v2 = math.hypot(landmarks_pts[2][0] - landmarks_pts[4][0], landmarks_pts[2][1] - landmarks_pts[4][1])
        h = math.hypot(landmarks_pts[0][0] - landmarks_pts[3][0], landmarks_pts[0][1] - landmarks_pts[3][1])
        if h < 1e-4:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    @staticmethod
    def _extract_norm_patch(gray_frame, x1, y1, x2, y2, size=(28, 28)):
        """Extracts a blurred, brightness-normalized grayscale ROI patch."""
        h, w = gray_frame.shape
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(w, int(x2)), min(h, int(y2))
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            return None, None
        patch = cv2.resize(gray_frame[cy1:cy2, cx1:cx2], size, interpolation=cv2.INTER_AREA)
        patch = cv2.GaussianBlur(patch, (3, 3), 0).astype(np.float32)
        mean_val = float(np.mean(patch))
        if mean_val > 1.0:
            patch = patch - mean_val  # Zero-mean reduces global lighting flicker
        return patch, (cx1, cy1, cx2, cy2)

    @staticmethod
    def _patch_motion(prev_patch, curr_patch):
        """Returns smoothed mean absolute pixel change between consecutive ROI patches."""
        if prev_patch is None or curr_patch is None:
            return 0.0
        return float(np.mean(np.abs(curr_patch - prev_patch)))

    @staticmethod
    def _analyze_eye_roi(gray_frame, ex, ey, iod, head_tilt_deg):
        """
        Extracts a tilt- and scale-normalized eye patch anchored at (ex, ey) and computes:
          - pupil frame coordinates (px, py)
          - horizontal gaze ratio in [0.0, 1.0]
          - lighting-invariant eye openness score (iris aperture + sclera contrast)
          - periorbital corner crease energy (for eye-squeeze detection)
          - eye ROI polygon corners for HUD rendering
        """
        pw, ph = 48, 24
        roi_w = max(16.0, 0.42 * iod)
        scale = pw / roi_w

        M = cv2.getRotationMatrix2D((float(ex), float(ey)), float(head_tilt_deg), float(scale))
        M[0, 2] += (pw * 0.5 - float(ex))
        M[1, 2] += (ph * 0.5 - float(ey))

        patch = cv2.warpAffine(
            gray_frame, M, (pw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)

        # Weighted dark centroid inside inner eye aperture (avoids eyebrow & corner shadows)
        inner_blur = cv2.GaussianBlur(patch[5:19, 9:39], (5, 5), 0)
        p65 = float(np.percentile(inner_blur, 65))
        weights = np.clip(p65 - inner_blur, 0.0, None) ** 2
        w_sum = float(np.sum(weights))
        if w_sum > 1e-3:
            ys, xs = np.mgrid[0:inner_blur.shape[0], 0:inner_blur.shape[1]]
            cx = float(np.sum(xs * weights) / w_sum)
            cy = float(np.sum(ys * weights) / w_sum)
        else:
            _, _, min_loc, _ = cv2.minMaxLoc(inner_blur)
            cx, cy = float(min_loc[0]), float(min_loc[1])

        pupil_px = 9.0 + cx
        pupil_py = 5.0 + cy
        eye_ratio = float(np.clip(cx / max(1.0, inner_blur.shape[1] - 1.0), 0.0, 1.0))

        # Map pupil & ROI box corners back to frame coordinates
        M_inv = cv2.invertAffineTransform(M)
        pupil_x = int(round(M_inv[0, 0] * pupil_px + M_inv[0, 1] * pupil_py + M_inv[0, 2]))
        pupil_y = int(round(M_inv[1, 0] * pupil_px + M_inv[1, 1] * pupil_py + M_inv[1, 2]))

        corners_patch = np.array([[0.0, 0.0], [pw, 0.0], [pw, ph], [0.0, ph]], dtype=np.float32)
        corners_frame = (corners_patch @ M_inv[:, :2].T) + M_inv[:, 2]
        roi_poly = np.round(corners_frame).astype(np.int32)

        # Cue 1: Vertical iris aperture (depth * vertical span of dark iris below upper lid)
        c0 = max(6, int(round(pupil_px)) - 7)
        c1 = min(42, c0 + 14)
        vert_prof = np.mean(patch[:, c0:c1], axis=1)
        lid_ref = max(
            float(np.percentile(np.concatenate([vert_prof[:3], vert_prof[-3:]]), 75)),
            25.0,
        )
        dark_depth = np.clip(lid_ref - vert_prof[4:20], 0.0, None)
        aperture_score = (float(np.mean(dark_depth)) / lid_ref) * 100.0

        # Cue 2: Sclera-iris contrast normalized by local eyelid skin brightness
        skin_ref = max(
            float(np.percentile(np.concatenate([patch[0:3, 6:42].ravel(), patch[21:24, 6:42].ravel()]), 70)),
            25.0,
        )
        mid_band = patch[5:19, 8:40]
        sclera_contrast = (
            (float(np.percentile(mid_band, 90)) - float(np.percentile(mid_band, 15))) / skin_ref
        ) * 100.0

        raw_openness = 0.55 * aperture_score + 0.45 * sclera_contrast

        # Periorbital corner wrinkle/crease energy (rises when squinting/squeezing eyes)
        gx_l = cv2.Sobel(patch[4:20, 0:9], cv2.CV_32F, 1, 0, ksize=3)
        gy_l = cv2.Sobel(patch[4:20, 0:9], cv2.CV_32F, 0, 1, ksize=3)
        gx_r = cv2.Sobel(patch[4:20, 39:48], cv2.CV_32F, 1, 0, ksize=3)
        gy_r = cv2.Sobel(patch[4:20, 39:48], cv2.CV_32F, 0, 1, ksize=3)
        corner_grad = (
            float(np.mean(np.abs(gx_l) + np.abs(gy_l)))
            + float(np.mean(np.abs(gx_r) + np.abs(gy_r)))
        ) * 0.5
        periorbital_energy = (corner_grad / skin_ref) * 100.0

        return {
            "pupil_xy": (pupil_x, pupil_y),
            "eye_ratio": eye_ratio,
            "raw_openness": raw_openness,
            "periorbital_energy": periorbital_energy,
            "roi_poly": roi_poly,
        }

    def start_camera(self, force=False):
        now = time.time()
        if not force and (now - self._last_camera_attempt) < self._camera_retry_interval:
            return False
        self._last_camera_attempt = now

        backends = [cv2.CAP_ANY, cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]
        for api in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(self.camera_index, api)
                if cap is not None and cap.isOpened():
                    self.cap = cap
                    self._camera_warned = False
                    self._read_fail_count = 0
                    return True
                if cap is not None:
                    cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        self.cap = None
        if not self._camera_warned:
            print(f"[WARN] Camera index {self.camera_index} unavailable; using standby preview and retrying every {self._camera_retry_interval:.0f}s.")
            self._camera_warned = True
        return False

    def release(self):
        if self.cap is not None:
            try:
                if self.cap.isOpened():
                    self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._last_camera_attempt = 0.0
        self._read_fail_count = 0

    def process_frame(self, frame=None):
        """Processes a webcam frame and returns (annotated_frame, telemetry_dict)."""
        now = time.time()

        if frame is None:
            if self.cap is None or not self.cap.isOpened():
                if not self.start_camera():
                    return self._generate_synthetic_subject(now)

            ret, frame = self.cap.read()
            if not ret or frame is None:
                self._read_fail_count += 1
                if self._read_fail_count >= 10:
                    self.release()
                    self._last_camera_attempt = now
                return self._generate_synthetic_subject(now)
            self._read_fail_count = 0

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frame_brightness = float(np.mean(gray_full))

        if self.detector is None:
            return self._generate_synthetic_subject(now)

        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)

        raw_openness = None
        face_box_for_body = None
        face_jump_norm = 0.0
        if faces is not None and len(faces) > 0:
            self.face_detected = True
            self._last_face_time = now
            face = faces[0]
            fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])

            # YuNet 5 keypoints: right eye, left eye, nose, right mouth corner, left mouth corner
            re_x, re_y = int(face[4]), int(face[5])
            le_x, le_y = int(face[6]), int(face[7])
            nose_x, nose_y = int(face[8]), int(face[9])
            rm_x, rm_y = int(face[10]), int(face[11])
            lm_x, lm_y = int(face[12]), int(face[13])

            # Face bounding box & keypoint overlays
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 240, 200), 2)
            cv2.putText(
                frame, "SUBJECT TRACKED (YuNet AI)", (fx, max(20, fy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 200), 1
            )
            cv2.circle(frame, (nose_x, nose_y), 3, (255, 200, 0), -1)
            cv2.circle(frame, (rm_x, rm_y), 3, (167, 139, 250), -1)
            cv2.circle(frame, (lm_x, lm_y), 3, (167, 139, 250), -1)
            cv2.line(frame, (rm_x, rm_y), (lm_x, lm_y), (167, 139, 250), 1)

            # Scale-invariant expression metrics
            iod = max(12.0, math.hypot(le_x - re_x, le_y - re_y))
            face_box_for_body = (fx, fy, fw, fh)
            if self._prev_face_center is not None:
                face_jump_norm = math.hypot(nose_x - self._prev_face_center[0], nose_y - self._prev_face_center[1]) / iod
            self._prev_face_center = (nose_x, nose_y)
            mouth_w = math.hypot(lm_x - rm_x, lm_y - rm_y)
            mouth_asym = abs(lm_y - rm_y)
            mouth_mid_y = (lm_y + rm_y) / 2.0

            self.mouth_width_ratio = 0.6 * self.mouth_width_ratio + 0.4 * (mouth_w / iod)
            self.mouth_asymmetry = 0.6 * self.mouth_asymmetry + 0.4 * (mouth_asym / iod)
            self.mouth_nose_ratio = 0.6 * self.mouth_nose_ratio + 0.4 * ((mouth_mid_y - nose_y) / iod)

            # Order eye coordinates by image X (left-most eye vs right-most eye)
            if re_x <= le_x:
                img_l_x, img_l_y = re_x, re_y
                img_r_x, img_r_y = le_x, le_y
            else:
                img_l_x, img_l_y = le_x, le_y
                img_r_x, img_r_y = re_x, re_y

            self.head_tilt_deg = math.degrees(math.atan2(img_r_y - img_l_y, max(1.0, img_r_x - img_l_x)))

            # Temple ROIs (lateral to outer eye corners) & Brow/Glabella ROI
            lt_patch, lt_box = self._extract_norm_patch(
                gray_full,
                img_l_x - 0.58 * iod, img_l_y - 0.25 * iod,
                img_l_x - 0.16 * iod, img_l_y + 0.25 * iod,
            )
            rt_patch, rt_box = self._extract_norm_patch(
                gray_full,
                img_r_x + 0.16 * iod, img_r_y - 0.25 * iod,
                img_r_x + 0.58 * iod, img_r_y + 0.25 * iod,
            )
            eye_mid_x = (img_l_x + img_r_x) / 2.0
            eye_mid_y = (img_l_y + img_r_y) / 2.0
            brow_patch, brow_box = self._extract_norm_patch(
                gray_full,
                eye_mid_x - 0.32 * iod, eye_mid_y - 0.42 * iod,
                eye_mid_x + 0.32 * iod, eye_mid_y - 0.08 * iod,
            )

            if lt_box is not None:
                cv2.rectangle(frame, (lt_box[0], lt_box[1]), (lt_box[2], lt_box[3]), (103, 232, 249), 1)
                m_l = self._patch_motion(self._prev_left_temple_patch, lt_patch)
                self.left_temple_motion = 0.65 * self.left_temple_motion + 0.35 * m_l
                self._prev_left_temple_patch = lt_patch
            if rt_box is not None:
                cv2.rectangle(frame, (rt_box[0], rt_box[1]), (rt_box[2], rt_box[3]), (103, 232, 249), 1)
                m_r = self._patch_motion(self._prev_right_temple_patch, rt_patch)
                self.right_temple_motion = 0.65 * self.right_temple_motion + 0.35 * m_r
                self._prev_right_temple_patch = rt_patch
            if brow_box is not None:
                cv2.rectangle(frame, (brow_box[0], brow_box[1]), (brow_box[2], brow_box[3]), (251, 191, 36), 1)
                # Brow furrow combines crease sharpness (Sobel X gradient) + brow motion
                sobel_x = cv2.Sobel(brow_patch, cv2.CV_32F, 1, 0, ksize=3)
                furrow_energy = float(np.mean(np.abs(sobel_x)))
                brow_motion = self._patch_motion(self._prev_brow_patch, brow_patch)
                self.brow_furrow_score = 0.7 * self.brow_furrow_score + 0.3 * (furrow_energy * 0.4 + brow_motion)
                self._prev_brow_patch = brow_patch

            # Nose-bridge / nasolabial wrinkle ROI (nose wrinkling & upper-lip raise)
            nose_patch, nose_box = self._extract_norm_patch(
                gray_full,
                nose_x - 0.34 * iod, eye_mid_y + 0.08 * iod,
                nose_x + 0.34 * iod, nose_y + 0.14 * iod,
            )
            if nose_box is not None:
                cv2.rectangle(frame, (nose_box[0], nose_box[1]), (nose_box[2], nose_box[3]), (244, 114, 182), 1)
                sobel_y_nose = cv2.Sobel(nose_patch, cv2.CV_32F, 0, 1, ksize=3)
                sobel_x_nose = cv2.Sobel(nose_patch, cv2.CV_32F, 1, 0, ksize=3)
                wrinkle_energy = float(np.mean(np.abs(sobel_y_nose) * 0.7 + np.abs(sobel_x_nose) * 0.3))
                nose_motion = self._patch_motion(self._prev_nose_patch, nose_patch)
                self.nose_wrinkle_score = 0.7 * self.nose_wrinkle_score + 0.3 * (wrinkle_energy * 0.4 + nose_motion)
                self._prev_nose_patch = nose_patch

            self.temple_motion_score = (self.left_temple_motion + self.right_temple_motion) / 2.0

            # Scale- & tilt-normalized Eye ROI + pupil + openness + squeeze extraction
            eye_ratios = []
            eye_openness_vals = []
            peri_energies = []
            for (ex, ey) in [(re_x, re_y), (le_x, le_y)]:
                cv2.circle(frame, (ex, ey), 3, (0, 255, 255), -1)
                eye_info = self._analyze_eye_roi(gray_full, ex, ey, iod, self.head_tilt_deg)
                cv2.polylines(frame, [eye_info["roi_poly"]], True, (0, 220, 255), 1)
                px, py = eye_info["pupil_xy"]
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)

                eye_ratios.append(eye_info["eye_ratio"])
                eye_openness_vals.append(eye_info["raw_openness"])
                peri_energies.append(eye_info["periorbital_energy"])

            if eye_openness_vals:
                raw_openness = sum(eye_openness_vals) / len(eye_openness_vals)
                avg_peri = sum(peri_energies) / len(peri_energies)
                self.last_raw_contrast = raw_openness
                if len(self.calibration_samples) == 0:
                    self.smoothed_openness = raw_openness
                else:
                    self.smoothed_openness = 0.30 * self.smoothed_openness + 0.70 * raw_openness
                self._update_calibration(raw_openness, periorbital_energy=avg_peri)
                self.eye_openness_ratio = self.smoothed_openness / max(1.0, self.open_baseline_contrast)

                narrow_comp = float(np.clip((0.84 - self.eye_openness_ratio) / 0.34, 0.0, 1.0))
                wrinkle_boost = 0.0
                if self.baseline_periorbital_energy > 0:
                    wrinkle_ratio = avg_peri / self.baseline_periorbital_energy
                    wrinkle_boost = float(np.clip((wrinkle_ratio - 1.15) / 0.5, 0.0, 0.35))
                duration_boost = 0.25 if (self.is_eye_closed and self.current_blink_duration >= 0.35) else 0.0
                self.eye_squeeze_score = float(np.clip(0.75 * narrow_comp + wrinkle_boost + duration_boost, 0.0, 1.0))

            if eye_ratios and not self.is_eye_closed:
                avg_eye_ratio = sum(eye_ratios) / len(eye_ratios)
                self.gaze_ratio = self.gaze_ratio * 0.65 + avg_eye_ratio * 0.35

                if self.gaze_ratio > 0.58:
                    detected_gaze = "RIGHT"
                elif self.gaze_ratio < 0.42:
                    detected_gaze = "LEFT"
                else:
                    detected_gaze = "CENTER"

                if detected_gaze != "CENTER":
                    if self.active_glance == detected_gaze:
                        if now - self.glance_start_time > 0.18:
                            self.current_gaze = detected_gaze
                    else:
                        self.active_glance = detected_gaze
                        self.glance_start_time = now
                else:
                    self.active_glance = None
                    self.current_gaze = "CENTER"
        else:
            self.face_detected = False
            self.current_gaze = "CENTER"
            self.eye_squeeze_score = 0.0
            self._prev_left_temple_patch = None
            self._prev_right_temple_patch = None
            self._prev_brow_patch = None
            self._prev_nose_patch = None
            self._prev_face_center = None

        # Optional MediaPipe geometric EAR
        ear_detected = False
        avg_ear = None
        if self.mp_landmarker is not None and self.face_detected:
            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                mp_result = self.mp_landmarker.detect(mp_image)
                if mp_result.face_landmarks and len(mp_result.face_landmarks) > 0:
                    landmarks = mp_result.face_landmarks[0]
                    right_pts = [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in self.RIGHT_EYE_INDICES]
                    left_pts = [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in self.LEFT_EYE_INDICES]
                    avg_ear = (self.calculate_ear(right_pts) + self.calculate_ear(left_pts)) / 2.0
                    self.current_ear = avg_ear
                    self.smoothed_ear = 0.40 * self.smoothed_ear + 0.60 * avg_ear
                    ear_detected = True
                    for pt in right_pts + left_pts:
                        cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, (0, 255, 180), -1)
            except Exception:
                ear_detected = False

        # Instantaneous closure decision
        frame_is_closed = None
        if ear_detected and avg_ear is not None:
            thresh = self.ear_open_thresh if self.is_eye_closed else self.ear_close_thresh
            frame_is_closed = self.smoothed_ear < thresh
        elif raw_openness is not None:
            thresh = self.contrast_open_thresh if self.is_eye_closed else self.contrast_close_thresh
            frame_is_closed = self.smoothed_openness < thresh

        # Multi-frame blink state machine
        if frame_is_closed is True:
            self.raw_closed_frames += 1
            self.raw_open_frames = 0
        elif frame_is_closed is False:
            self.raw_open_frames += 1
            self.raw_closed_frames = 0
        else:
            self.raw_closed_frames = 0
            self.raw_open_frames = 0
            if self.is_eye_closed:
                self.is_eye_closed = False
                self.current_blink_duration = 0.0

        if not self.is_eye_closed:
            if self.raw_closed_frames >= self.blink_consecutive_frames_req:
                if (now - self.last_blink_time) >= self.blink_debounce_sec:
                    self.is_eye_closed = True
                    self.closure_start_time = now
                    self.current_blink_duration = 0.0
        else:
            self.current_blink_duration = max(0.0, now - self.closure_start_time)
            if self.raw_open_frames >= self.open_consecutive_frames_req:
                self.is_eye_closed = False
                closure_dur = max(0.0, now - self.closure_start_time)
                self.last_completed_blink_duration = closure_dur
                self.current_blink_duration = 0.0

                if self.min_intentional_blink_sec <= closure_dur <= 2.5:
                    self._blink_timestamps.append(now)
                self.last_blink_time = now

        # Prune blink timestamps older than 60s
        while self._blink_timestamps and (now - self._blink_timestamps[0]) > 60.0:
            self._blink_timestamps.popleft()
        self.blink_rate_per_min = float(len(self._blink_timestamps))
        self.blink_detected = self.is_eye_closed

        effective_ear = (
            self.smoothed_ear
            if ear_detected
            else (float(np.clip(0.30 * self.eye_openness_ratio, 0.05, 0.45)) if self.face_detected else 0.0)
        )

        # --- BODY MOVEMENT DETECTION (restlessness, sudden jerks, guarding) ---
        self._update_body_movement(frame, gray_full, face_box_for_body, face_jump_norm, now)

        # --- FOUR HAND GESTURES (Open Palm, Closed Fist, One Finger, Two Fingers) ---
        self._update_hand_gestures(frame, face_box_for_body)

        # Draw clean diagnostic HUD on frame
        if self.eye_squeeze_score >= 0.65 and self.is_eye_closed and self.current_blink_duration >= 0.35:
            eye_state_str = "SQUEEZED"
            eye_col = (0, 80, 255)
        elif self.is_eye_closed:
            eye_state_str = "CLOSED"
            eye_col = (0, 120, 255)
        elif self.eye_squeeze_score >= 0.45:
            eye_state_str = "SQUINTING"
            eye_col = (0, 200, 255)
        else:
            eye_state_str = "OPEN"
            eye_col = (0, 255, 160)

        cal_status = "CALIBRATED" if self.calibration_complete else f"CAL {len(self.calibration_samples)}/{self.calibration_samples_required}"
        cv2.putText(frame, f"EYE: {eye_state_str} | GAZE: {self.current_gaze}", (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, eye_col, 2)
        cv2.putText(frame, f"TEMPLE MOTION: {self.temple_motion_score:.2f} | BROW: {self.brow_furrow_score:.2f}",
                    (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (103, 232, 249), 1)
        cv2.putText(frame, f"MOUTH RATIO: {self.mouth_width_ratio:.2f} | ASYM: {self.mouth_asymmetry:.2f}",
                    (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 210, 220), 1)
        cv2.putText(frame, f"STATUS: {cal_status} | BLINKS/MIN: {int(self.blink_rate_per_min)} | SQUEEZE: {self.eye_squeeze_score:.2f}",
                    (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 190, 200), 1)
        body_col = (0, 120, 255) if self.body_state != "CALM" else (140, 175, 190)
        cv2.putText(frame, f"BODY: {self.body_state} (M:{self.body_motion_score:.1f} J:{self.body_jerk:.2f} G:{self.body_guarding:.2f})",
                    (16, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.44, body_col, 1)
        gest_col = (103, 232, 249) if self.hand_gesture != "NONE" else (140, 175, 190)
        cv2.putText(frame, f"GESTURE: {self.hand_gesture} ({self.hand_gesture_confidence:.0%})",
                    (16, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.44, gest_col, 1)

        if self.blink_detected:
            cv2.putText(frame, f"BLINK ({self.current_blink_duration:.2f}s)", (16, 158),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (167, 139, 250), 2)

        disp_dur = self.current_blink_duration if self.is_eye_closed else self.last_completed_blink_duration
        return frame, {
            "camera_connected": True,
            "frame_brightness": round(float(self.frame_brightness), 1),
            "gaze": self.current_gaze,
            "gaze_ratio": round(float(self.gaze_ratio), 3),
            "blink": self.blink_detected,
            "blink_duration": round(float(disp_dur), 3),
            "face_detected": self.face_detected,
            "ear": round(float(effective_ear), 3),
            "eye_contrast": round(float(self.last_raw_contrast), 2),
            "eye_openness": round(float(self.eye_openness_ratio), 3),
            "eye_squeeze": round(float(self.eye_squeeze_score), 3),
            "eye_state": eye_state_str,
            "blink_rate_per_min": round(float(self.blink_rate_per_min), 1),
            "temple_motion": round(float(self.temple_motion_score), 3),
            "left_temple_motion": round(float(self.left_temple_motion), 3),
            "right_temple_motion": round(float(self.right_temple_motion), 3),
            "brow_furrow": round(float(self.brow_furrow_score), 3),
            "nose_wrinkle": round(float(self.nose_wrinkle_score), 3),
            "mouth_width_ratio": round(float(self.mouth_width_ratio), 3),
            "mouth_asymmetry": round(float(self.mouth_asymmetry), 3),
            "mouth_nose_ratio": round(float(self.mouth_nose_ratio), 3),
            "head_tilt_deg": round(float(self.head_tilt_deg), 2),
            "body_motion": round(float(self.body_motion_score), 3),
            "body_restlessness": round(float(self.body_restlessness), 3),
            "body_jerk": round(float(self.body_jerk), 3),
            "body_guarding": round(float(self.body_guarding), 3),
            "body_state": self.body_state,
            "hand_gesture": self.hand_gesture,
            "hand_gesture_label": self.hand_gesture_label,
            "hand_gesture_confidence": round(float(self.hand_gesture_confidence), 2),
            "timestamp": now,
        }

    GESTURE_LABELS = {
        "NONE": "None",
        "OPEN_PALM": "✋ Help / Attention",
        "TWO_FINGERS": "✌️ Water / Comfort",
        "ONE_FINGER": "☝️ Need Check",
        "CLOSED_FIST": "✊ Urgent / Pain",
    }

    @staticmethod
    def _classify_hand_contour(cnt, binary_roi):
        """Classifies a segmented hand contour (with automatic wrist cutoff) into 4 gestures."""
        area = float(cv2.contourArea(cnt))
        if area < 350.0:
            return "NONE"

        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 14 or bh < 18:
            return "NONE"

        # Trim forearm/wrist below the palm using distance transform palm center
        sub_mask = np.zeros_like(binary_roi)
        cv2.drawContours(sub_mask, [cnt], -1, 255, -1)
        crop_src = sub_mask[by : by + bh, bx : bx + bw]
        dist = cv2.distanceTransform(crop_src, cv2.DIST_L2, 3)
        _, max_r, _, max_loc = cv2.minMaxLoc(dist)
        if max_r >= 6.0 and bh > 2.6 * max_r:
            cut_y = min(bh, int(round(max_loc[1] + 1.45 * max_r)))
            if cut_y >= int(2.0 * max_r):
                trimmed = crop_src.copy()
                trimmed[cut_y:, :] = 0
                t_cnts, _ = cv2.findContours(trimmed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if t_cnts:
                    cnt = max(t_cnts, key=cv2.contourArea)
                    area = float(cv2.contourArea(cnt))
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    sub_mask = trimmed
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    crop_src = sub_mask[by : by + bh, bx : bx + bw]

        if area < 350.0 or bw < 14 or bh < 16:
            return "NONE"

        hull_pts = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull_pts))
        if hull_area <= 1.0:
            return "NONE"

        solidity = area / hull_area
        aspect = bw / float(bh)

        # Count sharp V-shaped finger valleys in upper 78% of hand box
        valleys = 0
        try:
            pts = cnt.reshape(-1, 2)
            hull_idx = cv2.convexHull(cnt, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(cnt, hull_idx)
                if defects is not None:
                    min_depth = 0.11 * max(bw, bh)
                    for s, e, f, d in defects.reshape(-1, 4):
                        depth = d / 256.0
                        if depth < min_depth:
                            continue
                        start = pts[int(s)]
                        end = pts[int(e)]
                        far = pts[int(f)]
                        if far[1] > by + 0.80 * bh:
                            continue
                        a = math.hypot(float(end[0] - start[0]), float(end[1] - start[1]))
                        b = math.hypot(float(far[0] - start[0]), float(far[1] - start[1]))
                        c = math.hypot(float(end[0] - far[0]), float(end[1] - far[1]))
                        if b * c <= 1e-4:
                            continue
                        cos_ang = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2.0 * b * c)))
                        angle = math.degrees(math.acos(cos_ang))
                        if angle < 102.0:
                            valleys += 1
        except Exception:
            valleys = 0

        # Top-quarter vs middle-half width ratio distinguishes 1 raised finger from closed fist
        top_slice = crop_src[: max(1, bh // 4), :]
        mid_slice = crop_src[max(0, bh // 3) : min(bh, (2 * bh) // 3), :]
        top_cols = np.where(np.any(top_slice > 0, axis=0))[0]
        mid_cols = np.where(np.any(mid_slice > 0, axis=0))[0]
        top_w = float(top_cols[-1] - top_cols[0] + 1) if len(top_cols) > 0 else float(bw)
        mid_w = float(mid_cols[-1] - mid_cols[0] + 1) if len(mid_cols) > 0 else float(bw)
        top_w_ratio = top_w / max(mid_w, 1.0)

        if valleys >= 3 and 0.36 <= solidity <= 0.89:
            return "OPEN_PALM"
        if valleys in (1, 2) and solidity <= 0.89 and aspect <= 1.10:
            return "TWO_FINGERS"
        if valleys == 0 and solidity < 0.86 and (top_w_ratio < 0.62 or aspect < 0.64):
            return "ONE_FINGER"
        if valleys == 0 and solidity >= 0.78 and 0.48 <= aspect <= 1.48:
            return "CLOSED_FIST"
        return "NONE"

    def _update_hand_gestures(self, frame, face_box):
        """Detects 4 simple gestures in fixed side zones via exposure-invariant background subtraction."""
        h, w, _ = frame.shape
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab).astype(np.float32)
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)

        side_zones = [
            (12, max(12, int(0.16 * h)), max(48, int(0.32 * w)), min(h - 12, int(0.88 * h))),
            (min(w - 48, int(0.68 * w)), max(12, int(0.16 * h)), w - 12, min(h - 12, int(0.88 * h))),
        ]

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        best_gesture = "NONE"
        best_area = 0.0
        best_draw = None
        fallback_draw = None

        for idx, (gx1, gy1, gx2, gy2) in enumerate(side_zones):
            if (gx2 - gx1) < 40 or (gy2 - gy1) < 48:
                continue

            cv2.rectangle(frame, (gx1, gy1), (gx2 - 1, gy2 - 1), (55, 70, 82), 1)
            cv2.putText(frame, "HAND ZONE", (gx1 + 6, gy1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 115, 130), 1)

            z_gray = gray[gy1:gy2, gx1:gx2]
            z_ab = lab[gy1:gy2, gx1:gx2, 1:3]

            bg_entry = self._gesture_bg.get(idx)
            if bg_entry is None or bg_entry[0].shape != z_gray.shape:
                self._gesture_bg[idx] = (z_gray.copy(), z_ab.copy())
                self._gesture_bg_frames[idx] = 1
                continue

            bg_gray, bg_ab = bg_entry
            if self._gesture_bg_frames.get(idx, 0) < 10:
                self._gesture_bg[idx] = (0.8 * bg_gray + 0.2 * z_gray, 0.8 * bg_ab + 0.2 * z_ab)
                self._gesture_bg_frames[idx] = self._gesture_bg_frames.get(idx, 0) + 1
                continue

            # Exposure-compensated luminance delta + exposure-invariant Lab chroma delta
            delta_y = z_gray - bg_gray
            exp_shift = float(np.median(delta_y))
            fg_y = np.abs(delta_y - exp_shift)
            fg_ab = np.max(np.abs(z_ab - bg_ab), axis=2)

            raw_fg = ((fg_y > 16.0) | (fg_ab > 13.0) | ((fg_y > 10.0) & (fg_ab > 8.0))).astype(np.uint8) * 255

            # Mask out face box if user leans sideways into a hand zone
            if face_box is not None:
                fx, fy, fw, fh = face_box
                ix1 = max(0, int(fx - 0.08 * fw) - gx1)
                iy1 = max(0, int(fy - 0.08 * fh) - gy1)
                ix2 = min(gx2 - gx1, int(fx + 1.08 * fw) - gx1)
                iy2 = min(gy2 - gy1, int(fy + 1.08 * fh) - gy1)
                if ix2 > ix1 and iy2 > iy1:
                    raw_fg[iy1:iy2, ix1:ix2] = 0

            mask = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

            roi_area = float((gx2 - gx1) * (gy2 - gy1))
            fg_frac = float(np.count_nonzero(mask)) / max(roi_area, 1.0)

            # Adapt background when zone is empty or overwhelmingly shifted; freeze while holding hand
            if fg_frac < 0.025:
                self._gesture_bg[idx] = (0.97 * bg_gray + 0.03 * z_gray, 0.97 * bg_ab + 0.03 * z_ab)
                continue
            elif fg_frac > 0.62:
                self._gesture_bg[idx] = (0.90 * bg_gray + 0.10 * z_gray, 0.90 * bg_ab + 0.10 * z_ab)
                continue

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            sorted_cnts = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
            for cnt in sorted_cnts:
                area = float(cv2.contourArea(cnt))
                if area < max(450.0, 0.03 * roi_area) or area > 0.62 * roi_area:
                    continue
                if fallback_draw is None:
                    fallback_draw = (gx1, gy1, gx2, gy2, cnt)
                g = self._classify_hand_contour(cnt, mask)
                if g != "NONE" and area > best_area:
                    best_area = area
                    best_gesture = g
                    best_draw = (gx1, gy1, gx2, gy2, cnt)
                    break

        self._gesture_hist.append(best_gesture)

        # Majority vote over recent frames prevents fleeting false positives
        counts = {}
        for g in self._gesture_hist:
            if g != "NONE":
                counts[g] = counts.get(g, 0) + 1

        if counts:
            top_g, top_cnt = max(counts.items(), key=lambda kv: kv[1])
            conf = top_cnt / float(len(self._gesture_hist))
            if top_cnt >= 4:
                self.hand_gesture = top_g
                self.hand_gesture_label = self.GESTURE_LABELS.get(top_g, top_g)
                self.hand_gesture_confidence = conf
            else:
                self.hand_gesture = "NONE"
                self.hand_gesture_label = "None"
                self.hand_gesture_confidence = conf * 0.5
        else:
            self.hand_gesture = "NONE"
            self.hand_gesture_label = "None"
            self.hand_gesture_confidence = 0.0

        draw_target = best_draw or fallback_draw
        if draw_target is not None:
            gx1, gy1, gx2, gy2, cnt = draw_target
            box_col = (103, 232, 249) if best_draw is not None else (120, 140, 155)
            cv2.rectangle(frame, (gx1, gy1), (gx2 - 1, gy2 - 1), box_col, 1)
            shifted_cnt = cnt.reshape(-1, 1, 2) + np.array([[[gx1, gy1]]], dtype=np.int32)
            cv2.drawContours(frame, [shifted_cnt], -1, (167, 139, 250), 2)
            if self.hand_gesture != "NONE":
                cv2.putText(frame, self.hand_gesture, (gx1 + 6, max(28, gy1 + 30)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (103, 232, 249), 2)

    def _update_body_movement(self, frame, gray_full, face_box, face_jump_norm, now):
        """Tracks upper-body restlessness, sudden jerks, and asymmetric guarding posture."""
        h, w = gray_full.shape
        if face_box is not None:
            fx, fy, fw, fh = face_box
            bx1 = max(0, int(fx - 1.15 * fw))
            bx2 = min(w, int(fx + 2.15 * fw))
            by1 = min(h - 1, int(fy + 1.05 * fh))
            by2 = h
        else:
            bx1, by1, bx2, by2 = int(w * 0.12), int(h * 0.25), int(w * 0.88), h

        if (bx2 - bx1) < 24 or (by2 - by1) < 24:
            self.body_motion_score = 0.85 * self.body_motion_score
            self.body_restlessness = 0.90 * self.body_restlessness
            self.body_jerk = 0.90 * self.body_jerk
            self.body_guarding = 0.90 * self.body_guarding
            self.body_state = "CALM"
            return

        body_patch, body_box = self._extract_norm_patch(gray_full, bx1, by1, bx2, by2, size=(64, 48))
        if body_patch is None:
            return

        raw_motion = self._patch_motion(self._prev_body_patch, body_patch)
        self._prev_body_patch = body_patch

        # Learn calm body posture template during initial calibration frames
        if self._calm_body_patch is None:
            if raw_motion < 3.5:
                self._calm_body_samples.append(body_patch)
                if len(self._calm_body_samples) >= 15:
                    self._calm_body_patch = np.median(np.stack(self._calm_body_samples, axis=0), axis=0).astype(np.float32)
        elif raw_motion < 1.8 and self.body_guarding < 0.25:
            self._calm_body_patch = 0.99 * self._calm_body_patch + 0.01 * body_patch

        combined_motion = raw_motion + face_jump_norm * 14.0
        self.body_motion_score = 0.60 * self.body_motion_score + 0.40 * combined_motion

        # 1. Sudden jerk (sharp motion or head-position spike relative to baseline)
        jerk_thresh = max(6.8, 3.0 * max(1.5, self._body_motion_ema))
        instant_jerk = 0.0
        if raw_motion > jerk_thresh or face_jump_norm > 0.25:
            instant_jerk = float(np.clip(max((raw_motion - jerk_thresh) / 6.0, (face_jump_norm - 0.20) / 0.30), 0.35, 1.0))
        self.body_jerk = max(self.body_jerk * 0.92, instant_jerk)
        if raw_motion < jerk_thresh:
            self._body_motion_ema = 0.92 * self._body_motion_ema + 0.08 * raw_motion

        # 2. Restlessness (sustained fidgeting/shifting over rolling 3.5s window)
        self._body_motion_hist.append((now, combined_motion))
        while self._body_motion_hist and (now - self._body_motion_hist[0][0]) > 3.5:
            self._body_motion_hist.popleft()
        if len(self._body_motion_hist) >= 6:
            vals = [v for _, v in self._body_motion_hist]
            mean_m = float(sum(vals) / len(vals))
            active_frac = float(sum(1 for v in vals if v > 3.0) / len(vals))
            restless_raw = float(np.clip(((mean_m - 2.2) / 4.2) * 0.65 + max(0.0, active_frac - 0.25) * 0.85, 0.0, 1.0))
            self.body_restlessness = 0.70 * self.body_restlessness + 0.30 * restless_raw
        else:
            self.body_restlessness = 0.85 * self.body_restlessness

        # 3. Guarding (sustained asymmetric posture shift / clutching while holding still)
        guard_raw = 0.0
        if self._calm_body_patch is not None and face_box is not None:
            left_diff = float(np.mean(np.abs(body_patch[:, :32] - self._calm_body_patch[:, :32])))
            right_diff = float(np.mean(np.abs(body_patch[:, 32:] - self._calm_body_patch[:, 32:])))
            asym_shift = abs(left_diff - right_diff)
            if asym_shift > 7.5 and raw_motion < 2.6:
                guard_raw = float(np.clip((asym_shift - 7.5) / 10.0, 0.0, 1.0))
        self.body_guarding = 0.85 * self.body_guarding + 0.15 * guard_raw

        if self.body_jerk >= 0.55:
            self.body_state = "SUDDEN JERK"
            box_col = (0, 90, 255)
        elif self.body_guarding >= 0.45:
            self.body_state = "GUARDING"
            box_col = (0, 190, 255)
        elif self.body_restlessness >= 0.42:
            self.body_state = "RESTLESS"
            box_col = (0, 200, 255)
        else:
            self.body_state = "CALM"
            box_col = (90, 115, 130)

        if body_box is not None:
            cv2.rectangle(frame, (body_box[0], body_box[1]), (body_box[2], body_box[3]), box_col, 1)

    def _generate_synthetic_subject(self, now):
        """Generates a synthetic face preview when no physical webcam is available."""
        frame = np.zeros((360, 480, 3), dtype=np.uint8)
        frame[:, :] = (16, 18, 24)

        cv2.ellipse(frame, (240, 180), (105, 135), 0, 0, 360, (55, 70, 85), 2)
        cycle = int(now * 1.4) % 8
        offset_x = -12 if cycle in (1, 2) else (12 if cycle in (5, 6) else 0)
        sim_gaze = "LEFT" if offset_x < 0 else ("RIGHT" if offset_x > 0 else "CENTER")

        for eye_x in (190, 290):
            cv2.ellipse(frame, (eye_x, 160), (26, 13), 0, 0, 360, (190, 200, 210), -1)
            cv2.circle(frame, (eye_x + offset_x, 160), 8, (30, 35, 45), -1)
            cv2.circle(frame, (eye_x + offset_x, 160), 3, (103, 232, 249), -1)

        # Highlight temple scan zones
        cv2.rectangle(frame, (128, 138), (156, 182), (103, 232, 249), 1)
        cv2.rectangle(frame, (324, 138), (352, 182), (103, 232, 249), 1)
        cv2.line(frame, (210, 245), (270, 245), (167, 139, 250), 2)

        cv2.putText(frame, "EXPRESSION & TEMPLE SCANNER [NO WEBCAM]", (18, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (103, 232, 249), 1)
        cv2.putText(frame, "Connect a webcam for live facial & temple scanning", (18, 338),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 145, 160), 1)

        return frame, {
            "camera_connected": False,
            "frame_brightness": 0.0,
            "gaze": sim_gaze,
            "gaze_ratio": round(0.50 + (offset_x / 50.0), 3),
            "blink": False,
            "blink_duration": 0.0,
            "face_detected": False,
            "ear": 0.0,
            "eye_contrast": 0.0,
            "eye_openness": 1.0,
            "eye_squeeze": 0.0,
            "eye_state": "NO_FACE",
            "blink_rate_per_min": 0.0,
            "temple_motion": 0.0,
            "left_temple_motion": 0.0,
            "right_temple_motion": 0.0,
            "brow_furrow": 0.0,
            "nose_wrinkle": 0.0,
            "mouth_width_ratio": 0.0,
            "mouth_asymmetry": 0.0,
            "mouth_nose_ratio": 0.0,
            "head_tilt_deg": 0.0,
            "body_motion": 0.0,
            "body_restlessness": 0.0,
            "body_jerk": 0.0,
            "body_guarding": 0.0,
            "body_state": "NO_CAM",
            "hand_gesture": "NONE",
            "hand_gesture_label": "None",
            "hand_gesture_confidence": 0.0,
            "timestamp": now,
        }
