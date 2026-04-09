import base64
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from loguru import logger
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# MediaPipe landmark index for wrist
_WRIST = 0
# Fingertip landmark indices
FINGERTIP_INDICES = [4, 8, 12, 16, 20]

# Palm landmark used for inter-hand distance (middle-finger MCP = palm centre)
_PALM_LM = 9

_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite"
)


def _ensure_model(path: Path, url: str) -> None:
    if not path.exists():
        logger.info(f"Downloading model → {path} ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
        logger.info(f"Downloaded {path.name} ({path.stat().st_size // 1024} KB)")


class HandTracker:
    """Wraps OpenCV + MediaPipe Tasks API into a single synchronous
    frame-processing call suitable for executor offloading."""

    def __init__(self) -> None:
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera 0")

        # Download model files if not present
        hand_model = Path("models/hand_landmarker.task")
        seg_model  = Path("models/selfie_segmenter.tflite")
        _ensure_model(hand_model, _HAND_MODEL_URL)
        _ensure_model(seg_model,  _SEG_MODEL_URL)

        # HandLandmarker — detect up to 2 hands for clap detection
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._hands = mp_vision.HandLandmarker.create_from_options(hand_opts)

        # Selfie segmenter — confidence mask (0.0–1.0 per pixel, person channel)
        seg_opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(seg_model)),
            running_mode=mp_vision.RunningMode.VIDEO,
            output_confidence_masks=True,
        )
        self._seg = mp_vision.ImageSegmenter.create_from_options(seg_opts)

        # Monotonic start so timestamps are always positive and increasing
        self._t0_ms = int(time.monotonic() * 1000)

        # 3-frame wrist velocity history
        self._wrist_history: deque[list[float]] = deque(maxlen=3)

        logger.info("HandTracker ready — 1280×720, 2-hand tracking enabled")

    # ──────────────────────────────────────────────────────────────────────────
    def get_frame_data(self) -> Optional[dict]:
        """Read one frame → full JSON payload, or None on read failure."""
        ret, frame = self.cap.read()
        if not ret:
            logger.warning("cap.read() failed — skipping frame")
            return None

        # Strictly increasing timestamp required by VIDEO running mode
        ts_ms = int(time.monotonic() * 1000) - self._t0_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # ── Video thumbnail for browser background ────────────────────────────
        small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        ok_jpg, jpg_buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
        frame_b64 = base64.b64encode(jpg_buf.tobytes()).decode() if ok_jpg else ""

        # ── Hand landmarks (up to 2 hands) ────────────────────────────────────
        hand_result = self._hands.detect_for_video(mp_image, ts_ms)
        all_landmarks: list[list[list[float]]] = []
        if hand_result.hand_landmarks:
            for hand_lms in hand_result.hand_landmarks:
                all_landmarks.append([[lm.x, lm.y, lm.z] for lm in hand_lms])

        landmarks  = all_landmarks[0] if all_landmarks else []
        index_tip  = landmarks[8] if landmarks else [0.5, 0.5, 0.0]

        # ── Wrist velocity (primary hand) ─────────────────────────────────────
        if landmarks:
            w = landmarks[_WRIST][:3]
            self._wrist_history.append(w)
            if len(self._wrist_history) == 3:
                delta = np.array(self._wrist_history[-1]) - np.array(self._wrist_history[0])
                wrist_velocity = delta.tolist()
            else:
                wrist_velocity = [0.0, 0.0, 0.0]
        else:
            self._wrist_history.clear()
            wrist_velocity = [0.0, 0.0, 0.0]

        # ── Inter-hand distance (raw data — clap detection runs in frontend) ───
        inter_hand_dist = 1.0
        n_hands = len(all_landmarks)
        if n_hands >= 2:
            p1 = all_landmarks[0][_PALM_LM]
            p2 = all_landmarks[1][_PALM_LM]
            inter_hand_dist = float(
                ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5
            )

        # ── Segmentation mask ─────────────────────────────────────────────────
        # confidence_masks[1] = person channel (0.0–1.0)
        mask_b64 = ""
        try:
            seg_result = self._seg.segment_for_video(mp_image, ts_ms)
            if seg_result.confidence_masks and len(seg_result.confidence_masks) > 1:
                person_mask = seg_result.confidence_masks[1].numpy_view()
                binary = (person_mask > 0.5).astype(np.uint8) * 255
                resized = cv2.resize(binary, (320, 240), interpolation=cv2.INTER_LINEAR)
                ok_png, buf = cv2.imencode(".png", resized)
                if ok_png:
                    mask_b64 = base64.b64encode(buf.tobytes()).decode()
        except Exception as e:
            logger.debug(f"Segmentation skipped: {e}")

        return {
            "landmarks":       landmarks,
            "all_landmarks":   all_landmarks,
            "index_tip":       index_tip,
            "wrist_velocity":  wrist_velocity,
            "inter_hand_dist": round(inter_hand_dist, 4),
            "mask_b64":        mask_b64,
            "frame_b64":       frame_b64,
        }

    def release(self) -> None:
        self.cap.release()
        self._hands.close()
        self._seg.close()
        logger.info("HandTracker released")
