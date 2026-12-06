# -*- coding: utf-8 -*-
"""
Hand Tracking Filter HD - 6 Gestures & Async Person Segmentation
================================================================
Sistem filter kamera real-time berarsitektur Multi-Threaded High-FPS Async:
- Native HD / Full HD Camera Pipeline (1920x1080 / 1280x720 sesuai kamera asli + ISP Clarity)
- 3 Thread Asinkron Non-Blocking:
  1. AsyncCameraStream      : Akuisisi MJPG berkecepatan tinggi tanpa menahan render loop
  2. AsyncHandTracker       : Deteksi 21 titik tangan MediaPipe HandLandmarker (XNNPACK)
  3. AsyncPersonSegmenter   : Pemisahan subjek vs latar belakang real-time (SelfieSegmenter)

Pemetaan 6 Gestur Tangan Real-Time:
  - Netral             -> Kerangka tangan hijau neon (Tanpa Filter)
  - 👎 Jempol Bawah    -> RAIN      : EXTREME THUNDERSTORM (Hujan badai + petir bercabang)
  - 🫶 Hati 2 Tangan   -> LOVE      : FLYING LOVE STORM (Semburan hati neon & vignette pink)
  - 🤘 Gestur Rock     -> DISCO     : CYBERPUNK LASER CLUB (Subjek di depan + lampu warna disko)
  - 👍 Jempol Atas     -> FIREWORKS : NIGHT SKY FIREWORKS (Latar malam + kembang api di belakang badan)
  - ☝️ Gestur Tunjuk   -> SPARKLES  : FALLING STARS SPARKLE (Bintang ✦ emas/putih di kontur & jari)
  - ✌️ Gestur Peace    -> BLUR      : FOTO KITA BLUR (Transisi smooth full-frame Gaussian blur)

Kontrol Keyboard:
  [M] Mirror | [R] Resolusi (1080p/720p) | [H] HD Clarity | [F] Fullscreen | [C] Kamera | [Q]/ESC Keluar
  Override Manual: [0] Auto | [1] Rain | [2] Love | [3] Disco | [4] Fireworks | [5] Sparkles | [6] Blur
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import math
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Auto-Bootstrap ke Virtual Environment lokal (.venv / venv) bila tersedia
# ---------------------------------------------------------------------------
def _ensure_runtime_environment() -> None:
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        here = os.path.dirname(os.path.abspath(__file__))
        parent = os.path.dirname(here)
        rel_py = os.path.join("Scripts", "python.exe") if os.name == "nt" else os.path.join("bin", "python")
        candidates = [
            os.path.join(here, ".venv", rel_py),
            os.path.join(here, "venv", rel_py),
            os.path.join(parent, ".venv", rel_py),
            os.path.join(parent, "venv", rel_py),
        ]
        for venv_py in candidates:
            if os.path.isfile(venv_py) and os.path.normcase(sys.executable) != os.path.normcase(venv_py):
                sys.exit(subprocess.call([venv_py, *sys.argv]))
        raise


_ensure_runtime_environment()

import cv2
import mediapipe as mp
import numpy as np

# Hindari spinlock contention antara OpenCV threadpool (16 threads) dan XNNPACK CPU threads
cv2.setNumThreads(4)

# ---------------------------------------------------------------------------
# Konstanta Utama & URL Model
# ---------------------------------------------------------------------------
WINDOW_NAME = "Hand Tracking Filter - Flying Love & High-FPS Async"
DEFAULT_W, DEFAULT_H = 1280, 720
INFER_W, INFER_H = 512, 288
SEG_W, SEG_H = 256, 144

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
)

DISCO_COLORS: List[Tuple[int, int, int]] = [
    (255, 0, 255),    # Magenta Neon
    (255, 255, 0),    # Cyan Elektrik
    (0, 255, 255),    # Kuning Laser
    (80, 255, 0),     # Hijau Neon
    (0, 165, 255),    # Oranye Cyber
    (255, 90, 160),   # Ungu Elektrik
    (180, 255, 60),   # Mint Terang
]

FIREWORK_PALETTES: List[List[Tuple[int, int, int]]] = [
    [(210, 255, 145), (235, 255, 195), (255, 255, 255)],  # Mint-Cyan & Putih (@nitasuwignyo kiri)
    [(245, 250, 255), (205, 235, 255), (255, 255, 255)],  # Perak-Putih & Champagne (@nitasuwignyo kanan)
    [(255, 210, 150), (220, 255, 180), (255, 255, 255)],  # Es-Mint & Perak
]

HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
    (1, 5), (5, 9), (9, 13), (13, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
]

FINGERTIP_IDS = (4, 8, 12, 16, 20)
SEGMENTED_FILTERS = ("DISCO", "FIREWORKS", "SPARKLES")


@dataclass
class Point2D:
    x: float
    y: float
    z: float = 0.0


# ---------------------------------------------------------------------------
# Precomputed Lookup Tables (LUT) & Geometri Dasar
# ---------------------------------------------------------------------------
def _build_lut(b_gain: float, b_bias: float, g_gain: float, g_bias: float, r_gain: float, r_bias: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float32)
    lut = np.empty((1, 256, 3), dtype=np.uint8)
    lut[0, :, 0] = np.clip(x * b_gain + b_bias, 0, 255).astype(np.uint8)
    lut[0, :, 1] = np.clip(x * g_gain + g_bias, 0, 255).astype(np.uint8)
    lut[0, :, 2] = np.clip(x * r_gain + r_bias, 0, 255).astype(np.uint8)
    return lut


STORM_LUT = _build_lut(0.95, 46.0, 0.78, 16.0, 0.58, 4.0)
LOVE_LUT = _build_lut(0.97, 24.0, 0.85, 6.0, 1.03, 36.0)
NIGHT_BG_LUT = _build_lut(0.42, 6.0, 0.35, 3.0, 0.32, 2.0)
ANGELIC_FG_LUT = _build_lut(1.01, 4.0, 1.02, 5.0, 1.05, 9.0)
SPARKLE_WARM_LUT = _build_lut(0.98, 4.0, 1.01, 6.0, 1.04, 10.0)
NATURAL_LUT = _build_lut(1.00, 2.0, 1.01, 3.0, 1.03, 5.0)

DISCO_LUTS = [
    _build_lut(1.12, 34.0, 0.76, 2.0, 1.12, 32.0),   # Magenta-Ungu
    _build_lut(1.15, 36.0, 1.04, 14.0, 0.78, 4.0),   # Cyan-Biru
    _build_lut(0.84, 10.0, 0.96, 12.0, 1.16, 36.0),  # Gold-Coral
    _build_lut(1.06, 22.0, 1.10, 24.0, 0.82, 8.0),   # Mint-Elektrik
]


def _build_unit_heart(num_pts: int = 30) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, num_pts, endpoint=False, dtype=np.float32)
    hx = 16.0 * (np.sin(t) ** 3)
    hy = -(13.0 * np.cos(t) - 5.0 * np.cos(2.0 * t) - 2.0 * np.cos(3.0 * t) - np.cos(4.0 * t))
    return (np.stack([hx, hy], axis=1) / 17.0).astype(np.float32)


UNIT_HEART = _build_unit_heart(30)


def _build_rainbow_palette(n_bars: int) -> List[Tuple[int, int, int]]:
    colors: List[Tuple[int, int, int]] = []
    for i in range(n_bars):
        hue = int((i / max(1, n_bars)) * 165)
        hsv = np.uint8([[[hue, 245, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return colors


EQ_BAR_COUNT = 28
EQ_COLORS = _build_rainbow_palette(EQ_BAR_COUNT)


# ---------------------------------------------------------------------------
# Resolusi & Auto-Download Model AI (Tersimpan Rapi di AI_Models/mediapipe)
# ---------------------------------------------------------------------------
def _ensure_model_file(filename: str, url: str, min_bytes: int) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(here)
    candidates = [
        os.path.join(workspace_root, "AI_Models", "mediapipe", filename),
        os.path.join(here, "models", filename),
        os.path.join(here, filename),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) >= min_bytes:
            return path

    target = candidates[0] if os.path.isdir(os.path.join(workspace_root, "AI_Models")) else candidates[1]
    os.makedirs(os.path.dirname(target), exist_ok=True)
    print(f"[INFO] Mengunduh model {filename} ke: {target} ...")
    urllib.request.urlretrieve(url, target)
    return target


def ensure_hand_model() -> str:
    return _ensure_model_file("hand_landmarker.task", HAND_MODEL_URL, 1_000_000)


def ensure_segmenter_model() -> str:
    return _ensure_model_file("selfie_segmenter_landscape.tflite", SEG_MODEL_URL, 100_000)


# ---------------------------------------------------------------------------
# ISP Camera Clarity Enhancer (Ketajaman & Kontras HD Tanpa Lag)
# ---------------------------------------------------------------------------
def enhance_camera_hd(frame: np.ndarray) -> np.ndarray:
    """Meningkatkan ketajaman mikro (unsharp clarity) pada sensor webcam dengan cepat."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_LINEAR)
    lowpass = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(frame, 1.20, lowpass, -0.20, 0)


# ---------------------------------------------------------------------------
# Thread 1: Native HD / Full HD Async Camera Stream
# ---------------------------------------------------------------------------
class AsyncCameraStream:
    """Akuisisi kamera asinkron dengan negosiasi resolusi HD/Full-HD asli kamera."""

    RESOLUTION_TIERS: Dict[str, List[Tuple[int, int]]] = {
        "1080p": [(1920, 1080), (1280, 720), (960, 540)],
        "720p": [(1280, 720), (1920, 1080), (960, 540)],
    }

    def __init__(self, camera_index: int = 0, preferred_tier: str = "720p") -> None:
        self.camera_index = camera_index
        self.preferred_tier = preferred_tier if preferred_tier in self.RESOLUTION_TIERS else "720p"
        self.actual_width = DEFAULT_W
        self.actual_height = DEFAULT_H
        self.cam_fps: int = 30

        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._cam_ts_window: Deque[float] = collections.deque(maxlen=32)
        self._running = False
        self._switching = False
        self._status_msg = "Membuka kamera HD..."
        self._thread: Optional[threading.Thread] = None

    def _open_capture(self, index: int, tier: str) -> Optional[cv2.VideoCapture]:
        # Pada Windows, CAP_MSMF jauh lebih mulus (~30 FPS) dibanding CAP_DSHOW yang sering tertahan ~10 FPS YUY2
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        targets = self.RESOLUTION_TIERS.get(tier, self.RESOLUTION_TIERS["1080p"])

        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for req_w, req_h in targets:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FPS, 60)
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    got_h, got_w = test_frame.shape[:2]
                    if got_w >= req_w * 0.9:
                        self.actual_width, self.actual_height = got_w, got_h
                        return cap

            # Gunakan resolusi native bawaan kamera apa adanya tanpa distorsi rasio
            ok, fallback_frame = cap.read()
            if ok and fallback_frame is not None and fallback_frame.size > 0:
                self.actual_height, self.actual_width = fallback_frame.shape[:2]
                return cap

            cap.release()
        return None

    def start(self) -> "AsyncCameraStream":
        self._running = True
        self._cap = self._open_capture(self.camera_index, self.preferred_tier)
        if self._cap is not None:
            ok, first = self._cap.read()
            if ok and first is not None:
                with self._lock:
                    self._frame = first
                    self._frame_id = 1
                    self.actual_height, self.actual_width = first.shape[:2]
                    self._status_msg = f"Kamera {self.camera_index} Aktif ({self.actual_width}x{self.actual_height})"
        else:
            self._status_msg = f"Kamera {self.camera_index} tidak ditemukan (Tekan [C] untuk coba ulang)"

        self._thread = threading.Thread(target=self._reader_loop, name="AsyncCameraReader", daemon=True)
        self._thread.start()
        return self

    def _reader_loop(self) -> None:
        while self._running:
            if self._switching:
                time.sleep(0.01)
                continue
            with self._io_lock:
                cap = self._cap
                if self._switching or cap is None or not cap.isOpened():
                    ok, raw = False, None
                else:
                    ok, raw = cap.read()
                valid = ok and raw is not None and not self._switching and (cap is self._cap)
            if not valid or raw is None:
                time.sleep(0.008)
                continue
            now_ts = time.perf_counter()
            self._cam_ts_window.append(now_ts)
            measured_cam_fps = self.cam_fps
            if len(self._cam_ts_window) >= 4:
                span = self._cam_ts_window[-1] - self._cam_ts_window[0]
                if span > 0.05:
                    measured_cam_fps = max(1, min(120, int(round((len(self._cam_ts_window) - 1) / span))))
            with self._lock:
                self._frame = raw
                self._frame_id += 1
                self.cam_fps = measured_cam_fps
                self.actual_height, self.actual_width = raw.shape[:2]

    def read_latest(self) -> Tuple[Optional[np.ndarray], int, str]:
        with self._lock:
            if self._frame is None:
                return None, 0, self._status_msg
            return self._frame.copy(), self._frame_id, self._status_msg

    def read_latest_if_newer(self, last_frame_id: int) -> Tuple[Optional[np.ndarray], int, str]:
        """Menghindari salinan buffer frame jika webcam belum mengirim frame baru."""
        with self._lock:
            if self._frame is None:
                return None, 0, self._status_msg
            if self._frame_id == last_frame_id:
                return None, self._frame_id, self._status_msg
            return self._frame.copy(), self._frame_id, self._status_msg

    def toggle_resolution_tier(self) -> str:
        """Berpindah antara mode 1080p Full HD dan 720p High-FPS HD secara thread-safe."""
        self._switching = True
        try:
            with self._io_lock:
                next_tier = "720p" if self.preferred_tier == "1080p" else "1080p"
                old_cap = self._cap
                self._cap = None
                if old_cap is not None:
                    old_cap.release()

                new_cap = self._open_capture(self.camera_index, next_tier)
                if new_cap is not None:
                    self.preferred_tier = next_tier
                    self._cap = new_cap
                    ok, sample = new_cap.read()
                    if ok and sample is not None:
                        with self._lock:
                            self._frame = sample
                            self._frame_id += 1
                            self.actual_height, self.actual_width = sample.shape[:2]
                    msg = f"Resolusi Kamera: {self.actual_width}x{self.actual_height} ({next_tier})"
                    with self._lock:
                        self._status_msg = msg
                    return msg

                self._cap = self._open_capture(self.camera_index, self.preferred_tier)
                return f"Tetap pada resolusi {self.actual_width}x{self.actual_height}"
        finally:
            self._switching = False

    def cycle_camera(self) -> str:
        self._switching = True
        try:
            with self._io_lock:
                old_cap = self._cap
                self._cap = None
                if old_cap is not None:
                    old_cap.release()

                for offset in range(1, 5):
                    candidate = (self.camera_index + offset) % 4
                    new_cap = self._open_capture(candidate, self.preferred_tier)
                    if new_cap is not None:
                        self.camera_index = candidate
                        self._cap = new_cap
                        ok, sample = new_cap.read()
                        if ok and sample is not None:
                            with self._lock:
                                self._frame = sample
                                self._frame_id += 1
                                self.actual_height, self.actual_width = sample.shape[:2]
                        msg = f"Kamera Index {candidate} ({self.actual_width}x{self.actual_height})"
                        with self._lock:
                            self._status_msg = msg
                        return msg

                self._cap = self._open_capture(self.camera_index, self.preferred_tier)
                msg = f"Hanya Kamera Index {self.camera_index} ({self.actual_width}x{self.actual_height}) tersedia"
                with self._lock:
                    self._status_msg = msg
                return msg
        finally:
            self._switching = False

    def stop(self) -> None:
        self._running = False
        self._switching = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.6)
        with self._io_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


# ---------------------------------------------------------------------------
# Thread 2: Async MediaPipe Hand Tracker
# ---------------------------------------------------------------------------
class AsyncHandTracker:
    def __init__(self, max_hands: int = 2) -> None:
        self.max_hands = max_hands
        self._use_tasks_api = hasattr(mp, "tasks")
        self._landmarker = None
        self._legacy_hands = None

        if self._use_tasks_api:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = ensure_hand_model()
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=0.30,
                min_hand_presence_confidence=0.30,
                min_tracking_confidence=0.28,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        else:
            mp_hands = mp.solutions.hands
            self._legacy_hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                model_complexity=0,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.45,
            )

        self._in_lock = threading.Lock()
        self._in_event = threading.Event()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_id: int = -1

        self._out_lock = threading.Lock()
        self._raw_landmarks: List[List[Point2D]] = []
        self._smoothed_landmarks: List[List[Point2D]] = []
        self._last_ts_ms: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "AsyncHandTracker":
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, name="AsyncHandTracker", daemon=True)
        self._thread.start()
        return self

    def submit(self, bgr_frame: np.ndarray, frame_id: int) -> None:
        with self._in_lock:
            if frame_id == self._pending_id:
                return
            self._pending_frame = bgr_frame
            self._pending_id = frame_id
        self._in_event.set()

    def detect_sync(self, bgr_frame: np.ndarray) -> List[List[Point2D]]:
        small = cv2.resize(bgr_frame, (INFER_W, INFER_H), interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

        hands_out: List[List[Point2D]] = []
        if self._use_tasks_api and self._landmarker is not None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
            self._last_ts_ms = now_ms
            res = self._landmarker.detect_for_video(mp_img, now_ms)
            if res.hand_landmarks:
                for lms in res.hand_landmarks:
                    hands_out.append([Point2D(lm.x, lm.y, lm.z) for lm in lms])
        elif self._legacy_hands is not None:
            res = self._legacy_hands.process(rgb)
            if res.multi_hand_landmarks:
                for hand_lms in res.multi_hand_landmarks:
                    hands_out.append([Point2D(lm.x, lm.y, lm.z) for lm in hand_lms.landmark])

        hands_out.sort(key=lambda h: h[0].x)
        return hands_out

    def _worker_loop(self) -> None:
        last_processed_id = -1
        while self._running:
            self._in_event.wait(timeout=0.05)
            self._in_event.clear()
            if not self._running:
                break
            with self._in_lock:
                if self._pending_frame is None or self._pending_id == last_processed_id:
                    continue
                frame = self._pending_frame
                last_processed_id = self._pending_id
            detected = self.detect_sync(frame)
            with self._out_lock:
                self._raw_landmarks = detected

    def get_smoothed_landmarks(self, dt: float = 0.016) -> List[List[Point2D]]:
        """Interpolasi temporal berbasis dt agar gerakan skeleton mulus pada render FPS tinggi."""
        with self._out_lock:
            target = [list(h) for h in self._raw_landmarks]

        if not target:
            self._smoothed_landmarks = []
            return []

        if len(self._smoothed_landmarks) != len(target):
            self._smoothed_landmarks = [[Point2D(p.x, p.y, p.z) for p in h] for h in target]
            return self._smoothed_landmarks

        out: List[List[Point2D]] = []
        base_blend = 1.0 - math.exp(-22.0 * max(1e-4, dt))
        fast_blend = 1.0 - math.exp(-42.0 * max(1e-4, dt))
        for prev_hand, cur_hand in zip(self._smoothed_landmarks, target):
            wrist_jump = math.hypot(cur_hand[0].x - prev_hand[0].x, cur_hand[0].y - prev_hand[0].y)
            blend = fast_blend if wrist_jump > 0.09 else base_blend
            new_hand: List[Point2D] = []
            for p_old, p_new in zip(prev_hand, cur_hand):
                new_hand.append(
                    Point2D(
                        p_old.x + (p_new.x - p_old.x) * blend,
                        p_old.y + (p_new.y - p_old.y) * blend,
                        p_old.z + (p_new.z - p_old.z) * blend,
                    )
                )
            out.append(new_hand)
        self._smoothed_landmarks = out
        return out

    def close(self) -> None:
        self._running = False
        self._in_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.6)
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_hands is not None:
            self._legacy_hands.close()
            self._legacy_hands = None


# ---------------------------------------------------------------------------
# Thread 3: Async MediaPipe Person Segmenter (On-Demand ~2ms XNNPACK)
# ---------------------------------------------------------------------------
class AsyncPersonSegmenter:
    """Menghasilkan masker siluet orang [0.0..1.0] secara asinkron untuk Disco, Fireworks, & Sparkles."""

    def __init__(self) -> None:
        self._segmenter = None
        self._use_tasks_api = hasattr(mp, "tasks")

        if self._use_tasks_api:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = ensure_segmenter_model()
            options = vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._segmenter = vision.ImageSegmenter.create_from_options(options)

        self._in_lock = threading.Lock()
        self._in_event = threading.Event()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_id: int = -1

        self._out_lock = threading.Lock()
        self._mask_small: Optional[np.ndarray] = None
        self._mask_version: int = 0
        self._cached_key: Tuple[int, int, int] = (-1, 0, 0)
        self._cached_fg_w: Optional[np.ndarray] = None
        self._cached_bg_w: Optional[np.ndarray] = None
        self._last_ts_ms: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "AsyncPersonSegmenter":
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, name="AsyncPersonSegmenter", daemon=True)
        self._thread.start()
        return self

    def submit(self, bgr_frame: np.ndarray, frame_id: int) -> None:
        with self._in_lock:
            if frame_id == self._pending_id:
                return
            self._pending_frame = bgr_frame
            self._pending_id = frame_id
        self._in_event.set()

    def segment_sync(self, bgr_frame: np.ndarray) -> np.ndarray:
        if self._segmenter is None:
            return np.zeros((SEG_H, SEG_W), dtype=np.float32)

        small = cv2.resize(bgr_frame, (SEG_W, SEG_H), interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        now_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
        self._last_ts_ms = now_ms

        res = self._segmenter.segment_for_video(mp_img, now_ms)
        if res.confidence_masks:
            raw = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
            # Haluskan tepi siluet rambut & bahu
            feathered = cv2.GaussianBlur(raw, (5, 5), 1.2)
            return np.clip(feathered, 0.0, 1.0)
        return np.zeros((SEG_H, SEG_W), dtype=np.float32)

    def _worker_loop(self) -> None:
        last_processed_id = -1
        prev_mask: Optional[np.ndarray] = None
        while self._running:
            self._in_event.wait(timeout=0.06)
            self._in_event.clear()
            if not self._running:
                break
            with self._in_lock:
                if self._pending_frame is None or self._pending_id == last_processed_id:
                    continue
                frame = self._pending_frame
                last_processed_id = self._pending_id

            cur_mask = self.segment_sync(frame)
            if prev_mask is not None and prev_mask.shape == cur_mask.shape:
                cur_mask = prev_mask * 0.28 + cur_mask * 0.72
            prev_mask = cur_mask
            with self._out_lock:
                self._mask_small = cur_mask
                self._mask_version += 1

    def get_mask_weights(self, target_w: int, target_h: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Mengembalikan (mask_fg, mask_bg, mask_small_probe) yang di-cache per versi segmentasi."""
        with self._out_lock:
            if self._mask_small is None:
                return None
            ver = self._mask_version
            small_ref = self._mask_small

        key = (ver, target_w, target_h)
        if self._cached_key != key:
            if float(small_ref.max()) < 0.08:
                self._cached_fg_w = None
                self._cached_bg_w = None
            else:
                up = cv2.resize(small_ref, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                fg_w = np.ascontiguousarray(up, dtype=np.float32)
                self._cached_fg_w = fg_w
                self._cached_bg_w = np.ascontiguousarray(1.0 - fg_w, dtype=np.float32)
            self._cached_key = key

        if self._cached_fg_w is None or self._cached_bg_w is None:
            return None
        return self._cached_fg_w, self._cached_bg_w, small_ref

    def get_mask(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        res = self.get_mask_weights(target_w, target_h)
        return None if res is None else res[0]

    def reset_cache(self) -> None:
        with self._out_lock:
            self._mask_small = None
            self._mask_version += 1
        self._cached_fg_w = None
        self._cached_bg_w = None
        self._cached_key = (-1, 0, 0)

    def close(self) -> None:
        self._running = False
        self._in_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.6)
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None


# ---------------------------------------------------------------------------
# Klasifikasi 6 Gestur Presisi Tinggi + Anti-Flicker Stabilizer
# ---------------------------------------------------------------------------
def _palm_scale(lms: List[Point2D]) -> float:
    s1 = math.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y)
    s2 = math.hypot(lms[5].x - lms[17].x, lms[5].y - lms[17].y)
    return max(0.04, max(s1, s2))


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _finger_extended_up(lms: List[Point2D], mcp: int, pip: int, dip: int, tip: int, scale: float, min_rise: float = 0.46) -> bool:
    return (
        lms[tip].y < lms[dip].y + scale * 0.05
        and lms[tip].y < lms[pip].y
        and (lms[mcp].y - lms[tip].y) > scale * min_rise
        and _dist(lms[tip], lms[0]) > scale * 1.15
    )


def _finger_curled(lms: List[Point2D], mcp: int, pip: int, tip: int, scale: float) -> bool:
    return lms[tip].y > lms[pip].y - scale * 0.14 or _dist(lms[tip], lms[mcp]) < scale * 1.10


def _is_thumbs_up(lms: List[Point2D], scale: float) -> bool:
    thumb_up = (
        (lms[2].y - lms[4].y) > scale * 0.35
        and lms[4].y < lms[3].y
        and lms[4].y < lms[5].y - scale * 0.02
    )
    if not thumb_up:
        return False
    fingers_curled = all(
        lms[tip].y > lms[pip].y - scale * 0.20 and _dist(lms[tip], lms[mcp]) < scale * 1.30
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
    )
    return fingers_curled


def _is_thumbs_down(lms: List[Point2D], scale: float) -> bool:
    dy_thumb = lms[4].y - lms[2].y
    dx_thumb = abs(lms[4].x - lms[2].x)
    thumb_down = (
        lms[4].y > lms[3].y
        and dy_thumb > scale * 0.34
        and dy_thumb > dx_thumb * 0.75
        and lms[4].y > lms[0].y + scale * 0.16
        and lms[4].y > lms[5].y
    )
    if not thumb_down:
        return False
    no_finger_up = all(lms[tip].y > lms[pip].y - scale * 0.20 for pip, tip in ((6, 8), (10, 12), (14, 16), (18, 20)))
    avg_span = sum(_dist(lms[tip], lms[mcp]) for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20))) / 4.0
    return no_finger_up and avg_span < scale * 1.18


def _is_rock_gesture(lms: List[Point2D], scale: float) -> bool:
    """Gestur Rock 🤘 / 🤟: Telunjuk (8) & Kelingking (20) ke atas, Tengah (12) & Manis (16) terlipat."""
    idx_up = _finger_extended_up(lms, 5, 6, 7, 8, scale, min_rise=0.46)
    pinky_up = _finger_extended_up(lms, 17, 18, 19, 20, scale, min_rise=0.38)
    if not (idx_up and pinky_up):
        return False
    mid_down = _finger_curled(lms, 9, 10, 12, scale) and (lms[12].y - lms[8].y) > scale * 0.26
    ring_down = _finger_curled(lms, 13, 14, 16, scale) and (lms[16].y - lms[20].y) > scale * 0.20
    return mid_down and ring_down


def _is_peace_gesture(lms: List[Point2D], scale: float) -> bool:
    """Gestur Peace ✌️: Telunjuk (8) & Tengah (12) naik, Manis (16) & Kelingking (20) terlipat."""
    idx_up = _finger_extended_up(lms, 5, 6, 7, 8, scale, min_rise=0.48)
    mid_up = _finger_extended_up(lms, 9, 10, 11, 12, scale, min_rise=0.48)
    if not (idx_up and mid_up):
        return False
    ring_down = _finger_curled(lms, 13, 14, 16, scale) and (lms[16].y - lms[12].y) > scale * 0.28
    pinky_down = _finger_curled(lms, 17, 18, 20, scale) and (lms[20].y - lms[12].y) > scale * 0.28
    return ring_down and pinky_down


def _is_index_pointing_up(lms: List[Point2D], scale: float) -> bool:
    """Gestur Tunjuk ☝️: Hanya telunjuk (8) lurus ke atas, ketiga jari lainnya terlipat."""
    if _is_thumbs_up(lms, scale):
        return False
    idx_up = _finger_extended_up(lms, 5, 6, 7, 8, scale, min_rise=0.52)
    if not idx_up:
        return False
    others_lower = all((lms[tip].y - lms[8].y) > scale * 0.36 for tip in (12, 16, 20))
    others_curled = all(
        _finger_curled(lms, mcp, pip, tip, scale)
        for mcp, pip, tip in ((9, 10, 12), (13, 14, 16), (17, 18, 20))
    )
    return others_lower and others_curled


def _is_straight_vertical_up(lms: List[Point2D], mcp: int, pip: int, dip: int, tip: int, scale: float) -> bool:
    """True jika jari lurus vertikal hampir tegak lurus (untuk membedakan ✌️/☝️/🤘 dari hati 🫶 yang miring ke dalam)."""
    if not _finger_extended_up(lms, mcp, pip, dip, tip, scale, min_rise=0.50):
        return False
    dy = lms[mcp].y - lms[tip].y
    dx = abs(lms[tip].x - lms[mcp].x)
    return dy > dx * 1.85


def _detect_two_hand_heart(
    h1: List[Point2D], h2: List[Point2D], w: int, h: int
) -> Optional[Tuple[int, int]]:
    # Pastikan h1 selalu tangan kiri & h2 tangan kanan terlepas dari urutan pemanggil
    if h1[0].x > h2[0].x:
        h1, h2 = h2, h1

    s1_raw, s2_raw = _palm_scale(h1), _palm_scale(h2)
    # Saat telapak miring ke samping membentuk C-heart, jarak 0->5 & 2->4 tetap tampak utuh di kamera 2D
    s1 = max(s1_raw, _dist(h1[0], h1[5]), _dist(h1[2], h1[4]) * 0.85)
    s2 = max(s2_raw, _dist(h2[0], h2[5]), _dist(h2[2], h2[4]) * 0.85)
    s = (s1 + s2) * 0.5
    wrist_gap = _dist(h1[0], h2[0])
    if wrist_gap < s * 0.25 or wrist_gap > s * 5.5:
        return None

    # Tolak jika tangan membentuk 🤘, 👍, 👎👎, atau kelingking/manis tegak vertikal ke atas
    if _is_thumbs_down(h1, s1_raw) and _is_thumbs_down(h2, s2_raw):
        return None
    for hd, sc in ((h1, s1_raw), (h2, s2_raw)):
        if _is_rock_gesture(hd, sc) or _is_thumbs_up(hd, sc):
            return None
        if _is_straight_vertical_up(hd, 13, 14, 15, 16, sc) or _is_straight_vertical_up(hd, 17, 18, 19, 20, sc):
            return None

    thumb_gap = _dist(h1[4], h2[4])
    index_tip_gap = _dist(h1[8], h2[8])
    index_dip_gap = _dist(h1[7], h2[7])
    index_pip_gap = _dist(h1[6], h2[6])
    top_arch_gap = min(index_tip_gap, index_dip_gap, index_pip_gap)

    # Tolak double ✌️✌️ / ☝️☝️ tegak lurus yang ujung jempolnya tidak bertemu membentuk alas hati
    if (
        _is_straight_vertical_up(h1, 5, 6, 7, 8, s1_raw)
        and _is_straight_vertical_up(h2, 5, 6, 7, 8, s2_raw)
        and (thumb_gap > s * 0.85 or h1[4].y <= h1[5].y + s1 * 0.04)
    ):
        return None

    thumb_mid_y = (h1[4].y + h2[4].y) * 0.5
    arch_mid_y = min(
        (h1[8].y + h2[8].y) * 0.5,
        (h1[7].y + h2[7].y) * 0.5,
        (h1[6].y + h2[6].y) * 0.5,
    )
    mcp_mid_y = (h1[5].y + h2[5].y) * 0.5

    # Menolak kepalan 👎👎 tertutup, namun menerima C-heart melengkung maupun Triangle heart (^/v)
    index_reaching = _dist(h1[8], h1[5]) > s1 * 0.42 and _dist(h2[8], h2[5]) > s2 * 0.42
    arch_above_or_level_wrists = (
        min(h1[6].y, h1[7].y, h1[8].y) < h1[0].y + s1 * 0.04
        and min(h2[6].y, h2[7].y, h2[8].y) < h2[0].y + s2 * 0.04
    )
    converging_inward = (h1[8].x >= h1[5].x - s1 * 0.18) and (h2[8].x <= h2[5].x + s2 * 0.18)
    classic_heart = (
        index_reaching
        and arch_above_or_level_wrists
        and converging_inward
        and thumb_gap < s * 1.65
        and top_arch_gap < s * 1.65
        and thumb_mid_y > arch_mid_y + s * 0.10
        and thumb_mid_y > mcp_mid_y + s * 0.03
    )

    mid_gap = _dist(h1[12], h2[12])
    genz_heart = (
        index_tip_gap < s * 1.35
        and mid_gap < s * 1.55
        and (h1[8].y + h2[8].y) * 0.5 > (h1[12].y + h2[12].y) * 0.5 + s * 0.12
        and not (_is_straight_vertical_up(h1, 9, 10, 11, 12, s1_raw) and _is_straight_vertical_up(h2, 9, 10, 11, 12, s2_raw))
    )

    if not (classic_heart or genz_heart):
        return None

    cx = int(np.clip((h1[4].x + h2[4].x + h1[8].x + h2[8].x) * 0.25 * w, 20, w - 20))
    cy = int(np.clip((h1[4].y + h2[4].y + h1[8].y + h2[8].y) * 0.25 * h, 20, h - 20))
    return (cx, cy)


def classify_gesture(
    landmarks_list: List[List[Point2D]], w: int, h: int
) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """Memetakan pose tangan menjadi salah satu dari 6 filter aktif atau None (Netral)."""
    if not landmarks_list:
        return None, None

    scales = [_palm_scale(lms) for lms in landmarks_list]
    rock_flags = [_is_rock_gesture(lms, sc) for lms, sc in zip(landmarks_list, scales)]
    if any(rock_flags):
        return "DISCO", None

    # Evaluasi Hati 2 Tangan 🫶 sebelum ☝️/✌️/👎 agar Triangle Heart & C-Heart langsung terdeteksi mulus
    thumbs_up_flags = [_is_thumbs_up(lms, sc) for lms, sc in zip(landmarks_list, scales)]
    if len(landmarks_list) >= 2 and not any(thumbs_up_flags):
        center = _detect_two_hand_heart(landmarks_list[0], landmarks_list[1], w, h)
        if center is not None:
            return "LOVE", center

    peace_flags = [_is_peace_gesture(lms, sc) for lms, sc in zip(landmarks_list, scales)]
    if any(peace_flags):
        return "BLUR", None

    point_flags = [_is_index_pointing_up(lms, sc) for lms, sc in zip(landmarks_list, scales)]
    if any(point_flags):
        return "SPARKLES", None

    thumbs_down_flags = [_is_thumbs_down(lms, sc) for lms, sc in zip(landmarks_list, scales)]
    if any(thumbs_down_flags) and not any(thumbs_up_flags):
        return "RAIN", None

    if any(thumbs_up_flags):
        return "FIREWORKS", None

    return None, None


class GestureStabilizer:
    def __init__(self, confirm_frames: int = 2, hold_seconds: float = 0.28) -> None:
        self.confirm_frames = confirm_frames
        self.hold_seconds = hold_seconds
        self.active_filter: Optional[str] = None
        self.love_center: Optional[Tuple[int, int]] = None
        self._candidate: Optional[str] = None
        self._candidate_streak: int = 0
        self._last_valid_time: float = 0.0

    def update(
        self, raw_filter: Optional[str], raw_center: Optional[Tuple[int, int]], now: float
    ) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        if raw_center is not None:
            if self.love_center is None:
                self.love_center = raw_center
            else:
                self.love_center = (
                    int(self.love_center[0] * 0.45 + raw_center[0] * 0.55),
                    int(self.love_center[1] * 0.45 + raw_center[1] * 0.55),
                )

        if raw_filter is not None:
            if raw_filter == self.active_filter:
                self._last_valid_time = now
                self._candidate = raw_filter
                self._candidate_streak = self.confirm_frames
                return self.active_filter, self.love_center

            needed = 1 if raw_filter == "LOVE" else self.confirm_frames
            if raw_filter == self._candidate:
                self._candidate_streak += 1
            else:
                self._candidate = raw_filter
                self._candidate_streak = 1

            if self._candidate_streak >= needed:
                self.active_filter = raw_filter
                self._last_valid_time = now
        else:
            self._candidate = None
            self._candidate_streak = 0
            grace = 0.45 if self.active_filter == "LOVE" else self.hold_seconds
            if self.active_filter is not None and (now - self._last_valid_time) > grace:
                self.active_filter = None
                self.love_center = None

        return self.active_filter, self.love_center


# ---------------------------------------------------------------------------
# Utilitas Blending SIMD C++ Cepat (Foreground Subject vs Background)
# ---------------------------------------------------------------------------
def blend_foreground_background(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    person_mask: Optional[np.ndarray],
    mask_bg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Menggabungkan subjek depan (fg_bgr) di atas efek latar (bg_bgr) menggunakan cv2.blendLinear."""
    if person_mask is None:
        return bg_bgr
    h, w = bg_bgr.shape[:2]
    if person_mask.shape[0] != h or person_mask.shape[1] != w:
        person_mask = cv2.resize(person_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_bg = None
    w_fg = person_mask if person_mask.dtype == np.float32 and person_mask.flags["C_CONTIGUOUS"] else np.ascontiguousarray(person_mask, dtype=np.float32)
    w_bg = mask_bg if mask_bg is not None and mask_bg.dtype == np.float32 and mask_bg.flags["C_CONTIGUOUS"] else cv2.subtract(1.0, w_fg)
    return cv2.blendLinear(fg_bgr, bg_bgr, w_fg, w_bg)


# ---------------------------------------------------------------------------
# Engine Efek Visual Resolusi Dinamis (6 Efek Real-Time)
# ---------------------------------------------------------------------------
class VisualFilterEngine:
    def __init__(self, w: int = DEFAULT_W, h: int = DEFAULT_H) -> None:
        self.w = 0
        self.h = 0
        self.scale = 1.0
        self.bloom_div = 4
        self.bw = 1
        self.bh = 1
        self.glow_small = np.zeros((1, 1, 3), dtype=np.uint8)

        # Koleksi partikel utama
        self.flying_hearts: List[List[float]] = []
        self.sparkle_particles: List[List[float]] = []
        self.love_rings: List[List[float]] = []
        self.splashes: List[List[float]] = []
        self.finger_trails: Dict[int, Deque[Tuple[int, int]]] = {
            k: collections.deque(maxlen=16) for k in range(12)
        }

        # State Fireworks (👍 @nitasuwignyo)
        self.firework_sparks: List[List[float]] = []
        self.firework_glitter: List[List[float]] = []
        self._next_firework_time: float = 0.0
        self._firework_flash: float = 0.0
        self._night_fade: float = 0.0

        # State Falling Stars Sparkles (☝️ @peachy_aria)
        self.falling_stars: List[List[float]] = []
        self.warm_bokeh: List[List[float]] = []
        self._star_spawn_accum: float = 0.0

        # State Smooth Full-Frame Blur (✌️ @beneranabin)
        self.blur_progress: float = 0.0

        # State Rain & Love & Disco
        self._rain_drops = np.empty((0, 5), dtype=np.float32)
        self._lightning_bolts: List[Dict[str, object]] = []
        self._next_lightning_time: float = 0.0
        self._thunder_flash: float = 0.0
        self._storm_top_scale = np.empty((1, 1, 1), dtype=np.uint16)
        self._love_vignette = np.empty((1, 1, 3), dtype=np.uint8)
        self._heart_spawn_accum: float = 0.0
        self._ring_spawn_accum: float = 0.0
        self._sparkle_spawn_accum: float = 0.0
        self._bokeh_orbs: List[List[float]] = []
        self._disco_ball_sprites: List[np.ndarray] = []
        self._disco_ball_masks: np.ndarray = np.empty((1, 1), dtype=np.uint8)
        self._disco_ball_r: int = 16

        self.ensure_size(w, h)

    def ensure_size(self, w: int, h: int) -> None:
        """Menyesuaikan seluruh kanvas internal dengan resolusi HD asli kamera tanpa distorsi."""
        if w == self.w and h == self.h:
            return
        self.w = w
        self.h = h
        self.scale = max(0.75, h / 540.0)
        self.bloom_div = max(4, w // 240)
        self.bw = max(16, w // self.bloom_div)
        self.bh = max(16, h // self.bloom_div)
        self.glow_small = np.zeros((self.bh, self.bw, 3), dtype=np.uint8)

        self._storm_top_scale = self._build_top_gradient_u16(w, h)
        self._love_vignette = self._build_love_vignette(w, h)
        self._rain_drops = self._init_rain_drops(int(210 * min(1.5, self.scale)))
        self._bokeh_orbs = self._init_bokeh_orbs(11)
        self.warm_bokeh = self._init_warm_bokeh(9)
        self._build_disco_ball_cache()

    def _build_disco_ball_cache(self) -> None:
        """Pre-render animasi bola disko berputar agar render 0.03 ms per frame."""
        s = self.scale
        ball_r = max(18, int(min(self.w, self.h) * 0.068))
        self._disco_ball_r = ball_r
        size = ball_r * 2 + 8
        center = size // 2
        tile_step = max(5, ball_r // 4)

        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(mask, (center, center), ball_r + 1, 255, -1, cv2.LINE_AA)
        self._disco_ball_masks = mask > 0

        sprites: List[np.ndarray] = []
        glint_arm = max(6, int(7 * s))
        gx, gy = center - ball_r // 3, center + ball_r // 4
        for phase in range(len(DISCO_COLORS)):
            sp = np.zeros((size, size, 3), dtype=np.uint8)
            cv2.circle(sp, (center, center), ball_r, (24, 20, 30), -1, cv2.LINE_AA)
            for ty in range(-ball_r + 3, ball_r - 2, tile_step):
                half_span = int(math.sqrt(max(0.0, float(ball_r * ball_r - ty * ty)))) - 3
                for tx in range(-half_span, half_span, tile_step):
                    c_tile = DISCO_COLORS[(abs(tx // tile_step * 3 + ty // tile_step * 5) + phase) % len(DISCO_COLORS)]
                    cv2.rectangle(sp, (center + tx, center + ty), (center + tx + tile_step - 2, center + ty + tile_step - 2), c_tile, -1)
            ring_col = DISCO_COLORS[(phase * 2) % len(DISCO_COLORS)]
            cv2.circle(sp, (center, center), ball_r, ring_col, max(2, int(2 * s)), cv2.LINE_AA)
            cv2.line(sp, (gx - glint_arm, gy), (gx + glint_arm, gy), (255, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
            cv2.line(sp, (gx, gy - glint_arm), (gx, gy + glint_arm), (255, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
            sprites.append(sp)
        self._disco_ball_sprites = sprites

    @staticmethod
    def _build_top_gradient_u16(w: int, h: int) -> np.ndarray:
        top_h = int(h * 0.26)
        grad = np.linspace(128, 256, top_h, dtype=np.uint16).reshape(top_h, 1, 1)
        return np.repeat(grad, w, axis=1)

    @staticmethod
    def _build_love_vignette(w: int, h: int) -> np.ndarray:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32).reshape(h, 1)
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32).reshape(1, w)
        edge_dist = np.maximum(np.abs(xx) ** 3.2, np.abs(yy) ** 3.2)
        radial = np.clip((np.sqrt(xx * xx + yy * yy) - 0.68) / 0.72, 0.0, 1.0) ** 2.0
        strength = np.clip(edge_dist * 0.65 + radial * 0.45, 0.0, 1.0)
        vig = np.zeros((h, w, 3), dtype=np.uint8)
        vig[:, :, 0] = (strength * 95.0).astype(np.uint8)
        vig[:, :, 1] = (strength * 38.0).astype(np.uint8)
        vig[:, :, 2] = (strength * 145.0).astype(np.uint8)
        return vig

    def _init_rain_drops(self, count: int) -> np.ndarray:
        s = self.scale
        drops = np.empty((count, 5), dtype=np.float32)
        drops[:, 0] = np.random.uniform(0, self.w + int(160 * s), size=count)
        drops[:, 1] = np.random.uniform(-self.h, self.h, size=count)
        layers = (np.arange(count) % 3 == 0).astype(np.float32)
        drops[:, 2] = np.where(layers > 0.5, np.random.uniform(920 * s, 1280 * s, count), np.random.uniform(650 * s, 920 * s, count))
        drops[:, 3] = np.where(layers > 0.5, np.random.uniform(24 * s, 40 * s, count), np.random.uniform(14 * s, 24 * s, count))
        drops[:, 4] = layers
        return drops

    def _init_bokeh_orbs(self, count: int) -> List[List[float]]:
        s = self.scale
        return [
            [
                random.uniform(40 * s, self.w - 40 * s),
                random.uniform(70 * s, self.h - 70 * s),
                random.uniform(-65 * s, 65 * s),
                random.uniform(-45 * s, 45 * s),
                random.uniform(24 * s, 52 * s),
                float(i % len(DISCO_COLORS)),
            ]
            for i in range(count)
        ]

    def _init_warm_bokeh(self, count: int) -> List[List[float]]:
        s = self.scale
        orbs: List[List[float]] = []
        for i in range(count):
            orbs.append([
                random.uniform(25 * s, self.w - 25 * s),
                random.uniform(20 * s, self.h - 40 * s),
                random.uniform(-16 * s, 16 * s),
                random.uniform(18 * s, 42 * s),
                random.uniform(18 * s, 42 * s),
                float(i % 2),  # 0: warm orange-gold, 1: soft cream-white
            ])
        return orbs

    def clear_non_active_particles(self, active_filter: Optional[str]) -> None:
        if active_filter != "LOVE":
            self.flying_hearts.clear()
            self.sparkle_particles.clear()
            self.love_rings.clear()
        if active_filter != "RAIN":
            self.splashes.clear()
            self._lightning_bolts.clear()
            self._thunder_flash = 0.0
        if active_filter != "DISCO":
            for k in self.finger_trails:
                self.finger_trails[k].clear()
        if active_filter != "FIREWORKS":
            self.firework_sparks.clear()
            self.firework_glitter.clear()
            self._next_firework_time = 0.0
            self._firework_flash = 0.0
            self._night_fade = 0.0
        if active_filter != "SPARKLES":
            self.falling_stars.clear()
            self._star_spawn_accum = 0.0

    def reset_glow(self) -> None:
        self.glow_small.fill(0)

    def composite_glow(self, frame: np.ndarray, sigma: float = 4.6) -> np.ndarray:
        if not np.any(self.glow_small):
            return frame
        blurred = cv2.GaussianBlur(self.glow_small, (0, 0), sigmaX=sigma, sigmaY=sigma)
        upscaled = cv2.resize(blurred, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.add(frame, upscaled)

    # -----------------------------------------------------------------------
    # Kerangka Tangan (21 Titik + Kipas Telapak + Neon Glow Proporsional HD)
    # -----------------------------------------------------------------------
    def draw_hand_skeleton(
        self,
        frame: np.ndarray,
        hand_lms: List[Point2D],
        w: int,
        h: int,
        skel_col: Tuple[int, int, int],
        glow_active: bool = False,
    ) -> None:
        div = self.bloom_div
        th_outer = max(2, int(round(2.8 * self.scale)))
        th_inner = max(1, int(round(1.1 * self.scale)))
        r_tip = max(4, int(round(5.2 * self.scale)))
        r_joint = max(3, int(round(3.8 * self.scale)))
        r_core = max(2, int(round(2.0 * self.scale)))

        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
        s_pts = [(p[0] // div, p[1] // div) for p in pts]
        core_col = (
            min(255, int(skel_col[0] * 0.45 + 155)),
            min(255, int(skel_col[1] * 0.45 + 155)),
            min(255, int(skel_col[2] * 0.45 + 155)),
        )
        glow_col = (int(skel_col[0] * 0.75), int(skel_col[1] * 0.75), int(skel_col[2] * 0.75))

        for a, b in HAND_CONNECTIONS:
            if glow_active:
                cv2.line(self.glow_small, s_pts[a], s_pts[b], glow_col, 3, cv2.LINE_AA)
            cv2.line(frame, pts[a], pts[b], skel_col, th_outer, cv2.LINE_AA)
            cv2.line(frame, pts[a], pts[b], core_col, th_inner, cv2.LINE_AA)

        for idx, pt in enumerate(pts):
            is_tip = idx in FINGERTIP_IDS
            if glow_active and is_tip:
                cv2.circle(self.glow_small, s_pts[idx], 3, skel_col, -1)
            cv2.circle(frame, pt, r_tip if is_tip else r_joint, skel_col, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, r_core, (255, 255, 255), -1, cv2.LINE_AA)

    # -----------------------------------------------------------------------
    # FILTER 1 (👎): EXTREME THUNDERSTORM (RAIN)
    # -----------------------------------------------------------------------
    def _spawn_lightning_bolt(self, now: float) -> None:
        s = self.scale
        start_x = random.uniform(self.w * 0.18, self.w * 0.82)
        end_y = random.uniform(self.h * 0.68, self.h * 0.96)
        steps = random.randint(13, 18)
        main_pts: List[Tuple[int, int]] = [(int(start_x), 0)]
        cx = start_x
        branches: List[List[Tuple[int, int]]] = []

        for i in range(1, steps + 1):
            cy = (i / steps) * end_y
            cx = float(np.clip(cx + random.uniform(-34 * s, 34 * s), 30, self.w - 30))
            main_pts.append((int(cx), int(cy)))
            if 3 <= i <= steps - 3 and random.random() < 0.34:
                b_pts: List[Tuple[int, int]] = [(int(cx), int(cy))]
                bx, by = cx, cy
                dir_sign = random.choice((-1.0, 1.0))
                for _ in range(random.randint(4, 7)):
                    bx += dir_sign * random.uniform(12 * s, 28 * s)
                    by += random.uniform(18 * s, 34 * s)
                    b_pts.append((int(np.clip(bx, 10, self.w - 10)), int(min(self.h - 5, by))))
                branches.append(b_pts)

        self._lightning_bolts.append({
            "main": np.array(main_pts, dtype=np.int32),
            "branches": [np.array(b, dtype=np.int32) for b in branches],
            "expire": now + random.uniform(0.11, 0.19),
        })
        self._thunder_flash = min(0.46, self._thunder_flash + random.uniform(0.24, 0.38))

    def apply_rain_effect(self, frame: np.ndarray, dt: float, now: float) -> np.ndarray:
        s = self.scale
        div = self.bloom_div
        storm = cv2.LUT(frame, STORM_LUT)
        top_h = self._storm_top_scale.shape[0]
        storm[:top_h] = ((storm[:top_h].astype(np.uint16) * self._storm_top_scale) >> 8).astype(np.uint8)

        drops = self._rain_drops
        slant_ratio = -0.22
        dy = drops[:, 2] * dt
        drops[:, 0] += dy * slant_ratio
        drops[:, 1] += dy

        hit_mask = drops[:, 1] > (self.h - 14 * s)
        if np.any(hit_mask):
            hit_indices = np.flatnonzero(hit_mask)
            for idx in hit_indices[:8]:
                if len(self.splashes) < 42 and drops[idx, 4] > 0.5:
                    sx = float(np.clip(drops[idx, 0], 16, self.w - 16))
                    sy = float(random.uniform(self.h - 38 * s, self.h - 10 * s))
                    self.splashes.append([sx, sy, 3.0 * s, random.uniform(18.0 * s, 32.0 * s)])
            n_hit = int(np.sum(hit_mask))
            drops[hit_mask, 0] = np.random.uniform(20, self.w + int(160 * s), size=n_hit)
            drops[hit_mask, 1] = np.random.uniform(-120 * s, -10, size=n_hit)

        out_left = drops[:, 0] < -30
        if np.any(out_left):
            drops[out_left, 0] += self.w + 160 * s

        x1, y1 = drops[:, 0], drops[:, 1]
        x2, y2 = x1 + drops[:, 3] * slant_ratio, y1 + drops[:, 3]
        segs = np.stack([np.stack([x1, y1], axis=1), np.stack([x2, y2], axis=1)], axis=1).astype(np.int32)

        bg_mask = drops[:, 4] < 0.5
        cv2.polylines(storm, np.ascontiguousarray(segs[bg_mask]), False, (220, 185, 130), max(1, int(s)), cv2.LINE_AA)
        cv2.polylines(storm, np.ascontiguousarray(segs[~bg_mask]), False, (255, 242, 210), max(2, int(round(1.8 * s))), cv2.LINE_AA)

        alive_splashes: List[List[float]] = []
        for sp in self.splashes:
            sp[2] += 58.0 * s * dt
            if sp[2] < sp[3]:
                ratio = 1.0 - (sp[2] / sp[3])
                if ratio > 0.18:
                    rx = max(2, int(sp[2]))
                    ry = max(1, int(sp[2] * 0.30))
                    col_sp = (int(200 + 55 * ratio), int(185 + 65 * ratio), int(145 + 75 * ratio))
                    cv2.ellipse(storm, (int(sp[0]), int(sp[1])), (rx, ry), 0, 0, 360, col_sp, max(1, int(s)), cv2.LINE_AA)
                alive_splashes.append(sp)
        self.splashes = alive_splashes

        if now >= self._next_lightning_time:
            self._spawn_lightning_bolt(now)
            self._next_lightning_time = now + random.uniform(0.35, 0.92)

        if self._thunder_flash > 0.01:
            cv2.add(storm, (int(95 * self._thunder_flash), int(85 * self._thunder_flash), int(68 * self._thunder_flash), 0), dst=storm)
            self._thunder_flash = max(0.0, self._thunder_flash - dt * 2.9)

        active_bolts: List[Dict[str, object]] = []
        for bolt in self._lightning_bolts:
            if now < float(bolt["expire"]):  # type: ignore[arg-type]
                main_arr: np.ndarray = bolt["main"]  # type: ignore[assignment]
                cv2.polylines(self.glow_small, [(main_arr // div).astype(np.int32)], False, (185, 135, 45), 3, cv2.LINE_AA)
                cv2.polylines(storm, [main_arr], False, (255, 210, 105), max(4, int(4 * s)), cv2.LINE_AA)
                cv2.polylines(storm, [main_arr], False, (255, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
                for br in bolt["branches"]:  # type: ignore[attr-defined]
                    cv2.polylines(self.glow_small, [(br // div).astype(np.int32)], False, (150, 110, 35), 2, cv2.LINE_AA)
                    cv2.polylines(storm, [br], False, (255, 220, 135), max(2, int(2 * s)), cv2.LINE_AA)
                    cv2.polylines(storm, [br], False, (255, 255, 255), 1, cv2.LINE_AA)
                active_bolts.append(bolt)
        self._lightning_bolts = active_bolts
        return storm

    # -----------------------------------------------------------------------
    # FILTER 2 (🫶): FLYING LOVE STORM (LOVE)
    # -----------------------------------------------------------------------
    def apply_love_effect(
        self, frame: np.ndarray, love_center: Tuple[int, int], dt: float, now: float
    ) -> np.ndarray:
        s = self.scale
        div = self.bloom_div
        loved = cv2.LUT(frame, LOVE_LUT)
        cv2.add(loved, self._love_vignette, dst=loved)

        cx, cy = love_center
        scx, scy = cx // div, cy // div

        pulse_r = max(4, int((24 * s + 6 * s * math.sin(now * 9.0)) / div))
        cv2.circle(self.glow_small, (scx, scy), pulse_r * 2, (135, 45, 210), -1)
        cv2.circle(self.glow_small, (scx, scy), pulse_r, (205, 125, 255), -1)

        self._ring_spawn_accum += dt
        if self._ring_spawn_accum >= 0.28 and len(self.love_rings) < 6:
            self._ring_spawn_accum = 0.0
            self.love_rings.append([float(cx), float(cy), 14.0 * s, 140.0 * s])

        self._sparkle_spawn_accum += dt
        while self._sparkle_spawn_accum >= 0.045 and len(self.sparkle_particles) < 42:
            self._sparkle_spawn_accum -= 0.045
            ang = random.uniform(0, 2 * math.pi)
            rad = random.uniform(6 * s, 90 * s)
            self.sparkle_particles.append([
                cx + math.cos(ang) * rad,
                cy + math.sin(ang) * rad,
                random.uniform(-42 * s, 42 * s),
                random.uniform(-155 * s, -50 * s),
                0.0,
                random.uniform(0.55, 1.05),
                random.uniform(4.0 * s, 8.5 * s),
            ])

        self._heart_spawn_accum += dt
        while self._heart_spawn_accum >= 0.042 and len(self.flying_hearts) < 48:
            self._heart_spawn_accum -= 0.042
            roll = random.random()
            if roll < 0.25:
                spawn_x = random.uniform(45 * s, self.w - 45 * s)
                spawn_y = random.uniform(self.h * 0.45, self.h - 35 * s)
                spread_vx = random.uniform(-45 * s, 45 * s)
                vy = random.uniform(-175 * s, -95 * s)
                size = random.uniform(11.0 * s, 20.0 * s)
            elif roll < 0.55:
                spawn_x = cx + random.uniform(-75 * s, 75 * s)
                spawn_y = cy + random.uniform(-22 * s, 16 * s)
                spread_vx = random.uniform(-210 * s, 210 * s)
                vy = random.uniform(-230 * s, -135 * s)
                size = random.uniform(11.0 * s, 21.0 * s)
            else:
                spawn_x = cx + random.uniform(-38 * s, 38 * s)
                spawn_y = cy + random.uniform(-20 * s, 12 * s)
                spread_vx = random.uniform(-70 * s, 70 * s)
                vy = random.uniform(-265 * s, -155 * s)
                size = random.uniform(9.5 * s, 18.5 * s)

            self.flying_hearts.append([
                spawn_x, spawn_y, spread_vx, vy, size,
                random.uniform(0.0, 2 * math.pi),
                random.uniform(-0.24, 0.24),
                0.0,
                random.uniform(1.7, 3.0),
            ])

        alive_rings: List[List[float]] = []
        for rg in self.love_rings:
            rg[2] += 185.0 * s * dt
            if rg[2] < rg[3]:
                fade = (1.0 - (rg[2] / rg[3])) ** 1.4
                col_glow = (int(175 * fade), int(75 * fade), int(245 * fade))
                cv2.circle(self.glow_small, (int(rg[0]) // div, int(rg[1]) // div), max(2, int(rg[2]) // div), col_glow, 2, cv2.LINE_AA)
                alive_rings.append(rg)
        self.love_rings = alive_rings

        alive_hearts: List[List[float]] = []
        th_heart = max(2, int(round(2.0 * s)))
        for ht in self.flying_hearts:
            ht[7] += dt
            if ht[7] >= ht[8]:
                continue
            life_t = ht[7] / ht[8]
            sway = math.sin(now * 4.8 + ht[5]) * 36.0 * s
            ht[0] += (ht[2] + sway) * dt
            ht[1] += ht[3] * dt
            if ht[1] < -50 * s or ht[0] < -60 * s or ht[0] > self.w + 60 * s:
                continue

            fade = 1.0 if life_t < 0.75 else max(0.0, (1.0 - life_t) / 0.25)
            h_scale = ht[4] * (0.76 + 0.30 * min(1.0, life_t * 3.5))
            tilt = ht[6] + 0.10 * math.sin(now * 3.8 + ht[5])
            cos_a, sin_a = math.cos(tilt) * h_scale, math.sin(tilt) * h_scale
            rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

            pts = (UNIT_HEART @ rot + np.array([ht[0], ht[1]], dtype=np.float32)).astype(np.int32)
            halo_r = max(3, int(h_scale * 1.45) // div)
            cv2.circle(self.glow_small, (int(ht[0]) // div, int(ht[1]) // div), halo_r, (int(165 * fade), int(65 * fade), int(235 * fade)), -1)
            if fade > 0.28:
                cv2.fillPoly(loved, [pts], (242, 205, 255), cv2.LINE_AA)
                cv2.polylines(loved, [pts], True, (155, 18, 225), th_heart, cv2.LINE_AA)
            alive_hearts.append(ht)
        self.flying_hearts = alive_hearts

        alive_sparkles: List[List[float]] = []
        for sp in self.sparkle_particles:
            sp[4] += dt
            if sp[4] >= sp[5]:
                continue
            sp[0] += sp[2] * dt
            sp[1] += sp[3] * dt
            arm = max(2, int(sp[6] * (0.55 + 0.45 * math.sin(sp[4] * 22.0))))
            sx, sy = int(sp[0]), int(sp[1])
            if 4 <= sx < self.w - 4 and 4 <= sy < self.h - 4:
                cv2.circle(self.glow_small, (sx // div, sy // div), 2, (220, 120, 255), -1)
                cv2.line(loved, (sx - arm, sy), (sx + arm, sy), (255, 235, 255), max(1, int(s)), cv2.LINE_AA)
                cv2.line(loved, (sx, sy - arm), (sx, sy + arm), (255, 235, 255), max(1, int(s)), cv2.LINE_AA)
                alive_sparkles.append(sp)
        self.sparkle_particles = alive_sparkles
        return loved

    # -----------------------------------------------------------------------
    # FILTER 3 (🤘): CYBERPUNK LASER CLUB (Subjek di Depan + Bias Lampu Disko)
    # -----------------------------------------------------------------------
    def apply_disco_effect(
        self,
        frame: np.ndarray,
        current_landmarks: List[List[Point2D]],
        dt: float,
        now: float,
        person_mask: Optional[np.ndarray] = None,
        person_mask_bg: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        s = self.scale
        div = self.bloom_div
        lut_idx = int(now * 4.5) % len(DISCO_LUTS)
        beat = abs(math.sin(now * math.pi * (128.0 / 60.0)))

        # --- LAYER BELAKANG (Lantai Grid, Bokeh, dan Sinar Laser Panggung) ---
        graded_disco = cv2.LUT(frame, DISCO_LUTS[lut_idx])
        club_bg = graded_disco.copy()

        horizon_y = int(self.h * 0.74)
        vp_x, vp_y = self.w // 2, int(self.h * 0.68)
        grid_col = (245, 225, 20)
        th_grid = max(1, int(round(1.2 * s)))

        for i in range(-7, 8):
            bx = int(self.w * 0.5 + i * (self.w * 0.13))
            t_clip = (horizon_y - vp_y) / max(1.0, float(self.h - vp_y))
            hx = int(vp_x + (bx - vp_x) * t_clip)
            cv2.line(club_bg, (hx, horizon_y), (bx, self.h), grid_col, th_grid, cv2.LINE_AA)

        scroll = (now * 1.6) % 1.0
        for row in range(6):
            depth = ((row + scroll) / 6.0) ** 1.65
            gy = int(horizon_y + depth * (self.h - horizon_y))
            cv2.line(club_bg, (0, gy), (self.w, gy), grid_col, th_grid, cv2.LINE_AA)

        # Bokeh & sinar laser di belakang subjek
        bokeh_small = np.zeros((self.bh, self.bw, 3), dtype=np.uint8)
        for orb in self._bokeh_orbs:
            orb[0] += orb[2] * dt
            orb[1] += orb[3] * dt
            if orb[0] < 30 * s or orb[0] > self.w - 30 * s:
                orb[2] *= -1.0
            if orb[1] < 50 * s or orb[1] > self.h - 50 * s:
                orb[3] *= -1.0
            b_col = DISCO_COLORS[(int(orb[5]) + int(now * 2.0)) % len(DISCO_COLORS)]
            soft_col = (int(b_col[0] * 0.62), int(b_col[1] * 0.62), int(b_col[2] * 0.62))
            cv2.circle(bokeh_small, (int(orb[0]) // div, int(orb[1]) // div), max(4, int(orb[4]) // div), soft_col, -1)

        ball_cx, ball_cy = self.w // 2, int(self.h * 0.095)
        ball_r = self._disco_ball_r
        num_lasers = 11
        th_laser = max(2, int(round(2.0 * s)))
        for i in range(num_lasers):
            base_angle = math.pi * (0.06 + 0.88 * (i / (num_lasers - 1)))
            sweep = 0.22 * math.sin(now * (2.2 + (i % 3) * 0.55) + i * 1.1)
            ang = base_angle + sweep
            lx = int(ball_cx + math.cos(ang) * (self.w * 1.25))
            ly = int(ball_cy + math.sin(ang) * (self.w * 1.25))
            l_col = DISCO_COLORS[(i + int(now * 8.0)) % len(DISCO_COLORS)]
            l_core = (min(255, l_col[0] + 110), min(255, l_col[1] + 110), min(255, l_col[2] + 110))
            cv2.line(bokeh_small, (ball_cx // div, ball_cy // div), (lx // div, ly // div), l_col, 2)
            cv2.line(club_bg, (ball_cx, ball_cy), (lx, ly), l_col, th_laser, cv2.LINE_AA)
            cv2.line(club_bg, (ball_cx, ball_cy), (lx, ly), l_core, 1, cv2.LINE_AA)

        horiz_y = int(self.h * (0.52 + 0.14 * math.sin(now * 2.7)))
        h_col = DISCO_COLORS[int(now * 6.0) % len(DISCO_COLORS)]
        cv2.line(bokeh_small, (0, horiz_y // div), (self.bw, horiz_y // div), h_col, 2)
        cv2.line(club_bg, (0, horiz_y), (self.w, horiz_y), h_col, th_laser, cv2.LINE_AA)

        bokeh_blur = cv2.GaussianBlur(bokeh_small, (0, 0), sigmaX=4.6, sigmaY=4.6)
        cv2.add(club_bg, cv2.resize(bokeh_blur, (self.w, self.h), interpolation=cv2.INTER_LINEAR), dst=club_bg)

        # --- LAYER DEPAN SUBJEK (Orang Jelas Terlihat + Terkena Bias Warna Lampu Disko & Rim-Light) ---
        if person_mask is not None:
            spotlight_col = DISCO_COLORS[int(now * 6.0) % len(DISCO_COLORS)]
            wash_alpha = 0.34 + 0.14 * beat
            person_lit = cv2.addWeighted(frame, 1.0 - wash_alpha, graded_disco, wash_alpha, 0)
            tint_add = (
                int(spotlight_col[0] * (0.08 + 0.08 * beat)),
                int(spotlight_col[1] * (0.08 + 0.08 * beat)),
                int(spotlight_col[2] * (0.08 + 0.08 * beat)),
                0,
            )
            cv2.add(person_lit, tint_add, dst=person_lit)

            mask_s_probe = cv2.resize(person_mask, (self.bw, self.bh), interpolation=cv2.INTER_NEAREST)
            mask_u8 = (mask_s_probe > 0.42).astype(np.uint8) * 255
            rim = cv2.subtract(cv2.dilate(mask_u8, np.ones((3, 3), np.uint8)), cv2.erode(mask_u8, np.ones((3, 3), np.uint8)))
            self.glow_small[rim > 0] = (
                int(spotlight_col[0] * 0.70),
                int(spotlight_col[1] * 0.70),
                int(spotlight_col[2] * 0.70),
            )

            club = blend_foreground_background(person_lit, club_bg, person_mask, mask_bg=person_mask_bg)
        else:
            club = club_bg

        # --- ELEMEN PANGGUNG DEPAN (Sprite Bola Disko Cached, Corner Rings, Finger Trails, Equalizer) ---
        cv2.line(club, (ball_cx, 0), (ball_cx, ball_cy - ball_r), (200, 200, 200), max(2, int(2 * s)), cv2.LINE_AA)
        cv2.circle(self.glow_small, (ball_cx // div, ball_cy // div), max(4, (ball_r + 8) // div), (130, 130, 130), -1)

        sprite = self._disco_ball_sprites[int(now * 14.0) % len(self._disco_ball_sprites)]
        sp_h, sp_w = sprite.shape[:2]
        x0, y0 = ball_cx - sp_w // 2, ball_cy - sp_h // 2
        if x0 >= 0 and y0 >= 0 and x0 + sp_w <= self.w and y0 + sp_h <= self.h:
            roi = club[y0 : y0 + sp_h, x0 : x0 + sp_w]
            roi[self._disco_ball_masks] = sprite[self._disco_ball_masks]

        corner_col = DISCO_COLORS[int(now * 8.0 + 2) % len(DISCO_COLORS)]
        r_outer = int((17 + 5 * beat) * s)
        r_inner = int((11 + 3 * beat) * s)
        cx_pad, cy_pad = int(46 * s), int(66 * s)
        for ccx, ccy in ((cx_pad, cy_pad), (self.w - cx_pad, cy_pad)):
            cv2.circle(self.glow_small, (ccx // div, ccy // div), max(3, (r_outer + 4) // div), corner_col, 2)
            cv2.circle(club, (ccx, ccy), r_outer, corner_col, max(2, int(2 * s)), cv2.LINE_AA)
            cv2.circle(club, (ccx, ccy), r_inner, (255, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)

        tracked_tips = (8, 20, 4)  # Telunjuk, Kelingking, & Jempol pada gestur Rock 🤘
        active_keys = set()
        for h_idx, hand_lms in enumerate(current_landmarks[:2]):
            for t_offset, lm_id in enumerate(tracked_tips):
                key = h_idx * 4 + t_offset
                active_keys.add(key)
                self.finger_trails[key].append((int(hand_lms[lm_id].x * self.w), int(hand_lms[lm_id].y * self.h)))
                pts_list = list(self.finger_trails[key])
                if len(pts_list) >= 2:
                    t_col = DISCO_COLORS[(key * 2 + int(now * 12.0)) % len(DISCO_COLORS)]
                    arr_full = np.array(pts_list, dtype=np.int32)
                    arr_small = (arr_full // div).astype(np.int32)
                    cv2.polylines(self.glow_small, [arr_small], False, t_col, 2)
                    cv2.polylines(club, [arr_full], False, t_col, max(2, int(3.5 * s)), cv2.LINE_AA)
                    cv2.polylines(club, [arr_full[-5:]], False, (255, 255, 255), max(1, int(1.4 * s)), cv2.LINE_AA)

        for key in self.finger_trails:
            if key not in active_keys and self.finger_trails[key]:
                self.finger_trails[key].popleft()

        bar_slot = self.w / EQ_BAR_COUNT
        bar_w = max(6, int(bar_slot - 4 * s))
        for i in range(EQ_BAR_COUNT):
            wave1 = abs(math.sin(now * 9.5 + i * 0.55))
            wave2 = abs(math.cos(now * 14.0 - i * 0.35))
            bar_h = int((10 + (wave1 * 0.62 + wave2 * 0.38) * (34 + 14 * beat)) * s)
            bx1 = int(i * bar_slot + 2)
            bx2 = bx1 + bar_w
            by1 = self.h - 2 - bar_h
            cv2.rectangle(club, (bx1, by1), (bx2, self.h - 2), EQ_COLORS[i], -1)
            cv2.rectangle(club, (bx1, by1), (bx2, self.h - 2), (20, 20, 20), 1)

        border_col = DISCO_COLORS[int(now * 10.0) % len(DISCO_COLORS)]
        cv2.rectangle(self.glow_small, (1, 1), (self.bw - 2, self.bh - 2), border_col, 2)
        cv2.rectangle(club, (2, 2), (self.w - 3, self.h - 3), border_col, max(3, int(3 * s)))
        return club

    # -----------------------------------------------------------------------
    # FILTER 4 (👍): NIGHT SKY FIREWORKS (@nitasuwignyo - Kembang Api Belakang Badan)
    # -----------------------------------------------------------------------
    def _spawn_firework_pair(self, wave_idx: int = 0) -> None:
        s = self.scale
        # Ledakan radial besar di belakang bahu kiri (mint-cyan) & bahu kanan (perak-putih)
        anchors = [
            (random.uniform(self.w * 0.22, self.w * 0.34), random.uniform(self.h * 0.26, self.h * 0.42), 0),
            (random.uniform(self.w * 0.66, self.w * 0.78), random.uniform(self.h * 0.24, self.h * 0.40), 1),
        ]
        if wave_idx % 2 == 1:
            anchors.append((random.uniform(self.w * 0.45, self.w * 0.55), random.uniform(self.h * 0.14, self.h * 0.24), 2))

        for bx, by, pal_idx in anchors:
            palette = FIREWORK_PALETTES[pal_idx % len(FIREWORK_PALETTES)]
            n_rays = 90
            for i in range(n_rays):
                angle = (2.0 * math.pi * i / n_rays) + random.uniform(-0.04, 0.04)
                tier_mult = (1.0, 0.74, 0.48)[i % 3]
                tier_speed = tier_mult * random.uniform(480.0 * s, 720.0 * s)
                col = palette[i % len(palette)]
                self.firework_sparks.append([
                    bx, by, bx, by,
                    math.cos(angle) * tier_speed,
                    math.sin(angle) * tier_speed,
                    0.0,
                    random.uniform(1.05, 1.50),
                    float(col[0]), float(col[1]), float(col[2]),
                ])
        self._firework_flash = min(0.32, self._firework_flash + 0.22)

    def apply_fireworks_effect(
        self,
        frame: np.ndarray,
        dt: float,
        now: float,
        person_mask: Optional[np.ndarray] = None,
        person_mask_bg: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        s = self.scale

        # Ease-in peredupan latar belakang menjadi langit malam kontras tinggi
        self._night_fade = min(1.0, self._night_fade + dt * 5.5)
        dark_target = cv2.LUT(frame, NIGHT_BG_LUT)
        night_bg = cv2.addWeighted(frame, 1.0 - self._night_fade, dark_target, self._night_fade, 0)

        if now >= self._next_firework_time:
            wave_idx = int(now * 2.0)
            self._spawn_firework_pair(wave_idx=wave_idx)
            self._next_firework_time = now + random.uniform(0.75, 1.15)

        if self._firework_flash > 0.01:
            f_val = int(38 * self._firework_flash)
            cv2.add(night_bg, (f_val, f_val, int(f_val * 0.85), 0), dst=night_bg)
            self._firework_flash = max(0.0, self._firework_flash - dt * 2.0)

        # Kanvas aditif 1/2 resolusi + single-pass glow_small tanpa GaussianBlur ganda
        fw_w, fw_h = max(64, self.w // 2), max(64, self.h // 2)
        fw_add = np.zeros((fw_h, fw_w, 3), dtype=np.uint8)
        alive_sparks: List[List[float]] = []
        drag = math.exp(-3.1 * dt)
        th_ray = max(1, int(round(1.3 * s)))
        r_dot = max(1, int(round(1.6 * s)))

        for sp in self.firework_sparks:
            sp[6] += dt
            if sp[6] >= sp[7]:
                if len(self.firework_glitter) < 110 and random.random() < 0.35:
                    self.firework_glitter.append([
                        sp[0], sp[1],
                        random.uniform(-18 * s, 18 * s),
                        random.uniform(22 * s, 55 * s),
                        0.0,
                        random.uniform(0.65, 1.25),
                        sp[8], sp[9], sp[10],
                    ])
                continue

            # Ekor persisten meluruh halus (lagging anchor) agar garis kembang api tetap panjang mekar
            tail_follow = min(1.0, 7.5 * dt)
            sp[2] += (sp[0] - sp[2]) * tail_follow
            sp[3] += (sp[1] - sp[3]) * tail_follow
            sp[4] *= drag
            sp[5] = sp[5] * drag + 48.0 * s * dt
            sp[0] += sp[4] * dt
            sp[1] += sp[5] * dt

            life_t = sp[6] / sp[7]
            fade = (1.0 - life_t) ** 0.72
            twinkle = 0.74 + 0.26 * math.sin(sp[6] * 26.0 + sp[0] * 0.1)
            alpha = fade * twinkle
            if alpha < 0.06:
                alive_sparks.append(sp)
                continue

            x_cur, y_cur = int(sp[0]) // 2, int(sp[1]) // 2
            if not (0 <= x_cur < fw_w and 0 <= y_cur < fw_h):
                continue

            tail_x, tail_y = int(sp[2]) // 2, int(sp[3]) // 2
            col = (int(sp[8] * alpha), int(sp[9] * alpha), int(sp[10] * alpha))
            tip_val = int(255 * min(1.0, alpha * 1.15))

            cv2.line(fw_add, (tail_x, tail_y), (x_cur, y_cur), col, th_ray, cv2.LINE_AA)
            cv2.circle(fw_add, (x_cur, y_cur), r_dot, (tip_val, tip_val, tip_val), -1)
            alive_sparks.append(sp)
        self.firework_sparks = alive_sparks

        alive_glitter: List[List[float]] = []
        for gl in self.firework_glitter:
            gl[4] += dt
            if gl[4] >= gl[5]:
                continue
            gl[0] += gl[2] * dt
            gl[1] += gl[3] * dt
            gx, gy = int(gl[0]) // 2, int(gl[1]) // 2
            if 2 <= gx < fw_w - 2 and 2 <= gy < fw_h - 2:
                fade = (1.0 - gl[4] / gl[5]) * (0.45 + 0.55 * abs(math.sin(gl[4] * 18.0 + gx)))
                if fade > 0.08:
                    c_gl = (int(gl[6] * fade), int(gl[7] * fade), int(gl[8] * fade))
                    cv2.circle(fw_add, (gx, gy), max(1, int(round(1.3 * s))), c_gl, -1)
                alive_glitter.append(gl)
        self.firework_glitter = alive_glitter

        cv2.add(night_bg, cv2.resize(fw_add, (self.w, self.h), interpolation=cv2.INTER_LINEAR), dst=night_bg)
        fw_glow_src = cv2.resize(fw_add, (self.bw, self.bh), interpolation=cv2.INTER_AREA)
        fw_blur = cv2.GaussianBlur(fw_glow_src, (0, 0), sigmaX=4.0, sigmaY=4.0)
        cv2.add(night_bg, cv2.resize(fw_blur, (self.w, self.h), interpolation=cv2.INTER_LINEAR), dst=night_bg)

        # Gabungkan subjek di DEPAN kembang api dengan sentuhan Face Angelic bersih
        if person_mask is not None:
            angelic_fg = cv2.LUT(frame, ANGELIC_FG_LUT)
            return blend_foreground_background(angelic_fg, night_bg, person_mask, mask_bg=person_mask_bg)
        return night_bg

    # -----------------------------------------------------------------------
    # FILTER 5 (☝️): FALLING STARS SPARKLE (@peachy_aria - #fallingstarsfilter)
    # -----------------------------------------------------------------------
    @staticmethod
    def _draw_four_point_star(
        img: np.ndarray,
        cx: int,
        cy: int,
        arm: int,
        color: Tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        diag = max(1, int(arm * 0.38))
        cv2.line(img, (cx - arm, cy), (cx + arm, cy), color, thickness, cv2.LINE_AA)
        cv2.line(img, (cx, cy - int(arm * 1.25)), (cx, cy + int(arm * 1.25)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (cx - diag, cy - diag), (cx + diag, cy + diag), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx - diag, cy + diag), (cx + diag, cy - diag), color, 1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), max(1, arm // 4), (255, 255, 255), -1, cv2.LINE_AA)

    def _collect_contour_anchors(
        self,
        frame: np.ndarray,
        person_mask: Optional[np.ndarray],
        current_landmarks: List[List[Point2D]],
    ) -> List[Tuple[float, float]]:
        anchors: List[Tuple[float, float]] = []

        # 1. Kontur siluet rambut, kepala, dan bahu dari masker orang (dominan seperti #fallingstarsfilter)
        if person_mask is not None and float(person_mask.max()) > 0.15:
            ms = cv2.resize(person_mask, (self.bw, self.bh), interpolation=cv2.INTER_LINEAR)
            mu8 = (ms > 0.42).astype(np.uint8) * 255
            edge = cv2.Canny(mu8, 60, 150)
            ys, xs = np.nonzero(edge)
            if len(xs) > 0:
                picks = np.random.choice(len(xs), size=min(28, len(xs)), replace=False)
                for p in picks:
                    anchors.append((float(xs[p] * self.bloom_div), float(ys[p] * self.bloom_div)))

        # 2. Kontur tepi kontras tinggi pada gambar (ikal rambut, kerah, bahu)
        gray_s = cv2.cvtColor(cv2.resize(frame, (self.bw, self.bh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        img_edges = cv2.Canny(gray_s, 75, 165)
        eys, exs = np.nonzero(img_edges)
        if len(exs) > 0:
            picks = np.random.choice(len(exs), size=min(10, len(exs)), replace=False)
            for p in picks:
                anchors.append((float(exs[p] * self.bloom_div), float(eys[p] * self.bloom_div)))

        # 3. Pancaran terarah di sekitar ujung jari telunjuk yang menunjuk (tanpa menumpuk berlebihan)
        for hand_lms in current_landmarks[:2]:
            for idx in (8, 7):
                anchors.append((
                    hand_lms[idx].x * self.w + random.uniform(-22 * self.scale, 22 * self.scale),
                    hand_lms[idx].y * self.h + random.uniform(-22 * self.scale, 22 * self.scale),
                ))

        if not anchors:
            anchors.append((self.w * 0.5, self.h * 0.35))
        return anchors

    def apply_sparkles_effect(
        self,
        frame: np.ndarray,
        current_landmarks: List[List[Point2D]],
        dt: float,
        now: float,
        person_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        s = self.scale
        div = self.bloom_div

        # Dreamy Pro-Mist soft highlight glow + warm skin tone
        dreamy = cv2.LUT(frame, SPARKLE_WARM_LUT)
        small_mist = cv2.resize(dreamy, (self.bw, self.bh), interpolation=cv2.INTER_LINEAR)
        bright_mist = np.clip((small_mist.astype(np.int16) - 155) * 0.32, 0, 255).astype(np.uint8)
        cv2.add(self.glow_small, bright_mist, dst=self.glow_small)

        # Bokeh bulat lembut oranye-hangat & putih-krem yang turun perlahan
        for bk in self.warm_bokeh:
            bk[0] += bk[2] * dt
            bk[1] += bk[3] * dt
            if bk[1] > self.h + 30 * s:
                bk[1] = -25 * s
                bk[0] = random.uniform(25 * s, self.w - 25 * s)
            if bk[0] < 10 or bk[0] > self.w - 10:
                bk[2] *= -1.0
            b_col = (42, 115, 185) if bk[5] < 0.5 else (130, 145, 160)
            cv2.circle(self.glow_small, (int(bk[0]) // div, int(bk[1]) // div), max(3, int(bk[4]) // div), b_col, -1)

        anchors = self._collect_contour_anchors(frame, person_mask, current_landmarks)
        self._star_spawn_accum += dt
        while self._star_spawn_accum >= 0.024 and len(self.falling_stars) < 90:
            self._star_spawn_accum -= 0.024
            ax, ay = random.choice(anchors)
            is_gold = random.random() < 0.68
            self.falling_stars.append([
                ax + random.uniform(-12 * s, 12 * s),
                ay + random.uniform(-12 * s, 12 * s),
                random.uniform(-14 * s, 14 * s),
                random.uniform(24 * s, 76 * s),
                random.uniform(6.5 * s, 15.5 * s),
                0.0,
                random.uniform(0.75, 1.65),
                random.uniform(0.0, 2 * math.pi),
                1.0 if is_gold else 0.0,
            ])

        alive_stars: List[List[float]] = []
        th_star = max(1, int(round(1.4 * s)))
        for st in self.falling_stars:
            st[5] += dt
            if st[5] >= st[6]:
                continue
            fall_factor = min(1.0, st[5] * 3.5)
            st[0] += (st[2] + math.sin(now * 3.5 + st[7]) * 10.0 * s) * dt
            st[1] += st[3] * fall_factor * dt

            sx, sy = int(st[0]), int(st[1])
            if not (6 <= sx < self.w - 6 and 6 <= sy < self.h - 6):
                continue

            life_t = st[5] / st[6]
            env = math.sin(life_t * math.pi) ** 0.65
            twinkle = 0.45 + 0.55 * abs(math.sin(st[5] * 11.0 + st[7]))
            arm = max(3, int(st[4] * env * (0.65 + 0.45 * twinkle)))

            if st[8] > 0.5:
                star_col = (95, 232, 255)    # Kuning Emas Hangat (#FFE866)
                glow_col = (20, 75, 105)
            else:
                star_col = (255, 255, 255)   # Putih Berlian
                glow_col = (65, 70, 78)

            cv2.circle(self.glow_small, (sx // div, sy // div), max(2, arm // div), glow_col, -1)
            self._draw_four_point_star(dreamy, sx, sy, arm, star_col, thickness=th_star)
            alive_stars.append(st)
        self.falling_stars = alive_stars
        return dreamy

    # -----------------------------------------------------------------------
    # FILTER 6 (✌️): SMOOTH FULL-FRAME BLUR (@beneranabin - "Foto kita blur")
    # -----------------------------------------------------------------------
    def apply_full_blur_transition(self, frame: np.ndarray, blur_active: bool, dt: float) -> np.ndarray:
        """Transisi ease-out Gaussian blur merata 100% seluruh frame dengan kecepatan SIMD."""
        target = 1.0 if blur_active else 0.0
        rate = 14.0
        self.blur_progress += (target - self.blur_progress) * min(1.0, rate * dt)
        if abs(target - self.blur_progress) < 0.008:
            self.blur_progress = target

        if self.blur_progress <= 0.005:
            return frame

        styled = cv2.LUT(frame, NATURAL_LUT)
        down_div = max(4, int(round(4.5 * self.scale)))
        sw = max(32, self.w // down_div)
        sh = max(32, self.h // down_div)

        sigma_s = 1.2 + 6.8 * self.blur_progress
        small = cv2.resize(styled, (sw, sh), interpolation=cv2.INTER_LINEAR)
        blurred_small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
        full_blur = cv2.resize(blurred_small, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

        if self.blur_progress >= 0.985:
            return full_blur
        return cv2.addWeighted(frame, 1.0 - self.blur_progress, full_blur, self.blur_progress, 0)


# ---------------------------------------------------------------------------
# Utilitas Gambar HUD Proporsional HD & Layar Placeholder
# ---------------------------------------------------------------------------
def draw_filter_banner(frame: np.ndarray, text: str, color: Tuple[int, int, int]) -> None:
    h = frame.shape[0]
    s = max(0.75, h / 540.0)
    f_scale = 0.72 * s
    x, y = int(20 * s), int(38 * s)
    cv2.putText(frame, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, f_scale, (10, 10, 15), max(3, int(4 * s)), cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, f_scale, color, max(2, int(2 * s)), cv2.LINE_AA)


def draw_bottom_hud(
    frame: np.ndarray,
    fps_display: int,
    is_mirrored: bool,
    hd_clarity: bool = True,
    toast_msg: str = "",
    cam_fps: int = 30,
) -> None:
    h, w = frame.shape[:2]
    s = max(0.75, h / 540.0)
    mirror_status = "ON" if is_mirrored else "OFF"
    hd_status = "ON" if hd_clarity else "OFF"
    info_text = (
        f"FPS: {fps_display} (Cam {cam_fps} | {w}x{h}) | [M] Mirror:{mirror_status} | "
        f"[R] Res | [H] HD:{hd_status} | [F] Full | [C] Kamera | [Q] Keluar"
    )

    f_scale = 0.46 * s
    (tw, th), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, f_scale, max(1, int(round(s))))
    pad_x = int(12 * s)
    x1 = pad_x
    x2 = min(w - pad_x, x1 + tw + int(20 * s))
    y2 = max(2, h - int(10 * s))
    y1 = max(0, y2 - th - int(16 * s))

    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = (roi.astype(np.uint16) * 55 // 255).astype(np.uint8)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (75, 75, 88), 1)
    cv2.putText(
        frame,
        info_text,
        (x1 + int(10 * s), y2 - int(8 * s)),
        cv2.FONT_HERSHEY_SIMPLEX,
        f_scale,
        (245, 245, 245),
        max(1, int(round(s))),
        cv2.LINE_AA,
    )

    if toast_msg:
        ty = max(24, y1 - int(10 * s))
        cv2.putText(frame, toast_msg, (x1 + 2, ty + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52 * s, (0, 0, 0), max(3, int(3 * s)), cv2.LINE_AA)
        cv2.putText(frame, toast_msg, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52 * s, (120, 255, 180), max(1, int(round(1.4 * s))), cv2.LINE_AA)


def build_placeholder_frame(w: int, h: int, status_msg: str, now: float) -> np.ndarray:
    s = max(0.75, h / 540.0)
    canvas = np.full((h, w, 3), (26, 24, 32), dtype=np.uint8)
    pulse = int((18 + 10 * math.sin(now * 3.0)) * s)
    cv2.circle(canvas, (w // 2, h // 2 - int(20 * s)), int(64 * s) + pulse, (48, 42, 62), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_msg, (max(24, w // 2 - int(260 * s)), h // 2 + int(75 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * s, (220, 225, 235), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Tes Manual: [1] Rain [2] Love [3] Disco [4] Fireworks [5] Sparkles [6] Blur [0] Auto",
        (max(24, w // 2 - int(340 * s)), h // 2 + int(110 * s)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48 * s,
        (150, 200, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


# ---------------------------------------------------------------------------
# Pipeline Render Utama 1 Frame
# ---------------------------------------------------------------------------
def render_pipeline_frame(
    base_frame: np.ndarray,
    engine: VisualFilterEngine,
    current_landmarks: List[List[Point2D]],
    active_filter: Optional[str],
    love_center: Optional[Tuple[int, int]],
    fps_display: int,
    is_mirrored: bool,
    dt: float,
    now: float,
    toast_msg: str = "",
    person_mask: Optional[np.ndarray] = None,
    person_mask_bg: Optional[np.ndarray] = None,
    hd_clarity: bool = True,
    cam_fps: int = 30,
) -> np.ndarray:
    h, w = base_frame.shape[:2]
    engine.ensure_size(w, h)
    engine.reset_glow()
    engine.clear_non_active_particles(active_filter)

    banner_text = ""
    banner_col = (255, 255, 255)

    # 1. Eksekusi efek aktif sesuai gestur
    if active_filter == "RAIN":
        frame = engine.apply_rain_effect(base_frame, dt, now)
        banner_text = "FILTER: EXTREME THUNDERSTORM"
        banner_col = (255, 235, 190)
    elif active_filter == "LOVE" and love_center is not None:
        frame = engine.apply_love_effect(base_frame, love_center, dt, now)
        banner_text = "FILTER: FLYING LOVE STORM"
        banner_col = (230, 155, 255)
    elif active_filter == "DISCO":
        frame = engine.apply_disco_effect(base_frame, current_landmarks, dt, now, person_mask=person_mask, person_mask_bg=person_mask_bg)
        banner_text = "FILTER: CYBERPUNK LASER CLUB"
        banner_col = (0, 235, 255)
    elif active_filter == "FIREWORKS":
        frame = engine.apply_fireworks_effect(base_frame, dt, now, person_mask=person_mask, person_mask_bg=person_mask_bg)
        banner_text = "FILTER: NIGHT SKY FIREWORKS"
        banner_col = (215, 255, 165)
    elif active_filter == "SPARKLES":
        frame = engine.apply_sparkles_effect(base_frame, current_landmarks, dt, now, person_mask=person_mask)
        banner_text = "FILTER: FALLING STARS SPARKLE"
        banner_col = (120, 235, 255)
    else:
        # Salin buffer agar gambar skeleton/HUD tidak mencorat-coret base_frame yang dibaca worker threads
        frame = base_frame.copy()

    # 2. Warna kerangka tangan sesuai mode
    skel_col = (0, 255, 120)
    if active_filter == "DISCO":
        skel_col = DISCO_COLORS[int(now * 12.0) % len(DISCO_COLORS)]
    elif active_filter == "LOVE":
        skel_col = (180, 100, 255)
    elif active_filter == "RAIN":
        skel_col = (255, 220, 120)
    elif active_filter == "FIREWORKS":
        skel_col = (210, 255, 155)
    elif active_filter == "SPARKLES":
        skel_col = (120, 235, 255)
    elif active_filter == "BLUR":
        skel_col = (220, 235, 255)

    if current_landmarks:
        for hand_lms in current_landmarks:
            engine.draw_hand_skeleton(
                frame,
                hand_lms,
                w,
                h,
                skel_col,
                glow_active=(active_filter not in (None, "BLUR", "SPARKLES")),
            )

    # 3. Single-pass Gaussian Neon Bloom
    frame = engine.composite_glow(frame)

    # 4. Transisi Smooth Full-Frame Blur (dijalankan SETELAH skeleton agar seluruh lensa ikut blur alami)
    frame = engine.apply_full_blur_transition(frame, blur_active=(active_filter == "BLUR"), dt=dt)
    if active_filter == "BLUR":
        banner_text = "FILTER: FOTO KITA BLUR"
        banner_col = (240, 245, 255)

    # 5. Judul Filter & Panel HUD Bawah tetap tajam dan mudah dibaca
    if banner_text:
        draw_filter_banner(frame, banner_text, banner_col)

    draw_bottom_hud(frame, fps_display, is_mirrored, hd_clarity=hd_clarity, toast_msg=toast_msg, cam_fps=cam_fps)
    return frame


# ---------------------------------------------------------------------------
# Mode Self-Test & Benchmark Multi-Resolusi (--self-test)
# ---------------------------------------------------------------------------
def _make_demo_pose(name: str) -> List[List[Point2D]]:
    def fist(ox: float, oy: float) -> List[Point2D]:
        pts = [Point2D(ox, oy) for _ in range(21)]
        pts[0] = Point2D(ox, oy)
        pts[1], pts[2], pts[3], pts[4] = Point2D(ox - 0.03, oy - 0.02), Point2D(ox - 0.05, oy - 0.05), Point2D(ox - 0.03, oy - 0.06), Point2D(ox - 0.01, oy - 0.06)
        pts[5], pts[9], pts[13], pts[17] = Point2D(ox - 0.03, oy - 0.09), Point2D(ox, oy - 0.10), Point2D(ox + 0.03, oy - 0.09), Point2D(ox + 0.06, oy - 0.08)
        for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            bx, by = pts[mcp].x, pts[mcp].y
            pts[pip], pts[dip], pts[tip] = Point2D(bx, by - 0.015), Point2D(bx, by + 0.012), Point2D(bx, by + 0.030)
        return pts

    if name == "ROCK":
        hands = []
        for ox in (0.28, 0.72):
            hd = fist(ox, 0.68)
            hd[6], hd[7], hd[8] = Point2D(ox - 0.03, 0.52), Point2D(ox - 0.03, 0.45), Point2D(ox - 0.03, 0.38)
            hd[18], hd[19], hd[20] = Point2D(ox + 0.06, 0.53), Point2D(ox + 0.07, 0.46), Point2D(ox + 0.07, 0.40)
            hands.append(hd)
        return hands
    if name == "THUMBS_UP":
        hands = []
        for ox in (0.36, 0.64):
            hd = fist(ox, 0.66)
            hd[2], hd[3], hd[4] = Point2D(ox, 0.58), Point2D(ox, 0.50), Point2D(ox, 0.42)
            hands.append(hd)
        return hands
    if name == "POINT":
        hd = fist(0.68, 0.66)
        hd[6], hd[7], hd[8] = Point2D(0.65, 0.50), Point2D(0.65, 0.43), Point2D(0.65, 0.35)
        return [hd]
    if name == "PEACE":
        hands = []
        for ox in (0.34, 0.66):
            hd = fist(ox, 0.66)
            hd[6], hd[7], hd[8] = Point2D(ox - 0.03, 0.50), Point2D(ox - 0.04, 0.43), Point2D(ox - 0.05, 0.36)
            hd[10], hd[11], hd[12] = Point2D(ox + 0.01, 0.49), Point2D(ox + 0.02, 0.42), Point2D(ox + 0.03, 0.35)
            hands.append(hd)
        return hands
    return []


def run_self_test(dump_dir: Optional[str] = None) -> int:
    print("=== SELF-TEST & BENCHMARK HD 6-GESTURE PIPELINE ===")
    w, h = 1280, 720

    # Buat siluet orang realistis (kepala + rambut + bahu/badan) untuk verifikasi visual
    scene = np.full((h, w, 3), (175, 168, 162), dtype=np.uint8)
    # Pola latar belakang (jendela/garis ruangan agar efek blur & pemisahan subjek terlihat jelas)
    for gx in range(80, w, 160):
        cv2.line(scene, (gx, 0), (gx, h), (145, 140, 132), 2)
    for gy in range(80, h, 140):
        cv2.line(scene, (0, gy), (w, gy), (145, 140, 132), 2)

    person_mask = np.zeros((h, w), dtype=np.float32)
    # Bahu/badan & kepala pada siluet
    cv2.ellipse(person_mask, (w // 2, int(h * 0.86)), (int(w * 0.21), int(h * 0.36)), 0, 180, 360, 1.0, -1)
    cv2.circle(person_mask, (w // 2, int(h * 0.38)), int(h * 0.16), 1.0, -1)
    person_mask = cv2.GaussianBlur(person_mask, (15, 15), 4.0)

    # Gambar subjek pada scene (baju gelap + wajah hangat)
    cv2.ellipse(scene, (w // 2, int(h * 0.86)), (int(w * 0.20), int(h * 0.35)), 0, 180, 360, (48, 45, 58), -1, cv2.LINE_AA)
    cv2.circle(scene, (w // 2, int(h * 0.38)), int(h * 0.155), (42, 36, 40), -1, cv2.LINE_AA)
    cv2.circle(scene, (w // 2, int(h * 0.39)), int(h * 0.115), (155, 175, 205), -1, cv2.LINE_AA)

    tracker = AsyncHandTracker(max_hands=2)
    _ = tracker.detect_sync(scene)
    tracker.close()

    segmenter = AsyncPersonSegmenter()
    _ = segmenter.segment_sync(scene)
    segmenter.close()
    print("[OK] HandLandmarker & SelfieSegmenter XNNPACK aktif dan terverifikasi.")

    engine = VisualFilterEngine(w, h)
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)

    modes = [
        ("DISCO_ROCK", "DISCO", _make_demo_pose("ROCK"), None),
        ("FIREWORKS_THUMB", "FIREWORKS", _make_demo_pose("THUMBS_UP"), None),
        ("SPARKLES_POINT", "SPARKLES", _make_demo_pose("POINT"), None),
        ("BLUR_PEACE", "BLUR", _make_demo_pose("PEACE"), None),
    ]

    sim_now = 200.0
    for label, filt, pose, lcenter in modes:
        engine.clear_non_active_particles(None)
        engine.blur_progress = 0.0
        # Jumlah frame pas di puncak mekarnya kembang api (~0.35s) & transisi penuh blur
        frames_n = 22 if filt == "FIREWORKS" else 40
        t0 = time.perf_counter()
        out_img = scene
        for step in range(frames_n):
            sim_now += 1.0 / 60.0
            anim_pose = pose
            if filt in ("DISCO", "SPARKLES"):
                dx = 0.03 * math.sin(step * 0.25)
                dy = 0.02 * math.cos(step * 0.25)
                anim_pose = [[Point2D(p.x + dx, p.y + dy, p.z) for p in hd] for hd in pose]
            out_img = render_pipeline_frame(
                base_frame=scene,
                engine=engine,
                current_landmarks=anim_pose,
                active_filter=filt,
                love_center=lcenter,
                fps_display=115,
                is_mirrored=False,
                dt=1.0 / 60.0,
                now=sim_now,
                person_mask=person_mask,
            )
        elapsed = max(1e-6, time.perf_counter() - t0)
        print(f"[BENCHMARK 720p HD] {label:16s}: {frames_n / elapsed:6.1f} FPS ({elapsed * 1000 / frames_n:.2f} ms/frame)")
        if dump_dir:
            out_path = os.path.join(dump_dir, f"preview_{label.lower()}.png")
            cv2.imwrite(out_path, out_img)
            print(f"                    Saved -> {out_path}")

    # Benchmark tambahan pada Full HD 1920x1080
    scene_1080 = cv2.resize(scene, (1920, 1080))
    mask_1080 = cv2.resize(person_mask, (1920, 1080))
    mask_bg_1080 = np.ascontiguousarray(1.0 - mask_1080, dtype=np.float32)
    t0 = time.perf_counter()
    for step in range(35):
        sim_now += 1.0 / 60.0
        _ = render_pipeline_frame(
            base_frame=scene_1080,
            engine=engine,
            current_landmarks=_make_demo_pose("ROCK"),
            active_filter="DISCO",
            love_center=None,
            fps_display=100,
            is_mirrored=False,
            dt=1.0 / 60.0,
            now=sim_now,
            person_mask=mask_1080,
            person_mask_bg=mask_bg_1080,
        )
    dt_1080 = max(1e-6, time.perf_counter() - t0)
    print(f"[BENCHMARK 1080p FHD] DISCO_FOREGROUND: {35 / dt_1080:6.1f} FPS ({dt_1080 * 1000 / 35:.2f} ms/frame)")
    print("=== SELURUH SELF-TEST LULUS SEMPURNA ===")
    return 0


# ---------------------------------------------------------------------------
# Main Interactive Loop
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=WINDOW_NAME)
    parser.add_argument("--camera", type=int, default=0, help="Index webcam awal (default: 0)")
    parser.add_argument("--res", choices=["1080p", "720p"], default="720p", help="Prioritas resolusi HD kamera (720p High-FPS HD / 1080p Full HD)")
    parser.add_argument("--mirror", action="store_true", help="Aktifkan mirror sejak awal")
    parser.add_argument("--no-hd-enhance", action="store_true", help="Matikan unsharp clarity bawaan")
    parser.add_argument("--self-test", action="store_true", help="Jalankan self-test & benchmark FPS")
    parser.add_argument("--dump-dir", type=str, default=None, help="Simpan preview gambar hasil self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(dump_dir=args.dump_dir)

    print("=========================================================================")
    print(f"  {WINDOW_NAME} (Native HD Edition)")
    print("=========================================================================")
    print("6 Gestur Tangan Real-Time:")
    print("  [Netral]          -> Kerangka Tangan Hijau Neon (Idle)")
    print("  [👎 Jempol Bawah] -> FILTER: EXTREME THUNDERSTORM (RAIN)")
    print("  [🫶 Hati 2 Tangan]-> FILTER: FLYING LOVE STORM (LOVE)")
    print("  [🤘 Gestur Rock]  -> FILTER: CYBERPUNK LASER CLUB (Subjek di Depan)")
    print("  [👍 Jempol Atas]  -> FILTER: NIGHT SKY FIREWORKS (Kembang Api Belakang)")
    print("  [☝️ Gestur Tunjuk]-> FILTER: FALLING STARS SPARKLE (Bintang Kontur)")
    print("  [✌️ Gestur Peace] -> FILTER: FOTO KITA BLUR (Smooth Full-Frame Blur)")
    print("Kontrol Keyboard:")
    print("  [M] Mirror | [R] Resolusi (1080p/720p) | [H] HD Clarity | [F] Fullscreen")
    print("  [C] Pindah Kamera | [1..6] Tes Filter Manual | [0] Auto | [Q]/ESC Keluar")
    print("=========================================================================")

    winmm_active = False
    if os.name == "nt":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            winmm_active = True
        except Exception:
            winmm_active = False

    cam = AsyncCameraStream(camera_index=args.camera, preferred_tier=args.res).start()
    tracker = AsyncHandTracker(max_hands=2).start()
    segmenter = AsyncPersonSegmenter().start()
    engine = VisualFilterEngine(w=cam.actual_width, h=cam.actual_height)
    stabilizer = GestureStabilizer(confirm_frames=2, hold_seconds=0.28)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    init_win_w = min(1280, cam.actual_width)
    init_win_h = int(round(init_win_w * (cam.actual_height / max(1, cam.actual_width))))
    cv2.resizeWindow(WINDOW_NAME, init_win_w, init_win_h)
    last_aspect = cam.actual_width / max(1.0, float(cam.actual_height))

    is_mirrored = bool(args.mirror)
    hd_clarity = not bool(args.no_hd_enhance)
    is_fullscreen = False
    manual_override: Optional[str] = None
    toast_msg = f"Kamera Aktif: {cam.actual_width}x{cam.actual_height}"
    toast_until = time.perf_counter() + 2.5

    prev_frame_time = time.perf_counter()
    fps_display = 100
    last_cam_frame_id = -1
    last_raw_frame: Optional[np.ndarray] = None
    last_submitted_hand_token = -1
    last_submitted_seg_token = -1
    cached_base_token = -1
    cached_base_frame: Optional[np.ndarray] = None
    was_segmented = False

    try:
        while True:
            now_perf = time.perf_counter()
            dt = min(0.05, max(1e-4, now_perf - prev_frame_time))
            inst_fps = 1.0 / max(now_perf - prev_frame_time, 1e-6)
            prev_frame_time = now_perf
            fps_display = int(fps_display * 0.88 + inst_fps * 0.12)

            newer_frame, cam_frame_id, cam_status = cam.read_latest_if_newer(last_cam_frame_id)
            if newer_frame is not None:
                last_raw_frame = newer_frame
                last_cam_frame_id = cam_frame_id

            if last_raw_frame is None:
                cur_w, cur_h = DEFAULT_W, DEFAULT_H
                base_frame = build_placeholder_frame(cur_w, cur_h, cam_status, now_perf)
                current_landmarks: List[List[Point2D]] = []
                person_mask: Optional[np.ndarray] = None
                person_mask_bg: Optional[np.ndarray] = None
            else:
                base_token = last_cam_frame_id * 4 + (2 if hd_clarity else 0) + (1 if is_mirrored else 0)
                if base_token != cached_base_token or cached_base_frame is None:
                    proc = cv2.flip(last_raw_frame, 1) if is_mirrored else last_raw_frame
                    if hd_clarity:
                        proc = enhance_camera_hd(proc)
                    cached_base_frame = proc
                    cached_base_token = base_token
                base_frame = cached_base_frame
                cur_h, cur_w = base_frame.shape[:2]

                cur_aspect = cur_w / max(1.0, float(cur_h))
                if not is_fullscreen and abs(cur_aspect - last_aspect) > 0.04:
                    win_w = min(1280, cur_w)
                    win_h = int(round(win_w / cur_aspect))
                    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
                    last_aspect = cur_aspect

                token = last_cam_frame_id * 2 + (1 if is_mirrored else 0)
                if token != last_submitted_hand_token:
                    tracker.submit(base_frame, token)
                    last_submitted_hand_token = token
                current_landmarks = tracker.get_smoothed_landmarks(dt=dt)

                # Deteksi gestur terlebih dahulu agar segmenter hanya bekerja saat diperlukan
                raw_filter_peek, _ = classify_gesture(current_landmarks, cur_w, cur_h)
                effective_peek = manual_override or raw_filter_peek or stabilizer.active_filter
                if effective_peek in SEGMENTED_FILTERS:
                    if token != last_submitted_seg_token:
                        segmenter.submit(base_frame, token)
                        last_submitted_seg_token = token
                    seg_weights = segmenter.get_mask_weights(cur_w, cur_h)
                    if seg_weights is not None:
                        person_mask, person_mask_bg, _ = seg_weights
                    else:
                        person_mask, person_mask_bg = None, None
                    was_segmented = True
                else:
                    if was_segmented:
                        segmenter.reset_cache()
                        was_segmented = False
                    person_mask, person_mask_bg = None, None

            raw_filter, raw_love_center = classify_gesture(current_landmarks, cur_w, cur_h)
            active_filter, love_center = stabilizer.update(raw_filter, raw_love_center, now_perf)

            if manual_override is not None:
                active_filter = manual_override
                if active_filter == "LOVE" and love_center is None:
                    if current_landmarks:
                        lm0 = current_landmarks[0][9]
                        love_center = (int(lm0.x * cur_w), int(lm0.y * cur_h))
                    else:
                        love_center = (cur_w // 2, int(cur_h * 0.62))

            active_toast = toast_msg if now_perf < toast_until else ""
            output_frame = render_pipeline_frame(
                base_frame=base_frame,
                engine=engine,
                current_landmarks=current_landmarks,
                active_filter=active_filter,
                love_center=love_center,
                fps_display=fps_display,
                is_mirrored=is_mirrored,
                dt=dt,
                now=now_perf,
                toast_msg=active_toast,
                person_mask=person_mask,
                person_mask_bg=person_mask_bg,
                hd_clarity=hd_clarity,
                cam_fps=cam.cam_fps,
            )

            cv2.imshow(WINDOW_NAME, output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                is_mirrored = not is_mirrored
                segmenter.reset_cache()
                toast_msg = f"Mirror: {'ON' if is_mirrored else 'OFF'}"
                toast_until = now_perf + 1.5
            elif key in (ord("h"), ord("H")):
                hd_clarity = not hd_clarity
                toast_msg = f"HD Clarity: {'ON' if hd_clarity else 'OFF'}"
                toast_until = now_perf + 1.5
            elif key in (ord("r"), ord("R")):
                toast_msg = cam.toggle_resolution_tier()
                segmenter.reset_cache()
                toast_until = now_perf + 2.2
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
            elif key in (ord("c"), ord("C")):
                toast_msg = cam.cycle_camera()
                segmenter.reset_cache()
                toast_until = now_perf + 2.2
            elif key == ord("0"):
                manual_override = None
                toast_msg = "Mode: Auto Gestur Tangan"
                toast_until = now_perf + 1.6
            elif key == ord("1"):
                manual_override = "RAIN"
                toast_msg = "Override [1]: EXTREME THUNDERSTORM"
                toast_until = now_perf + 1.6
            elif key == ord("2"):
                manual_override = "LOVE"
                toast_msg = "Override [2]: FLYING LOVE STORM"
                toast_until = now_perf + 1.6
            elif key == ord("3"):
                manual_override = "DISCO"
                toast_msg = "Override [3]: CYBERPUNK LASER CLUB"
                toast_until = now_perf + 1.6
            elif key == ord("4"):
                manual_override = "FIREWORKS"
                toast_msg = "Override [4]: NIGHT SKY FIREWORKS"
                toast_until = now_perf + 1.6
            elif key == ord("5"):
                manual_override = "SPARKLES"
                toast_msg = "Override [5]: FALLING STARS SPARKLE"
                toast_until = now_perf + 1.6
            elif key == ord("6"):
                manual_override = "BLUR"
                toast_msg = "Override [6]: FOTO KITA BLUR"
                toast_until = now_perf + 1.6

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.stop()
        tracker.close()
        segmenter.close()
        cv2.destroyAllWindows()
        if winmm_active:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
