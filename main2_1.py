# ============================================================
# Spine Posture Detection System — 2 Camera Version
# Camera 1: Laptop webcam (FRONT view)
# Camera 2: Phone IP stream (SIDE view)
#
# SETUP:
#   pip install opencv-python mediapipe
#
# PHONE SETUP (Android):
#   1. Install "IP Webcam" from Play Store
#   2. Open app → tap "Start Server"
#   3. Note IP shown (e.g. 192.168.1.5:8080)
#   4. Set PHONE_IP below to match
#   5. Keep phone & laptop on same WiFi
#
# STABILITY FIXES APPLIED:
#   - EMA (Exponential Moving Average) smoothing on side angle
#   - Landmark visibility gating (ignores low-confidence detections)
#   - Raised confidence thresholds for side landmarker
#   - Median filter smoother available as optional upgrade
# ============================================================
import joblib

model = joblib.load("posture_model.pkl")
import cv2
import math
import urllib.request
import os
import sys
import threading
import time
import numpy as np
from collections import deque
import statistics

# ─────────────────────────────────────────────
# ★ CONFIGURE YOUR PHONE IP HERE
# ─────────────────────────────────────────────
PHONE_IP   = "192.168.1."   # ← change to your phone's IP
PHONE_PORT = "8080"           # ← default IP Webcam port
PHONE_URL  = "http://192.168.1.10:8080/video"

# ─────────────────────────────────────────────
# SECTION 1: Auto-download pose model (one-time)
# ─────────────────────────────────────────────
MODEL_PATH = "pose_landmarker_full.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)

if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading pose model (~30 MB) ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded.")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        sys.exit(1)

# ─────────────────────────────────────────────
# SECTION 2: MediaPipe imports (Windows-safe)
# ─────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import (
    PoseLandmarker, PoseLandmarkerOptions, RunningMode,
)

# ─────────────────────────────────────────────
# SECTION 3: Landmark indices & skeleton edges
# ─────────────────────────────────────────────
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_HIP       = 23
RIGHT_HIP      = 24

# Minimum visibility score to trust a landmark (0.0 - 1.0)
MIN_LANDMARK_VISIBILITY = 0.6

POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
    (17,19),(12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32),
]

# ─────────────────────────────────────────────
# SECTION 4: Smoothers
# ─────────────────────────────────────────────

class AngleSmoother:
    """
    Exponential Moving Average smoother.
    alpha: 0.1 = very smooth/slow, 0.3 = more responsive
    Best for real-time display — low latency.
    """
    def __init__(self, alpha=0.15):
        self.alpha = alpha
        self.value = None

    def update(self, new_val):
        if new_val is None:
            return self.value
        if self.value is None:
            self.value = new_val
        else:
            self.value = self.alpha * new_val + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


class MedianSmoother:
    """
    Rolling median smoother — very resistant to spike noise.
    Slightly more lag than EMA but eliminates outliers cleanly.
    Swap this in place of AngleSmoother if EMA still feels jittery.
    """
    def __init__(self, window=7):
        self.buf = deque(maxlen=window)

    def update(self, val):
        if val is not None:
            self.buf.append(val)
        return statistics.median(self.buf) if self.buf else None

    def reset(self):
        self.buf.clear()


# ─────────────────────────────────────────────
# SECTION 5: Helpers
# ─────────────────────────────────────────────
def to_pixel(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

def draw_skeleton(frame, landmarks, w, h):
    pixels = [to_pixel(lm, w, h) for lm in landmarks]
    for a, b in POSE_CONNECTIONS:
        if a < len(pixels) and b < len(pixels):
            cv2.line(frame, pixels[a], pixels[b], (245, 66, 230), 2)
    for pt in pixels:
        cv2.circle(frame, pt, 4, (245, 117, 66), -1)

def spine_angle(shoulder_mid, hip_mid):
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    return math.degrees(math.atan2(abs(dx), abs(dy)))

def draw_label(frame, text, color):
    """Draw posture label with dark background at top-left."""
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (10, 10), (10+tw+12, 10+th+bl+10), (30,30,30), cv2.FILLED)
    cv2.putText(frame, text, (16, 10+th+4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

def draw_camera_title(frame, title):
    """Draw camera view title at bottom of frame."""
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h-th-16), (w, h), (20,20,20), cv2.FILLED)
    cv2.putText(frame, title, ((w-tw)//2, h-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 2, cv2.LINE_AA)

# ─────────────────────────────────────────────
# SECTION 6: Process a single frame → annotated
# Returns (annotated_frame, angle, is_good, landmarks_found)
# ─────────────────────────────────────────────
def process_frame(frame, landmarker, frame_idx, fps, min_visibility=0.5):
    """
    min_visibility: landmark confidence gate.
                    Use MIN_LANDMARK_VISIBILITY (0.6) for the side cam,
                    0.5 for the front cam.
    """
    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts   = int(frame_idx * (1000.0 / fps))
    result = landmarker.detect_for_video(mp_image, ts)

    angle, is_good, found = None, None, False

    if result.pose_landmarks:
        found     = True
        landmarks = result.pose_landmarks[0]
        draw_skeleton(frame, landmarks, w, h)

        try:
            ls_lm = landmarks[LEFT_SHOULDER]
            rs_lm = landmarks[RIGHT_SHOULDER]
            lh_lm = landmarks[LEFT_HIP]
            rh_lm = landmarks[RIGHT_HIP]

            # ── VISIBILITY GATE ──────────────────────────
            # If MediaPipe isn't confident about any key landmark,
            # skip this frame rather than feeding bad data to the smoother.
            min_vis = min(
                ls_lm.visibility, rs_lm.visibility,
                lh_lm.visibility, rh_lm.visibility
            )
            if min_vis < min_visibility:
                # Skeleton is already drawn for visual feedback,
                # but we don't compute an angle from unreliable points.
                found = False
            else:
                ls = to_pixel(ls_lm, w, h)
                rs = to_pixel(rs_lm, w, h)
                lh = to_pixel(lh_lm, w, h)
                rh = to_pixel(rh_lm, w, h)

                smid = ((ls[0]+rs[0])//2, (ls[1]+rs[1])//2)
                hmid = ((lh[0]+rh[0])//2, (lh[1]+rh[1])//2)

                cv2.line(frame,   smid, hmid, (0,255,255), 3)
                cv2.circle(frame, smid, 7, (0,255,255), -1)
                cv2.circle(frame, hmid, 7, (0,255,255), -1)

                angle  = spine_angle(smid, hmid)
                is_good = angle < 10

        except (IndexError, AttributeError):
            found = False

    return frame, angle, is_good, found

# ─────────────────────────────────────────────
# SECTION 7: Threaded camera reader
# ─────────────────────────────────────────────
class CameraStream:
    def __init__(self, src, name):
        self.name   = name
        self.cap    = cv2.VideoCapture(src)
        self.frame  = None
        self.ret    = False
        self.lock   = threading.Lock()
        self.active = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.active:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret   = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, (self.frame.copy() if self.frame is not None else None)

    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def release(self):
        self.active = False
        self.cap.release()

# ─────────────────────────────────────────────
# SECTION 8: Open cameras
# ─────────────────────────────────────────────
print("[INFO] Opening front camera (laptop webcam)...")
front_cam = CameraStream(0, "FRONT")
if not front_cam.cap.isOpened():
    print("[ERROR] Could not open laptop webcam.")
    sys.exit(1)

print(f"[INFO] Connecting to side camera (phone): {PHONE_URL}")
print("[INFO] (Make sure IP Webcam is running on your phone)")
side_cam = CameraStream(PHONE_URL, "SIDE")

# Give cameras a moment to warm up
time.sleep(1.5)

# ─────────────────────────────────────────────
# SECTION 9: Create two independent landmarkers
# Side landmarker uses higher confidence thresholds
# because MediaPipe is less reliable on side profiles.
# ─────────────────────────────────────────────
def make_front_landmarker():
    opts = PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return PoseLandmarker.create_from_options(opts)

def make_side_landmarker():
    """
    Higher thresholds for side view — MediaPipe is less confident
    on profile angles, so we only accept high-quality detections.
    """
    opts = PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.7,   # raised from 0.5
        min_pose_presence_confidence=0.7,    # raised from 0.5
        min_tracking_confidence=0.7,         # raised from 0.5
        output_segmentation_masks=False,
    )
    return PoseLandmarker.create_from_options(opts)

front_lm = make_front_landmarker()
side_lm  = make_side_landmarker()

# ─────────────────────────────────────────────
# SECTION 10: Angle smoothers
# Using EMA for both; side cam gets a lower alpha (smoother).
# To switch to median filter: replace AngleSmoother with MedianSmoother
# ─────────────────────────────────────────────
front_smoother = AngleSmoother(alpha=0.25)   # front is more stable, can be snappier
side_smoother  = AngleSmoother(alpha=0.15)   # side is noisier, smooth more aggressively

# ─────────────────────────────────────────────
# SECTION 11: Display constants
# ─────────────────────────────────────────────
DISPLAY_W = 640
DISPLAY_H = 480

front_fps = front_cam.fps()
side_fps  = side_cam.fps()
front_idx = 0
side_idx  = 0

print("[INFO] Running — press Q to quit.")
print(f"[INFO] Front FPS: {front_fps:.0f} | Side URL: {PHONE_URL}")

# ─────────────────────────────────────────────
# SECTION 12: Main loop
# ─────────────────────────────────────────────
f_angle_smooth = None
s_angle_smooth = None

while True:
    # ── Read frames ────────────────────────────
    front_ret, front_frame = front_cam.read()
    side_ret,  side_frame  = side_cam.read()

    # ── Front camera processing ─────────────────
    if front_ret and front_frame is not None:
        front_frame = cv2.flip(front_frame, 1)
        front_frame = cv2.resize(front_frame, (DISPLAY_W, DISPLAY_H))
        front_idx  += 1
        front_frame, f_angle_raw, f_good_raw, f_found = process_frame(
            front_frame, front_lm, front_idx, front_fps,
            min_visibility=0.5   # standard threshold for front
        )

        # Apply EMA smoothing — only update smoother if frame was valid
        if f_found and f_angle_raw is not None:
            f_angle_smooth = front_smoother.update(f_angle_raw)
        # else: keep last smoothed value (don't reset on single bad frame)

        if f_angle_smooth is not None:
            f_good = f_angle_smooth < 10
            label  = f"FRONT: {'GOOD' if f_good else 'BAD'} POSTURE ({f_angle_smooth:.1f}deg)"
            color  = (0,210,0) if f_good else (0,0,220)
        elif f_found:
            label, color = "FRONT: Landmarks not visible", (180,180,180)
        else:
            label, color = "FRONT: No person detected", (180,180,180)

        draw_label(front_frame, label, color)
        draw_camera_title(front_frame, "FRONT VIEW  (Laptop Webcam)")
    else:
        front_frame = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
        cv2.putText(front_frame, "FRONT: No Signal", (20, DISPLAY_H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,200), 2)

    # ── Side camera processing ──────────────────
    if side_ret and side_frame is not None:
        side_frame = cv2.resize(side_frame, (DISPLAY_W, DISPLAY_H))
        side_idx  += 1
        side_frame, s_angle_raw, s_good_raw, s_found = process_frame(
            side_frame, side_lm, side_idx, side_fps,
            min_visibility=MIN_LANDMARK_VISIBILITY   # stricter gate for side
        )

        # Apply EMA smoothing — only update if frame passed visibility gate
        if s_found and s_angle_raw is not None:
            s_angle_smooth = side_smoother.update(s_angle_raw)
        # else: hold last good smoothed value

        if s_angle_smooth is not None:
            s_good = s_angle_smooth < 10
            label  = f"SIDE: {'GOOD' if s_good else 'BAD'} POSTURE ({s_angle_smooth:.1f}deg)"
            color  = (0,210,0) if s_good else (0,0,220)
        elif s_found:
            label, color = "SIDE: Landmarks not visible", (180,180,180)
        else:
            label, color = "SIDE: No person detected", (180,180,180)

        draw_label(side_frame, label, color)
        draw_camera_title(side_frame, f"SIDE VIEW  (Phone: {PHONE_IP})")
    else:
        side_frame = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
        cv2.putText(side_frame, "SIDE: Connecting...", (20, DISPLAY_H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,180,180), 2)
        cv2.putText(side_frame, f"URL: {PHONE_URL}", (20, DISPLAY_H//2+40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150,150,150), 1)

    # ── Combined verdict using ML ─────────────────
    prediction = None

    if f_angle_smooth is not None and s_angle_smooth is not None:
        try:
            prediction = model.predict([[f_angle_smooth, s_angle_smooth]])[0]
        except Exception:
            prediction = None

    if prediction == 0:
        overall_text  = "OVERALL: GOOD POSTURE (ML)"
        overall_color = (0,210,0)
    elif prediction == 1:
        overall_text  = "OVERALL: BAD POSTURE (ML)"
        overall_color = (0,0,220)
    else:
        overall_text  = "OVERALL: Waiting for posture data..."
        overall_color = (180,180,180)

    # ── Stitch side by side ─────────────────────
    combined = np.hstack([front_frame, side_frame])
    cv2.line(combined, (DISPLAY_W, 0), (DISPLAY_W, DISPLAY_H), (80,80,80), 2)

    # Overall verdict bar at the bottom
    bar_h = 44
    bar   = np.full((bar_h, combined.shape[1], 3), (30,30,30), dtype=np.uint8)
    (bw, bh), _ = cv2.getTextSize(overall_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(bar, overall_text,
                ((combined.shape[1]-bw)//2, (bar_h+bh)//2 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, overall_color, 2, cv2.LINE_AA)

    display = np.vstack([combined, bar])

    cv2.imshow("Spine Posture Detection — 2 Cameras", display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Quitting...")
        break

# ─────────────────────────────────────────────
# SECTION 13: Release resources
# ─────────────────────────────────────────────
front_cam.release()
side_cam.release()
cv2.destroyAllWindows()
front_lm.close()
side_lm.close()
print("[INFO] Done.")