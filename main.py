# ============================================================
# Spine Posture Detection System
# Compatible with: mediapipe 0.10.30+ | Python 3.13 | Windows
#
# SETUP:
#   pip install opencv-python mediapipe
#   (pose model downloads automatically on first run ~30 MB)
# ============================================================

import cv2
import math
import urllib.request
import os
import sys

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
    print(f"[INFO] Downloading pose model (~30 MB) ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded successfully.")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print(f"  Download manually from:\n  {MODEL_URL}")
        sys.exit(1)

# ─────────────────────────────────────────────
# SECTION 2: MediaPipe Tasks API imports
# NOTE: mediapipe.framework is NOT available on Windows.
#       We draw landmarks manually with OpenCV instead.
# ─────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

# ─────────────────────────────────────────────
# SECTION 3: Landmark index constants
# ─────────────────────────────────────────────
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_HIP       = 23
RIGHT_HIP      = 24

# Full set of skeleton connections (pairs of landmark indices)
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
    (17,19),(12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32),
]

# ─────────────────────────────────────────────
# SECTION 4: Helper — normalised landmark → pixel
# ─────────────────────────────────────────────
def to_pixel(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

# ─────────────────────────────────────────────
# SECTION 5: Draw skeleton using pure OpenCV
# (no mediapipe.framework dependency)
# ─────────────────────────────────────────────
def draw_skeleton(frame, landmarks, w, h):
    pixels = [to_pixel(lm, w, h) for lm in landmarks]
    # Draw connection lines
    for a, b in POSE_CONNECTIONS:
        if a < len(pixels) and b < len(pixels):
            cv2.line(frame, pixels[a], pixels[b], (245, 66, 230), 2)
    # Draw joint circles
    for pt in pixels:
        cv2.circle(frame, pt, 4, (245, 117, 66), -1)

# ─────────────────────────────────────────────
# SECTION 6: Helper — spine angle vs vertical
# ─────────────────────────────────────────────
def calculate_spine_angle(shoulder_mid, hip_mid):
    """Returns angle (degrees) from vertical. 0° = perfectly upright."""
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    return math.degrees(math.atan2(abs(dx), abs(dy)))

# ─────────────────────────────────────────────
# SECTION 7: Create PoseLandmarker
# ─────────────────────────────────────────────
options = PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_segmentation_masks=False,
)
landmarker = PoseLandmarker.create_from_options(options)

# ─────────────────────────────────────────────
# SECTION 8: Open webcam
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    sys.exit(1)

fps       = cap.get(cv2.CAP_PROP_FPS) or 30.0
frame_idx = 0
print("[INFO] Spine Posture Detection running — press Q to quit.")

# ─────────────────────────────────────────────
# SECTION 9: Main real-time loop
# ─────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Frame grab failed — retrying...")
        continue

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    frame_idx += 1

    # Convert BGR → RGB for MediaPipe
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp_ms = int(frame_idx * (1000.0 / fps))
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    posture_text  = "No person detected"
    posture_color = (180, 180, 180)

    # ─────────────────────────────────────────
    # SECTION 10: Process landmarks if detected
    # ─────────────────────────────────────────
    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]

        # Draw full skeleton (pure OpenCV, no framework dependency)
        draw_skeleton(frame, landmarks, w, h)

        try:
            # Extract 4 key landmarks
            ls = to_pixel(landmarks[LEFT_SHOULDER],  w, h)
            rs = to_pixel(landmarks[RIGHT_SHOULDER], w, h)
            lh = to_pixel(landmarks[LEFT_HIP],       w, h)
            rh = to_pixel(landmarks[RIGHT_HIP],      w, h)

            # SECTION 11: Midpoints of shoulders and hips
            shoulder_mid = ((ls[0]+rs[0])//2, (ls[1]+rs[1])//2)
            hip_mid      = ((lh[0]+rh[0])//2, (lh[1]+rh[1])//2)

            # SECTION 12: Draw spine line
            cv2.line(frame,   shoulder_mid, hip_mid, (0, 255, 255), 3)
            cv2.circle(frame, shoulder_mid, 7, (0, 255, 255), -1)
            cv2.circle(frame, hip_mid,      7, (0, 255, 255), -1)

            # SECTION 13: Calculate angle and classify posture
            angle = calculate_spine_angle(shoulder_mid, hip_mid)
            if angle < 10:
                posture_text  = f"GOOD POSTURE  ({angle:.1f} deg)"
                posture_color = (0, 210, 0)
            else:
                posture_text  = f"BAD POSTURE  ({angle:.1f} deg)"
                posture_color = (0, 0, 220)

        except (IndexError, AttributeError):
            posture_text  = "Landmarks not visible"
            posture_color = (180, 180, 180)

    # ─────────────────────────────────────────
    # SECTION 14: Overlay posture label
    # ─────────────────────────────────────────
    (tw, th), bl = cv2.getTextSize(posture_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(frame, (10, 10), (10+tw+12, 10+th+bl+10), (30, 30, 30), cv2.FILLED)
    cv2.putText(frame, posture_text, (16, 10+th+4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, posture_color, 2, cv2.LINE_AA)

    cv2.imshow("Spine Posture Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Quitting...")
        break

# ─────────────────────────────────────────────
# SECTION 15: Release resources
# ─────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
landmarker.close()
print("[INFO] Done.")