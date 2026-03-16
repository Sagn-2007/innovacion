# ============================================================
# Spine Posture Detection System — 2 Camera Version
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

# ─────────────────────────────────────────────
# PHONE CONFIG
# ─────────────────────────────────────────────
PHONE_IP = "192.168.1.5"
PHONE_URL = "http://192.168.1.10:8080/video"

# ─────────────────────────────────────────────
# Download pose model if needed
# ─────────────────────────────────────────────
MODEL_PATH = "pose_landmarker_full.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)

if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading pose model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# ─────────────────────────────────────────────
# MediaPipe imports
# ─────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

# Landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
def to_pixel(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

def spine_angle(shoulder_mid, hip_mid):
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    return math.degrees(math.atan2(abs(dx), abs(dy)))

def draw_label(frame, text, color):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (10, 10), (10+tw+12, 10+th+bl+10), (30,30,30), cv2.FILLED)
    cv2.putText(frame, text, (16, 10+th+4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

def draw_camera_title(frame, title):
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h-th-16), (w, h), (20,20,20), cv2.FILLED)
    cv2.putText(frame, title, ((w-tw)//2, h-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 2)

# ─────────────────────────────────────────────
# Frame processing
# ─────────────────────────────────────────────
def process_frame(frame, landmarker, frame_idx, fps):

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts = int(frame_idx * (1000.0 / fps))

    result = landmarker.detect_for_video(mp_image, ts)

    angle = None
    found = False

    if result.pose_landmarks:

        found = True
        landmarks = result.pose_landmarks[0]

        try:
            ls = to_pixel(landmarks[LEFT_SHOULDER], w, h)
            rs = to_pixel(landmarks[RIGHT_SHOULDER], w, h)
            lh = to_pixel(landmarks[LEFT_HIP], w, h)
            rh = to_pixel(landmarks[RIGHT_HIP], w, h)

            smid = ((ls[0]+rs[0])//2,(ls[1]+rs[1])//2)
            hmid = ((lh[0]+rh[0])//2,(lh[1]+rh[1])//2)

            cv2.line(frame, smid, hmid, (0,255,255),3)

            angle = spine_angle(smid,hmid)

        except:
            found = False

    return frame, angle, found

# ─────────────────────────────────────────────
# Camera stream thread
# ─────────────────────────────────────────────
class CameraStream:

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.frame=None
        self.ret=False
        self.lock=threading.Lock()
        self.active=True

        self.thread = threading.Thread(target=self.update,daemon=True)
        self.thread.start()

    def update(self):

        while self.active:
            ret,frame=self.cap.read()
            with self.lock:
                self.ret=ret
                self.frame=frame

    def read(self):
        with self.lock:
            return self.ret,self.frame.copy() if self.frame is not None else None

    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) or 30

    def release(self):
        self.active=False
        self.cap.release()

# ─────────────────────────────────────────────
# Start cameras
# ─────────────────────────────────────────────
front_cam = CameraStream(0)
side_cam = CameraStream(PHONE_URL)

time.sleep(1.5)

# ─────────────────────────────────────────────
# Create landmarkers
# ─────────────────────────────────────────────
def make_landmarker():

    options = PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1
    )

    return PoseLandmarker.create_from_options(options)

front_lm = make_landmarker()
side_lm = make_landmarker()

DISPLAY_W=640
DISPLAY_H=480

front_idx=0
side_idx=0

# side camera smoothing memory
side_missing=0
SIDE_MAX_MISSING=8

cv2.namedWindow("Spine Posture Detection — 2 Cameras",cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Spine Posture Detection — 2 Cameras",
cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
f_angle=None
s_angle=None

while True:

    front_ret,front_frame=front_cam.read()
    side_ret,side_frame=side_cam.read()

    if front_ret and front_frame is not None:

        front_frame=cv2.flip(front_frame,1)
        front_frame=cv2.resize(front_frame,(DISPLAY_W,DISPLAY_H))

        front_idx+=1

        front_frame,f_angle,f_found = process_frame(
        front_frame,front_lm,front_idx,30)

        if f_found and f_angle is not None:

            posture="GOOD" if f_angle<10 else "BAD"
            color=(0,210,0) if posture=="GOOD" else (0,0,220)

            label=f"FRONT: {posture} POSTURE ({f_angle:.1f}deg)"

        else:
            label="FRONT: No person detected"
            color=(180,180,180)

        draw_label(front_frame,label,color)
        draw_camera_title(front_frame,"FRONT VIEW")

    if side_ret and side_frame is not None:

        side_frame=cv2.resize(side_frame,(DISPLAY_W,DISPLAY_H))
        side_idx+=1

        side_frame,s_angle,s_found = process_frame(
        side_frame,side_lm,side_idx,30)

        if s_found and s_angle is not None:

            side_missing=0
            posture="GOOD" if s_angle<10 else "BAD"
            color=(0,210,0) if posture=="GOOD" else (0,0,220)

            label=f"SIDE: {posture} POSTURE ({s_angle:.1f}deg)"

        else:

            side_missing+=1

            if side_missing<SIDE_MAX_MISSING:
                label="SIDE: Tracking..."
                color=(180,180,180)
            else:
                label="SIDE: No person detected"
                color=(180,180,180)

        draw_label(side_frame,label,color)
        draw_camera_title(side_frame,"SIDE VIEW")

    # ───────────────── ML prediction ─────────────────

    prediction=None
    confidence=None

    if f_angle is not None and s_angle is not None:

        try:
            probs=model.predict_proba([[f_angle,s_angle]])[0]
            prediction=np.argmax(probs)
            confidence=probs[prediction]*100
        except:
            prediction=None

    if prediction==0 and confidence is not None:

        overall_text=f"OVERALL: GOOD POSTURE ({confidence:.1f}%)"
        overall_color=(0,210,0)

    elif prediction==1 and confidence is not None:

        overall_text=f"OVERALL: BAD POSTURE ({confidence:.1f}%)"
        overall_color=(0,0,220)

    else:

        overall_text="OVERALL: Waiting for posture data..."
        overall_color=(180,180,180)

    combined=np.hstack([front_frame,side_frame])

    bar=np.full((44,combined.shape[1],3),(30,30,30),dtype=np.uint8)

    (bw,bh),_=cv2.getTextSize(overall_text,
    cv2.FONT_HERSHEY_SIMPLEX,0.9,2)

    cv2.putText(bar,overall_text,
    ((combined.shape[1]-bw)//2,28),
    cv2.FONT_HERSHEY_SIMPLEX,0.9,overall_color,2)

    display=np.vstack([combined,bar])

    cv2.imshow("Spine Posture Detection — 2 Cameras",display)

    if cv2.waitKey(1)&0xFF==ord('q'):
        break

front_cam.release()
side_cam.release()

cv2.destroyAllWindows()
front_lm.close()
side_lm.close()