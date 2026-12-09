"""
Camera + body tracking only (YOLO pose).
No game keys, no jump/lane/crouch detection.

Install : pip install ultralytics opencv-python
Run     : python camera_and_tracking.py      (Q = quit)
"""
import math
import os
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO

# =====================================================
# SETTINGS
# =====================================================
MODEL_NAME = "yolo26n-pose.pt"      # falls back to yolo11n-pose.pt if missing
FALLBACK_MODEL = "yolo11n-pose.pt"
CAMERA_INDEX = 0
MIRROR = True                       # mirror view so your LEFT = screen LEFT
CAP_WIDTH, CAP_HEIGHT = 320, 240    # camera size (smaller = faster)
INFER_SIZE = 320                    # model input size (multiple of 32)

KP_CONF = 0.5            # min confidence for a keypoint to be trusted
FILTER_MIN_CUTOFF = 1.5  # smoothing when standing still (lower = steadier)
FILTER_BETA = 10.0       # how fast smoothing turns off when you move
FILTER_D_CUTOFF = 3.0    # smoothing of the speed estimate

NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 0, 5, 6, 11, 12


# =====================================================
# CAMERA (own thread, keeps only the NEWEST frame -> no lag buildup)
# =====================================================
class LatestFrameCamera:
    def __init__(self, index, width, height):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.frame_id = None, 0
        self.lock = threading.Lock()
        self.running = self.cap.isOpened()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.frame_id = frame, self.frame_id + 1

    def read(self):
        with self.lock:
            return self.frame_id, self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# =====================================================
# SMOOTHING: One Euro filter
# steady when you stand still, almost no delay when you move fast
# =====================================================
class OneEuro:
    def __init__(self, min_cutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA, d_cutoff=FILTER_D_CUTOFF):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = 0.0  # smoothed speed (units per second)

    @staticmethod
    def _alpha(dt, cutoff):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(dt, self.d_cutoff)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(dt, self.min_cutoff + self.beta * abs(self.dx))
        self.x = a * x + (1 - a) * self.x
        return self.x


class BodyTracker:
    """Keypoints -> smoothed (x, y, shoulder width, x speed, y speed), in fractions of frame width."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fx, self.fy, self.scale = OneEuro(), OneEuro(), None

    def update(self, kp, conf, width, t):
        # Only the SHOULDERS are required -> works with upper body only
        if conf[L_SHOULDER] < KP_CONF or conf[R_SHOULDER] < KP_CONF:
            return None
        ls, rs = kp[L_SHOULDER] / width, kp[R_SHOULDER] / width
        x, y = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2
        if conf[L_HIP] >= KP_CONF and conf[R_HIP] >= KP_CONF:  # hips are a bonus for x
            x = (x + (kp[L_HIP][0] + kp[R_HIP][0]) / 2 / width) / 2
        scale = max(abs(ls[0] - rs[0]), 1.0 / width)
        self.scale = scale if self.scale is None else self.scale * 0.8 + scale * 0.2
        return self.fx(x, t), self.fy(y, t), self.scale, self.fx.dx, self.fy.dx


# =====================================================
# MODEL
# =====================================================
def pick_device():
    import torch
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model():
    try:
        return YOLO(MODEL_NAME)
    except Exception:
        print(f"Could not load {MODEL_NAME}, using {FALLBACK_MODEL}")
        return YOLO(FALLBACK_MODEL)


def detect(model, frame, device):
    return model.predict(frame, imgsz=INFER_SIZE, conf=0.4, max_det=3,
                         device=device, verbose=False)[0]


def pick_main_person(result):
    """Use only ONE player: the biggest (closest) person in view."""
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in result.boxes.xyxy.tolist()]
    return int(np.argmax(areas))


# =====================================================
# MAIN
# =====================================================
def main():
    device = pick_device()
    print(f"Using device: {device}")
    print("Loading AI pose model...")
    model = load_model()
    detect(model, np.zeros((CAP_HEIGHT, CAP_WIDTH, 3), np.uint8), device)  # warm-up

    camera = LatestFrameCamera(CAMERA_INDEX, CAP_WIDTH, CAP_HEIGHT)
    if not camera.running:
        print("Error: Cannot access webcam!")
        return

    tracker = BodyTracker()
    print("Camera started! Press Q to quit.")

    last_id, fps, prev_t = -1, 0.0, time.perf_counter()
    while True:
        frame_id, frame = camera.read()
        if frame is None or frame_id == last_id:
            time.sleep(0.001)  # no new frame yet
            continue
        last_id = frame_id

        if MIRROR:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - prev_t, 1e-3)
        prev_t = now

        result = detect(model, frame, device)
        idx = pick_main_person(result)
        body = None
        if idx is not None:
            kp = result.keypoints.xy[idx].cpu().numpy()
            conf = result.keypoints.conf[idx].cpu().numpy()
            for (px, py), c in zip(kp, conf):  # draw every confident body point
                if c >= KP_CONF:
                    cv2.circle(frame, (int(px), int(py)), 3, (0, 255, 0), -1)
            body = tracker.update(kp, conf, w, now)

        if body is None:
            tracker.reset()  # lost the player: no fake speed when they come back
            cv2.putText(frame, "No player - show your shoulders", (8, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        else:
            x, y, scale, vx, vy = body
            cv2.circle(frame, (int(x * w), int(y * w)), 5, (0, 255, 255), -1)
            cv2.putText(frame, f"x={x:.2f} y={y:.2f} shoulders={scale:.2f}", (8, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.putText(frame, f"FPS {fps:.0f}", (w - 80, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.imshow("Camera + Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    print("Program stopped.")


if __name__ == "__main__":
    main()