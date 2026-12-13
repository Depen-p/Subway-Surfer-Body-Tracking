"""
Subway Surfers body controller (YOLO pose)
  move left = A, move right = D, jump = W, crouch = S

Install : pip install ultralytics opencv-python pynput
Run     : python subway_movement.py   (open Subway Surfers, then click its window)
Keys    : camera window -> Q quit, C recalibrate
          any window    -> F8 pause/resume sending keys, F9 quit
Stand still in the middle for about a second to calibrate.
"""
import math
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from pynput import keyboard as kb
from pynput.keyboard import Controller
from ultralytics import YOLO

# =====================================================
# SETTINGS (tune these if detection feels off)
# =====================================================
MODEL_NAME = "yolo26n-pose.pt"      # falls back to yolo11n-pose.pt if missing
FALLBACK_MODEL = "yolo11n-pose.pt"
USE_OPENVINO = False                # True = export once to OpenVINO, usually faster on Intel CPUs
CAMERA_INDEX = 0
MIRROR = True                       # mirror view so your LEFT = screen LEFT
CAP_WIDTH, CAP_HEIGHT = 320, 240    # camera size (smaller = faster)
INFER_SIZE = 320                    # model input size (multiple of 32). 256 = faster, 416 = more accurate

KP_CONF = 0.5           # min confidence for a keypoint to be trusted
FILTER_MIN_CUTOFF = 1.5 # smoothing when standing still (lower = steadier)
FILTER_BETA = 10.0      # how fast smoothing turns off when you move (higher = less delay)
FILTER_D_CUTOFF = 3.0   # smoothing of the speed estimate (higher = faster jump/crouch reaction)
LANE_LOOKAHEAD = 0.08   # seconds: predict where you are going, so lane keys fire earlier

LANE_MARGIN = 0.03      # hysteresis (fraction of width) to stop lane flicker
JUMP_UP = 0.35          # rise (in shoulder-widths) to start a jump
JUMP_DOWN = 0.15        # rise below this ends a jump
JUMP_SPEED = 2.0        # shoulder-widths per second upward = early jump
CROUCH_DOWN = 0.40      # drop (in shoulder-widths) to count as crouching
CROUCH_SPEED = 2.0      # shoulder-widths per second downward = early crouch
MIN_JUMP_TIME = 0.25    # seconds a jump stays active
LANDING_IGNORE = 0.35   # seconds after landing where crouch is ignored (knees bend on landing)
CALIBRATION_FRAMES = 20 # frames of standing still to auto-calibrate

KEYS = {"LEFT": "a", "RIGHT": "d", "JUMP": "w", "CROUCH": "s"}
KEY_HOLD = 0.03         # seconds a key is held down
KEY_GAP = 0.02          # pause between two keys (e.g. LEFT, LEFT)

NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 0, 5, 6, 11, 12
LANES = ("LEFT", "MIDDLE", "RIGHT")


# =====================================================
# GAME KEYS (background thread, never blocks the camera)
# =====================================================
class KeySender:
    def __init__(self):
        self.enabled = True
        self.keyboard = Controller()
        self.queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            key = self.queue.get()
            self.keyboard.press(key)
            time.sleep(KEY_HOLD)
            self.keyboard.release(key)
            time.sleep(KEY_GAP)

    def send(self, action):
        if self.enabled:
            self.queue.put(KEYS[action])


class Hotkeys:
    """F8 / F9 work even when the game window is focused."""

    def __init__(self, sender):
        self.sender = sender
        self.stop = False
        kb.Listener(on_press=self._on_press, daemon=True).start()

    def _on_press(self, key):
        if key == kb.Key.f9:
            self.stop = True
        elif key == kb.Key.f8:
            self.sender.enabled = not self.sender.enabled
            print("Sending keys:", self.sender.enabled)


# =====================================================
# CAMERA (own thread, keeps only the NEWEST frame -> no lag buildup)
# =====================================================
class LatestFrameCamera:
    def __init__(self, index, width, height):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # DirectShow = lower latency on Windows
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
# (Casiez et al. 2012, https://gery.casiez.net/1euro/)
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
    """Keypoints -> smoothed (x, y, shoulder width, x speed, y speed), all in fractions of frame width."""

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
        if conf[L_HIP] >= KP_CONF and conf[R_HIP] >= KP_CONF:  # hips are a bonus for the lane
            x = (x + (kp[L_HIP][0] + kp[R_HIP][0]) / 2 / width) / 2
        scale = max(abs(ls[0] - rs[0]), 1.0 / width)
        self.scale = scale if self.scale is None else self.scale * 0.8 + scale * 0.2
        return self.fx(x, t), self.fy(y, t), self.scale, self.fx.dx, self.fy.dx


# =====================================================
# MOVES: calibration + lane + jump/crouch
# =====================================================
class MoveDetector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calib, self.baseline = [], None
        self.lane, self.posture = "MIDDLE", "STANDING"
        self.jump_start = self.jump_end = -1e9

    @property
    def calibrated(self):
        return self.baseline is not None

    def update(self, x, y, scale, vx, vy, t):
        """Returns new actions this frame: 'LEFT', 'RIGHT', 'JUMP', 'CROUCH'."""
        if not self.calibrated:
            self.calib.append(y)
            if len(self.calib) >= CALIBRATION_FRAMES:
                self.baseline = sum(self.calib) / len(self.calib)
                print("Calibrated!")
            return []

        actions = []
        rise = (self.baseline - y) / scale  # > 0 body went UP, < 0 DOWN (in shoulder-widths)
        speed = -vy / scale                 # > 0 moving up

        if self.posture == "JUMPING":
            if t - self.jump_start > MIN_JUMP_TIME and rise < JUMP_DOWN:
                self.posture, self.jump_end = "STANDING", t
        elif rise > JUMP_UP or (speed > JUMP_SPEED and rise > JUMP_DOWN):
            self.posture, self.jump_start = "JUMPING", t
            actions.append("JUMP")
        elif self.posture == "CROUCHING":
            if rise > -CROUCH_DOWN / 2:
                self.posture = "STANDING"
        elif t - self.jump_end > LANDING_IGNORE and (
                rise < -CROUCH_DOWN or (speed < -CROUCH_SPEED and rise < -CROUCH_DOWN / 2)):
            self.posture = "CROUCHING"
            actions.append("CROUCH")

        if self.posture == "STANDING":  # slowly follow the player's natural height
            self.baseline = self.baseline * 0.97 + y * 0.03

        # Lane with hysteresis around the 1/3 and 2/3 lines (using where you are heading)
        x += vx * LANE_LOOKAHEAD
        m, new = LANE_MARGIN, self.lane
        if self.lane == "MIDDLE":
            new = "LEFT" if x < 1 / 3 - m else ("RIGHT" if x > 2 / 3 + m else "MIDDLE")
        elif self.lane == "LEFT" and x > 1 / 3 + m:
            new = "MIDDLE"
        elif self.lane == "RIGHT" and x < 2 / 3 - m:
            new = "MIDDLE"
        if new != self.lane:
            actions.append("RIGHT" if LANES.index(new) > LANES.index(self.lane) else "LEFT")
            self.lane = new
        return actions


# =====================================================
# MODEL
# =====================================================
def pick_device():
    import torch
    if torch.cuda.is_available():
        return 0, True  # GPU + half precision
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", False
    return "cpu", False


def load_model(device):
    name = MODEL_NAME
    try:
        model = YOLO(name)
    except Exception:
        print(f"Could not load {MODEL_NAME}, using {FALLBACK_MODEL}")
        name = FALLBACK_MODEL
        model = YOLO(name)
    if USE_OPENVINO and device == "cpu":
        folder = Path(name.replace(".pt", "_openvino_model"))
        try:
            if not folder.exists():
                model.export(format="openvino", imgsz=INFER_SIZE)  # one time only
            return YOLO(str(folder), task="pose")
        except Exception as exc:
            print("OpenVINO not used:", exc)
    return model


def detect(model, frame, device, half):
    return model.predict(frame, imgsz=INFER_SIZE, conf=0.4, max_det=3,
                         device=device, verbose=False)[0]


def pick_main_person(result):
    """Use only ONE player: the biggest (closest) person in view."""
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in result.boxes.xyxy.tolist()]
    return int(np.argmax(areas))


# =====================================================
# DRAWING
# =====================================================
def draw_hud(frame, detector, body, fps, last_action, keys_on):
    h, w = frame.shape[:2]
    for lx in (w // 3, 2 * w // 3):
        cv2.line(frame, (lx, 0), (lx, h), (255, 255, 255), 1)
    for text, cx in (("LEFT", w // 6), ("MIDDLE", w // 2), ("RIGHT", 5 * w // 6)):
        cv2.putText(frame, text, (cx - 25, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    if body is None:
        status, color = "No player - show your shoulders", (0, 0, 255)
    elif not detector.calibrated:
        status, color = f"Calibrating... {len(detector.calib)}/{CALIBRATION_FRAMES}", (0, 200, 255)
    else:
        status, color = f"{detector.lane} | {detector.posture}", (0, 255, 255)
        x, y = body[0] * w, body[1] * w
        cv2.line(frame, (0, int(detector.baseline * w)), (w, int(detector.baseline * w)), (255, 0, 255), 1)
        cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 255), -1)
    cv2.putText(frame, status, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.putText(frame, f"FPS {fps:.0f}" + ("" if keys_on else "  KEYS OFF"), (w - 120, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    if last_action:
        cv2.putText(frame, last_action, (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


# =====================================================
# MAIN
# =====================================================
def main():
    device, half = pick_device()
    print(f"Using device: {device}  (CPU is slower; a GPU helps a lot)")
    print("Loading AI pose model...")
    model = load_model(device)
    detect(model, np.zeros((CAP_HEIGHT, CAP_WIDTH, 3), np.uint8), device, half)  # warm-up

    camera = LatestFrameCamera(CAMERA_INDEX, CAP_WIDTH, CAP_HEIGHT)
    if not camera.running:
        print("Error: Cannot access webcam!")
        return
    sender = KeySender()
    hotkeys = Hotkeys(sender)
    tracker, detector = BodyTracker(), MoveDetector()
    print("Camera started!  Q = quit, C = recalibrate | F8 = pause keys, F9 = quit")
    print("Stand still in the middle for a second to calibrate.")

    last_id, fps, prev_t = -1, 0.0, time.perf_counter()
    last_action, last_action_t = "", 0.0
    while not hotkeys.stop:
        frame_id, frame = camera.read()
        if frame is None or frame_id == last_id:
            time.sleep(0.001)  # no new frame yet
            continue
        last_id = frame_id
        if MIRROR:
            frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - prev_t, 1e-3)
        prev_t = now

        result = detect(model, frame, device, half)
        idx = pick_main_person(result)
        body = None
        if idx is not None:
            kp = result.keypoints.xy[idx].cpu().numpy()
            conf = result.keypoints.conf[idx].cpu().numpy()
            for (px, py), c in zip(kp, conf):
                if c >= KP_CONF:
                    cv2.circle(frame, (int(px), int(py)), 3, (0, 255, 0), -1)
            body = tracker.update(kp, conf, frame.shape[1], now)

        if body is None:
            tracker.reset()  # lost the player: no fake speed when he comes back
            if not detector.calibrated:
                detector.calib.clear()
        else:
            for action in detector.update(*body, now):
                sender.send(action)
                last_action, last_action_t = f"{action} ({KEYS[action]})", now
                print("ACTION:", last_action)

        draw_hud(frame, detector, body, fps, last_action if now - last_action_t < 0.8 else "", sender.enabled)
        cv2.imshow("Subway Movement AI", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            detector.reset()
            print("Recalibrating...")

    camera.release()
    cv2.destroyAllWindows()
    print("Program stopped.")


if __name__ == "__main__":
    main()
