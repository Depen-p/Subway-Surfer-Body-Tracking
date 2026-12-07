import time
import cv2
from ultralytics import YOLO

# =====================================================
# SETTINGS (tune these if detection feels off)
# =====================================================
MODEL_NAME = "yolo26n-pose.pt"      # falls back to yolo11n-pose.pt if missing
FALLBACK_MODEL = "yolo11n-pose.pt"  # try "yolo11s-pose.pt" for better accuracy
CAMERA_INDEX = 0
MIRROR = True                       # mirror view so your LEFT = screen LEFT

KP_CONF = 0.5          # min confidence for a keypoint to be trusted
SMOOTHING = 0.5        # 0..1, higher = smoother but slower to react

LANE_MARGIN = 0.04     # hysteresis (fraction of width) to stop lane flicker
JUMP_UP = 0.35         # rise (in shoulder-widths) to start a jump
JUMP_DOWN = 0.15       # rise below this ends a jump
JUMP_SPEED = 2.5       # shoulder-widths per second (fast upward = jump)
CROUCH_DOWN = 0.40     # drop (in shoulder-widths) to count as crouching
MIN_JUMP_TIME = 0.25   # seconds a jump stays active
CALIBRATION_FRAMES = 25  # frames of standing still to auto-calibrate

NOSE, L_SHOULDER, R_SHOULDER = 0, 5, 6
L_HIP, R_HIP = 11, 12


# =====================================================
# HELPERS
# =====================================================
def ema(old, new, alpha=SMOOTHING):
    """Exponential moving average to smooth noisy keypoints."""
    return new if old is None else old * alpha + new * (1 - alpha)


def pick_main_person(result):
    """Use only ONE player: the biggest (closest) person in view."""
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None
    best, best_area = None, 0
    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best, best_area = i, area
    return best


def load_model():
    try:
        return YOLO(MODEL_NAME)
    except Exception:
        print(f"Could not load {MODEL_NAME}, using {FALLBACK_MODEL}")
        return YOLO(FALLBACK_MODEL)


# =====================================================
# MAIN
# =====================================================
def main():
    print("Loading AI Pose Model...")
    model = load_model()

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Error: Cannot access webcam!")
        return

    print("Camera started!  Q = quit, C = recalibrate")
    print("Stand still in the middle for a second to calibrate.")

    # Smoothed values
    sm_x = sm_y = sm_scale = None

    # Calibration (standing baseline)
    baseline_y = None
    calib_samples = []

    # State
    lane = "MIDDLE"
    posture = "STANDING"
    jump_start = 0.0
    prev_y = None
    prev_t = None
    last_action = ""
    last_action_time = 0.0

    def fire(action):
        """This is where you send the move to the game."""
        nonlocal last_action, last_action_time
        last_action, last_action_time = action, time.perf_counter()
        print("ACTION:", action)

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Cannot read camera.")
            break

        if MIRROR:
            frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape
        line1, line2 = width // 3, (width * 2) // 3
        now = time.perf_counter()

        results = model(frame, verbose=False, conf=0.4)
        result = results[0]

        # Draw skeleton + boxes once per frame
        frame = result.plot()

        # Lane lines + labels
        for lx in (line1, line2):
            cv2.line(frame, (lx, 0), (lx, height), (255, 255, 255), 2)
        for text, cx in (("LEFT", line1 // 2), ("MIDDLE", width // 2),
                         ("RIGHT", (line2 + width) // 2)):
            cv2.putText(frame, text, (cx - 40, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2)

        idx = pick_main_person(result)
        tracked = False

        if idx is not None:
            kp = result.keypoints.xy[idx].cpu().numpy()
            conf = result.keypoints.conf[idx].cpu().numpy()

            # Only the SHOULDERS are required -> works with upper body only
            if conf[L_SHOULDER] >= KP_CONF and conf[R_SHOULDER] >= KP_CONF:
                tracked = True
                ls, rs = kp[L_SHOULDER], kp[R_SHOULDER]

                raw_x = (ls[0] + rs[0]) / 2
                raw_y = (ls[1] + rs[1]) / 2
                raw_scale = max(abs(ls[0] - rs[0]), 1.0)  # shoulder width in px

                # Hips are a bonus: use them for the lane position if visible
                if conf[L_HIP] >= KP_CONF and conf[R_HIP] >= KP_CONF:
                    raw_x = (raw_x + (kp[L_HIP][0] + kp[R_HIP][0]) / 2) / 2

                sm_x = ema(sm_x, raw_x)
                sm_y = ema(sm_y, raw_y)
                sm_scale = ema(sm_scale, raw_scale, 0.8)

        if not tracked:
            # Lost the player: reset velocity so we don't get fake jumps
            prev_y = prev_t = None
            calib_samples.clear() if baseline_y is None else None
            cv2.putText(frame, "No player - show your shoulders",
                        (20, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)
        else:
            # ---------- CALIBRATION ----------
            if baseline_y is None:
                calib_samples.append(sm_y)
                cv2.putText(frame, f"Calibrating... stand still "
                            f"({len(calib_samples)}/{CALIBRATION_FRAMES})",
                            (20, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 200, 255), 2)
                if len(calib_samples) >= CALIBRATION_FRAMES:
                    baseline_y = sum(calib_samples) / len(calib_samples)
                    print("Calibrated!")
            else:
                # rise > 0 means body went UP, < 0 means DOWN (in shoulder-widths)
                rise = (baseline_y - sm_y) / sm_scale

                speed = 0.0
                if prev_y is not None and now > prev_t:
                    speed = ((prev_y - sm_y) / sm_scale) / (now - prev_t)
                prev_y, prev_t = sm_y, now

                # ---------- JUMP / CROUCH STATE MACHINE ----------
                old_posture = posture
                if posture == "JUMPING":
                    if now - jump_start > MIN_JUMP_TIME and rise < JUMP_DOWN:
                        posture = "STANDING"
                else:
                    if rise > JUMP_UP or (speed > JUMP_SPEED and rise > JUMP_DOWN):
                        posture = "JUMPING"
                        jump_start = now
                    elif rise < -CROUCH_DOWN:
                        posture = "CROUCHING"
                    elif posture == "CROUCHING" and rise > -CROUCH_DOWN / 2:
                        posture = "STANDING"

                if posture != old_posture and posture in ("JUMPING", "CROUCHING"):
                    fire(posture)

                # Slowly follow the player's natural height while standing
                if posture == "STANDING":
                    baseline_y = baseline_y * 0.97 + sm_y * 0.03

                # ---------- LANE (with hysteresis) ----------
                m = width * LANE_MARGIN
                old_lane = lane
                if lane == "MIDDLE":
                    if sm_x < line1 - m:
                        lane = "LEFT"
                    elif sm_x > line2 + m:
                        lane = "RIGHT"
                elif lane == "LEFT" and sm_x > line1 + m:
                    lane = "MIDDLE"
                elif lane == "RIGHT" and sm_x < line2 - m:
                    lane = "MIDDLE"

                if lane != old_lane:
                    fire(f"MOVE {old_lane} -> {lane}")

                # Draw baseline + tracking point
                cv2.line(frame, (0, int(baseline_y)), (width, int(baseline_y)),
                         (255, 0, 255), 1)
                cv2.circle(frame, (int(sm_x), int(sm_y)), 8, (0, 255, 0), -1)

                cv2.putText(frame, f"POSITION: {lane}", (20, height - 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"POSTURE: {posture}", (20, height - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Flash the last action on screen for a moment
        if last_action and now - last_action_time < 0.8:
            cv2.putText(frame, last_action, (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0), 3)

        cv2.imshow("Subway Movement AI", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            baseline_y = None
            calib_samples.clear()
            posture = "STANDING"
            print("Recalibrating...")

    camera.release()
    cv2.destroyAllWindows()
    print("Program stopped.")


if __name__ == "__main__":
    main()