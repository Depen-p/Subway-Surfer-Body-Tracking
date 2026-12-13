import math
import time

import cv2
from ultralytics import YOLO
from calibration import StandingCalibration
from movement_rules import (
    MovementDetector,
    LANE_LEFT_BOUNDARY,
    LANE_RIGHT_BOUNDARY,
)

MODEL_NAME = "yolo26n-pose.pt"
FALLBACK_MODEL = "yolo11n-pose.pt"
CAMERA_INDEX = 0
MIRROR = True
KP_CONF = 0.5
COUNTDOWN_SECONDS = 3.0
POINT_INDICES = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_hip": 11,
    "right_hip": 12,
}

WRIST_INDICES = {
    "left_wrist": 9,
    "right_wrist": 10,
}

def load_model():
    try:
        return YOLO(MODEL_NAME)
    except Exception as error:
        print(f"Could not load {MODEL_NAME}: {error}")
        print(f"Trying {FALLBACK_MODEL}")
        return YOLO(FALLBACK_MODEL)


def pose_from_result(result, width, height):

    def failed(reason):
        return {"tracking_ok": False, "reason": reason}

    if result.boxes is None or len(result.boxes) != 1:
        return failed("Stand in front of the camera.")

    if result.keypoints is None or result.keypoints.conf is None:
        return failed("Cannot detect body points.")

    points = result.keypoints.xy[0].cpu().numpy()
    scores = result.keypoints.conf[0].cpu().numpy()

    pose = {"tracking_ok": True}

    # Required points for movement detection
    required_points = {
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_hip": 11,
        "right_hip": 12,
    }

    for name, index in required_points.items():
        score = float(scores[index])

        if not math.isfinite(score) or score < KP_CONF:
            return failed(f"{name} confidence too low: {score:.2f}")

        x = float(points[index][0]) / width
        y = float(points[index][1]) / height

        if not (0 <= x <= 1 and 0 <= y <= 1):
            return failed(f"Cannot see {name}")

        pose[name] = (x, y)

    # Optional points for jumping and clapping
    optional_points = {
        "nose": 0,
        "left_wrist": 9,
        "right_wrist": 10,
    }

    for name, index in optional_points.items():
        score = float(scores[index])
        x = float(points[index][0]) / width
        y = float(points[index][1]) / height

        threshold = KP_CONF if name == "nose" else 0.4

        if score >= threshold and 0 <= x <= 1 and 0 <= y <= 1:
            pose[name] = (x, y)

    return pose

def label(frame, text, y, color=(255, 255, 255)):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main():
    print("Loading model. First use may download model weights.")
    model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not camera.isOpened():
            print("Cannot access webcam. Check CAMERA_INDEX and camera permissions.")
            return
        calibrator = StandingCalibration()
        references = None
        detector = None
        last_display = None
        countdown_end = None
        print("One player only. Show your full body, including both ankles.")
        print("Focus the camera preview: Q = quit; C = recalibrate.")

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Cannot read camera.")
                break
            if MIRROR:
                frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            result = model(frame, verbose=False, conf=0.4)[0]
            pose = pose_from_result(result, width, height)
            frame = result.plot()
            now = time.monotonic()

            if countdown_end is None:
                countdown_end = now + COUNTDOWN_SECONDS

            for x in (
                int(width * LANE_LEFT_BOUNDARY),
                int(width * LANE_RIGHT_BOUNDARY),
            ):
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1)
            label(frame, "Movement test | C: recalibrate | Q: quit", 25)

            if references is None:
                if now < countdown_end:
                    status = (
                        f"Stand upright in middle: {math.ceil(countdown_end - now)}"
                    )
                else:

                    centred = False
                    if pose["tracking_ok"]:
                        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                        centred = LANE_LEFT_BOUNDARY <= hip_x <= LANE_RIGHT_BOUNDARY
                    calibration_pose = pose if centred else {"tracking_ok": False}
                    references = calibrator.update(calibration_pose, timestamp=now)
                    status = calibrator.status
                    if pose["tracking_ok"] and not centred:
                        status = "Move your hip centre into the middle 20% column."
                    if references is not None:
                        detector = MovementDetector(references)
                        print("Calibration complete. Standing references:")
                        for name, value in references.items():
                            print(f"  {name}: {value:.4f}")
                label(frame, status, 55, (0, 220, 255))
                label(frame, f"Progress: {calibrator.progress:.0%}", 80)
            else:
                label(
                    frame,
                    "Calibration complete - references stay fixed.",
                    55,
                    (0, 255, 0),
                )
                for key, color in (
                    ("chest_y", (255, 0, 255)),
                    ("hip_y", (0, 255, 255)),
                    ("left_ankle_y", (255, 200, 0)),
                    ("right_ankle_y", (0, 200, 255)),
                ):
                    y = int(references[key] * height)
                    cv2.line(frame, (0, y), (width - 1, y), color, 1)

            if detector is not None:
                movement = detector.update(pose, timestamp=now)
                if movement["tracking_ok"]:
                    text = (
                        f"LANE: {movement['target_lane']}  "
                        f"POSTURE: {movement['vertical_action']}"
                    )
                    label(frame, text, 105, (0, 255, 255))
                else:
                    text = "Waiting for stable full-body tracking."
                    label(frame, text, 105, (0, 200, 255))
                if text != last_display:
                    print(text)
                    last_display = text

            if pose["tracking_ok"]:
                hx = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                hy = (pose["left_hip"][1] + pose["right_hip"][1]) / 2
                cv2.circle(
                    frame, (int(hx * width), int(hy * height)), 7, (0, 255, 0), -1
                )
            else:
                label(
                    frame,
                    "Need ONE player and reliable head-to-ankle tracking.",
                    height - 20,
                    (0, 0, 255),
                )

            cv2.imshow("Subway movement test", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibrator.reset()
                references = None
                detector = None
                last_display = None
                countdown_end = None
                print("Recalibrating. Stand upright in the middle.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
