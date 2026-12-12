import math
import sys
import time
from pathlib import Path
import cv2
import tensorflow as tf


PROJECT_FOLDER = Path(__file__).resolve().parent
CODE_FOLDER = PROJECT_FOLDER / "Temporary_code"
LOGIC_FOLDER = PROJECT_FOLDER / "Logic"
CALORIE_FOLDER = Path(__file__).resolve().parent / "Calorie"
sys.path.append(str(CODE_FOLDER))
sys.path.append(str(LOGIC_FOLDER))
sys.path.append(str(CALORIE_FOLDER))

from calorie_tracker import (
    user_data,
    initialize_calorie_data,
    update_calories,
    create_calorie_window,
    update_calorie_display
)
from calibration import StandingCalibration
from main_temporary import CAMERA_INDEX, COUNTDOWN_SECONDS, MIRROR, label, load_model, pose_from_result
from movement_rules import LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY
from tensorflow_movement import TensorFlowMovementDetector
from Logic.logic import GameControls

def main():
    weight = user_data()
    calorie_root, calorie_label = create_calorie_window()
    calorie_data = initialize_calorie_data()

    posture_model = tf.keras.models.load_model(CODE_FOLDER / "shoulder_posture.keras", compile=False)
    pose_model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Could not open the webcam.")
        calorie_root.destroy()
        return

    controls = GameControls()
    calibrator = StandingCalibration()
    detector = None
    countdown_end = time.monotonic() + COUNTDOWN_SECONDS
    last_message = None
    print("Stand in the middle. After calibration, click the Subway Surfers window.")
    print("Camera window: Q quits, C recalibrates. Any window: F9 quits.")

    try:
        while not controls.quit_requested:
            ok, frame = camera.read()
            if not ok:
                print("Could not read the camera frame.")
                break
            if MIRROR:
                frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]
            result = pose_model(frame, verbose=False, conf=0.4)[0]
            pose = pose_from_result(result, width, height)
            frame = result.plot()
            now = time.monotonic()

            # Default: do not count calories during calibration
            activity = None
            person_detected = False

            if detector is None:
                # Calibrate first: the player stands still in the middle column.
                if now < countdown_end:
                    message = f"Stand upright in the middle: {math.ceil(countdown_end - now)}"
                else:
                    references = calibrator.update(pose, timestamp=now)
                    message = calibrator.status
                    if references is not None:
                        detector = TensorFlowMovementDetector(references, posture_model)
                        controls.reset()
            else:
                movement = detector.update(pose, timestamp=now)
                # Get activity information from TensorFlow
                activity = movement["vertical_action"]
                person_detected = movement["tracking_ok"]

                keys = controls.update(movement)
                if keys:
                    print("KEYS:", keys)
                if movement["tracking_ok"]:
                    message = f"LANE: {movement['target_lane']} | POSTURE: {movement['vertical_action']}"
                else:
                    message = "Waiting for stable full-body tracking."

            total_calories = update_calories(
                weight,
                activity,
                calorie_data,
                person_detected
            )

            update_calorie_display(
                calorie_root,
                calorie_label,
                total_calories
            )

            for boundary in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY):
                x = int(width * boundary)
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1)
            label(frame, "Subway play | C: recalibrate | Q / F9: quit", 25)
            label(frame, message, 60, (0, 255, 255))
            if message != last_message:
                print(message)
                last_message = message

            cv2.imshow("Subway play", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibrator.reset()
                detector = None
                countdown_end = now + COUNTDOWN_SECONDS
    finally:
        camera.release()
        cv2.destroyAllWindows()
        calorie_root.destroy()

if __name__ == "__main__":
    main()
