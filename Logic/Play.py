import math
import sys
import time
from pathlib import Path
import cv2
import tensorflow as tf
from calibration import StandingCalibration
from main import CAMERA_INDEX, COUNTDOWN_SECONDS, MIRROR, label, load_model, pose_from_result
from movement_rules import LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY
from tensorflow_movement import TensorFlowMovementDetector

sys.path.append(str(Path(__file__).resolve().parent.parent / "Logic"))
from logic import GameControls  

def main():
    model_path = Path(__file__).with_name("shoulder_posture.keras")
    if not model_path.is_file():
        print(f"Could not find the trained model at {model_path}")
        return

    posture_model = tf.keras.models.load_model(model_path, compile=False)
    print("Loaded TensorFlow posture model.")

    pose_model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)

    try:
        if not camera.isOpened():
            print("Could not open the webcam.")
            return

        controls = GameControls() 
        calibrator = StandingCalibration()
        detector = None
        countdown_end = None
        last_message = None

        print("Stand in the middle with your head and both ankles visible.")
        print("Click the camera window. Q quits and C recalibrates.")
        print("After calibration, click the Subway Surfers window. F8 pause keys, F9 quit, F10 resync lane.")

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

            for boundary in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY):
                x = int(width * boundary)
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1)

            label(frame, "Subway play | C: recalibrate | Q: quit | F9: quit", 25)

            if detector is None:
                if countdown_end is None:
                    countdown_end = now + COUNTDOWN_SECONDS

                if now < countdown_end:
                    seconds = math.ceil(countdown_end - now)
                    message = f"Stand upright in the middle: {seconds}"
                else:
                    centred = False
                    if pose["tracking_ok"]:
                        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                        centred = LANE_LEFT_BOUNDARY <= hip_x <= LANE_RIGHT_BOUNDARY

                    calibration_pose = pose if centred else {"tracking_ok": False}
                    references = calibrator.update(calibration_pose, timestamp=now)
                    message = calibrator.status
                    if not pose["tracking_ok"]:
                        message = pose.get("reason", "Pose tracking failed.")

                    if pose["tracking_ok"] and not centred:
                        message = "Move into the middle column."

                    if references is not None:
                        detector = TensorFlowMovementDetector(references, posture_model)
                        controls.reset()  
                        message = "Calibration complete."

            else:
                movement = detector.update(pose, timestamp=now)
                sent = controls.update(movement)  
                if sent:
                    print("KEYS:", sent)

                if movement["tracking_ok"]:
                    lane = movement["target_lane"]
                    posture = movement["vertical_action"]
                    message = f"LANE: {lane} | POSTURE: {posture}"
                else:
                    message = "Waiting for stable full-body tracking."
            label(frame, message, 60, (0, 255, 255))

            if message != last_message:
                print(message)
                last_message = message

            cv2.imshow("TensorFlow movement preview", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c"):
                calibrator.reset()
                detector = None
                countdown_end = None
                last_message = None

    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()