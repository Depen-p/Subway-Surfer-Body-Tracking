import math
import sys
import time
from pathlib import Path
import cv2
import tensorflow as tf
from threading import Thread, Lock
from Logic.logic import GameControls
from pynput.mouse import Controller as MouseController, Button


PROJECT_FOLDER = Path(__file__).resolve().parent
CODE_FOLDER = PROJECT_FOLDER / "Temporary_code"
LOGIC_FOLDER = PROJECT_FOLDER / "Logic"
CALORIE_FOLDER = Path(__file__).resolve().parent / "Calorie"
sys.path.append(str(CODE_FOLDER))
sys.path.append(str(LOGIC_FOLDER))
sys.path.append(str(CALORIE_FOLDER))

from clap_detector import ClapDetector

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

class CameraStream:
    def __init__(self, index):
        self.camera = cv2.VideoCapture(index)

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = Lock()
        self.running = True
        self.frame = None
        self.frame_id = 0

        self.thread = Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        while self.running:
            success, frame = self.camera.read()

            if not success:
                self.running = False
                break

            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self):
        with self.lock:
            return self.frame_id, self.frame

    def release(self):
        self.running = False
        self.thread.join()
        self.camera.release()
def main():
    weight = user_data()
    calorie_root, calorie_label = create_calorie_window()
    calorie_data = initialize_calorie_data()

    posture_model = tf.keras.models.load_model(CODE_FOLDER / "shoulder_posture.keras", compile=False)
    pose_model = load_model()
    camera = CameraStream(CAMERA_INDEX)
    last_frame_id = -1

    controls = GameControls()
    mouse = MouseController()
    clap_detector = ClapDetector()
    clap_display_until = 0
    calibrator = StandingCalibration()
    detector = None
    countdown_end = time.monotonic() + COUNTDOWN_SECONDS
    last_message = None
    last_calorie_update = 0
    # Set up the camera preview
    cv2.namedWindow("Subway play", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Subway play", 400, 300)
    cv2.moveWindow("Subway play", 20, 40)

    # Keep the camera visible while playing
    cv2.setWindowProperty(
        "Subway play", cv2.WND_PROP_TOPMOST, 1
    )

    # Position the calorie window below the camera
    calorie_root.geometry("+20+400")
    calorie_root.attributes("-topmost", True)

    # FPS counter
    fps_start = time.monotonic()
    frame_count = 0
    fps = 0
    print("Stand in the middle. After calibration, click the Subway Surfers window.")
    print("Camera window: Q quits, C recalibrates. Any window: F9 quits.")

    try:
        while not controls.quit_requested:
            frame_id, frame = camera.read()

            if not camera.running:
                print("Camera disconnected.")
                break

            if frame is None or frame_id == last_frame_id:
                cv2.waitKey(1)
                time.sleep(0.001)
                continue

            last_frame_id = frame_id
            frame = frame.copy()
            if MIRROR:
                frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]
            result = pose_model(
                frame,
                imgsz=320,
                verbose=False,
                conf=0.4,
                max_det=1
            )[0]

            pose = pose_from_result(result, width, height)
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

                    if not pose.get("tracking_ok"):
                        message = pose.get("reason", "Tracking failed.")

                    elif "nose" not in pose:
                        message = "Please show your face during calibration."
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

                # Detect clapping and perform a left click
                if controls.enabled and movement["tracking_ok"]:
                    if clap_detector.update(pose, width, height):
                        mouse.click(Button.left, 1)
                        clap_display_until = time.monotonic() + 0.5
                        print("CLAP DETECTED - LEFT CLICK")
                else:
                    clap_detector.reset()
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

            if now - last_calorie_update >= 0.25:
                update_calorie_display(
                    calorie_root,
                    calorie_label,
                    total_calories
                )
                last_calorie_update = now

            for boundary in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY):
                x = int(width * boundary)
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1)
            label(frame, "Subway play | C: recalibrate | Q / F9: quit", 25)
            label(frame, message, 60, (0, 255, 255))
            if now < clap_display_until:
                cv2.putText(
                    frame,
                    "CLAP DETECTED!",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )
            if message != last_message:
                print(message)
                last_message = message

            frame_count += 1
            elapsed = time.monotonic() - fps_start

            if elapsed >= 1:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = time.monotonic()

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("Subway play", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibrator.reset()
                clap_detector.reset()
                detector = None
                countdown_end = now + COUNTDOWN_SECONDS
    finally:
        camera.release()
        cv2.destroyAllWindows()
        calorie_root.destroy()

if __name__ == "__main__":
    main()
