import math
import time
from pathlib import Path

import cv2
import tensorflow as tf

from calibration import StandingCalibration
from pose_detection import CAMERA_INDEX, COUNTDOWN_SECONDS, MIRROR, label, load_model, pose_from_result
from movement_rules import LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY
from tensorflow_movement import TensorFlowMovementDetector


def main():
    # Find the trained TensorFlow model in the same folder as this file
    model_path = Path(__file__).with_name("shoulder_posture.keras")

    # Stop the program if the trained model is missing
    if not model_path.is_file():
        print(f"Could not find the trained model at {model_path}")
        return

    # Load the trained model to predict the player's posture
    posture_model = tf.keras.models.load_model(model_path, compile=False)
    print("Loaded TensorFlow posture model.")

    # Load YOLO to detect body points and open the webcam
    pose_model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)

    try:
        # Check whether the webcam is available
        if not camera.isOpened():
            print("Could not open the webcam.")
            return

        # Prepare the calibration and movement detection variables
        calibrator = StandingCalibration()
        detector = None
        countdown_end = None
        last_message = None

        print("Stand in the middle with your head, shoulders and hips visible.")
        print("Click the camera window. Q quits and C recalibrates.")

        # Keep capturing frames until the player quits
        while True:
            ok, frame = camera.read()

            # Stop if the camera fails to capture a frame
            if not ok:
                print("Could not read the camera frame.")
                break

            # Flip the camera preview so it works like a mirror
            if MIRROR:
                frame = cv2.flip(frame, 1)

            # Get the width and height of the camera frame
            height, width = frame.shape[:2]

            # Use YOLO to detect the player and get their body coordinates
            result = pose_model(frame, verbose=False, conf=0.4)[0]
            pose = pose_from_result(result, width, height)

            # Draw the detected body points and skeleton on the screen
            frame = result.plot()

            # Get the current time for calibration and movement detection
            now = time.monotonic()

            # Draw two vertical lines to divide the camera into three lanes
            for boundary in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY):
                x = int(width * boundary)
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1)

            # Display the keyboard controls on the camera preview
            label(frame, "TensorFlow preview | C: recalibrate | Q: quit", 25)

            # Calibrate the player before detecting any movements
            if detector is None:

                # Give the player time to get into position
                if countdown_end is None:
                    countdown_end = now + COUNTDOWN_SECONDS

                # Display the remaining countdown in whole seconds
                if now < countdown_end:
                    seconds = math.ceil(countdown_end - now)
                    message = f"Stand upright in the middle: {seconds}"

                else:
                    centred = False

                    # Check whether the player's hip centre is in the middle lane
                    if pose["tracking_ok"]:
                        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                        centred = LANE_LEFT_BOUNDARY <= hip_x <= LANE_RIGHT_BOUNDARY

                    # Only collect standing measurements when the player is centred
                    calibration_pose = pose if centred else {"tracking_ok": False}
                    references = calibrator.update(calibration_pose, timestamp=now)

                    # Display the current calibration status
                    message = calibrator.status

                    # Tell the player why their body cannot be tracked
                    if not pose["tracking_ok"]:
                        message = pose.get("reason", "Pose tracking failed.")

                    # Remind the player to stand in the middle
                    if pose["tracking_ok"] and not centred:
                        message = "Move into the middle column."

                    # Start TensorFlow movement detection once calibration is complete
                    if references is not None:
                        detector = TensorFlowMovementDetector(references, posture_model)
                        message = "Calibration complete."

            else:
                # Detect the player's current lane and posture
                movement = detector.update(pose, timestamp=now)

                # Display the detected lane and posture if tracking is stable
                if movement["tracking_ok"]:
                    lane = movement["target_lane"]
                    posture = movement["vertical_action"]
                    message = f"LANE: {lane} | POSTURE: {posture}"

                else:
                    message = "Waiting for body tracking."

            # Show the current status on the camera preview
            label(frame, message, 60, (0, 255, 255))

            # Only print when the message changes to avoid repeating the same output
            # This also helps us check whether crouching is triggered before a jump
            if message != last_message:
                print(message)
                last_message = message

            # Display the camera preview and check for keyboard input
            cv2.imshow("TensorFlow movement preview", frame)
            key = cv2.waitKey(1) & 0xFF

            # Press Q to exit the program
            if key == ord("q"):
                break

            # Press C to clear the previous calibration and start again
            if key == ord("c"):
                calibrator.reset()
                detector = None
                countdown_end = None
                last_message = None

    finally:
        # Release the webcam and close the preview window
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()