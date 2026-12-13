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

# Use YOLO to detect the player's body movements
MODEL_NAME = "yolo26n-pose.pt"
FALLBACK_MODEL = "yolo11n-pose.pt"  # Backup model if the first one fails

CAMERA_INDEX = 0  # Use the default webcam
MIRROR = True  # Flip the camera so it acts like a mirror
KP_CONF = 0.5  # Minimum confidence needed to trust a body point
COUNTDOWN_SECONDS = 3.0  # Give the player time to get into position

# Each body point has its own index in the YOLO model
POINT_INDICES = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_hip": 11,
    "right_hip": 12,
}

# Wrist positions are used to detect clapping
WRIST_INDICES = {
    "left_wrist": 9,
    "right_wrist": 10,
}


# Load the YOLO model and use the backup if something goes wrong
def load_model():
    try:
        return YOLO(MODEL_NAME)
    except Exception as error:
        print(f"Could not load {MODEL_NAME}: {error}")
        print(f"Trying {FALLBACK_MODEL}")
        return YOLO(FALLBACK_MODEL)


# Get the player's body coordinates from the YOLO results
def pose_from_result(result, width, height):

    # Return the reason why tracking failed
    def failed(reason):
        return {"tracking_ok": False, "reason": reason}

    # Make sure exactly one person is detected
    if result.boxes is None or len(result.boxes) != 1:
        return failed("Stand in front of the camera.")

    # Check if YOLO detected body points and their confidence scores
    if result.keypoints is None or result.keypoints.conf is None:
        return failed("Cannot detect body points.")

    # Get the coordinates and confidence scores of the detected player
    points = result.keypoints.xy[0].cpu().numpy()
    scores = result.keypoints.conf[0].cpu().numpy()

    pose = {"tracking_ok": True}

    # Both shoulders and hips must be visible for movement detection
    required_points = {
        "left_shoulder": 5,
        "right_shoulder": 6,
        "left_hip": 11,
        "right_hip": 12,
    }

    # Check each required body point
    for name, index in required_points.items():
        score = float(scores[index])

        # Ignore the frame if YOLO is unsure about a body point
        if not math.isfinite(score) or score < KP_CONF:
            return failed(f"{name} confidence too low: {score:.2f}")

        # Convert pixel coordinates into values between 0 and 1
        # This allows the same calculation to work across camera resolutions
        x = float(points[index][0]) / width
        y = float(points[index][1]) / height

        # Make sure the body point is inside the camera frame
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return failed(f"Cannot see {name}")

        # Store the coordinates for movement detection
        pose[name] = (x, y)

    # These points can go out of frame without stopping basic tracking
    # This allows jumps to be detected even when the head leaves the frame
    optional_points = {
        "nose": 0,
        "left_wrist": 9,
        "right_wrist": 10,
    }

    for name, index in optional_points.items():
        score = float(scores[index])
        x = float(points[index][0]) / width
        y = float(points[index][1]) / height

        # Use a slightly lower confidence requirement for the wrists
        threshold = KP_CONF if name == "nose" else 0.4

        # Only store the point if it is visible and reliable enough
        if score >= threshold and 0 <= x <= 1 and 0 <= y <= 1:
            pose[name] = (x, y)

    return pose


# Display text on the camera preview
def label(frame, text, y, color=(255, 255, 255)):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


# Run a camera preview to test movement detection
def main():
    print("Loading model. First use may download model weights.")

    # Load the model and open the webcam
    model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)

    try:
        # Stop the program if the webcam cannot be opened
        if not camera.isOpened():
            print("Cannot access webcam. Check CAMERA_INDEX and camera permissions.")
            return

        # Prepare the calibration and movement detection variables
        calibrator = StandingCalibration()
        references = None
        detector = None
        last_display = None
        countdown_end = None

        print("One player only. Show your full body, including both ankles.")
        print("Focus the camera preview: Q = quit; C = recalibrate.")

        # Keep reading frames until the player quits
        while True:
            ok, frame = camera.read()

            # Stop if the camera fails to capture a frame
            if not ok:
                print("Cannot read camera.")
                break

            # Flip the frame so moving left also looks left on the screen
            if MIRROR:
                frame = cv2.flip(frame, 1)

            # Get the camera frame dimensions
            height, width = frame.shape[:2]

            # Use YOLO to detect the player and locate their body points
            result = model(frame, verbose=False, conf=0.4)[0]
            pose = pose_from_result(result, width, height)

            # Draw the detected body points and skeleton on the preview
            frame = result.plot()

            now = time.monotonic()

            # Start the countdown before calibration begins
            if countdown_end is None:
                countdown_end = now + COUNTDOWN_SECONDS

            # Draw two vertical lines to divide the camera into three lanes
            for x in (
                int(width * LANE_LEFT_BOUNDARY),
                int(width * LANE_RIGHT_BOUNDARY),
            ):
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1)

            label(frame, "Movement test | C: recalibrate | Q: quit", 25)

            # Start calibration if the player's standing position is unknown
            if references is None:

                # Show the remaining countdown on the screen
                if now < countdown_end:
                    status = (
                        f"Stand upright in middle: {math.ceil(countdown_end - now)}"
                    )
                else:
                    centred = False

                    # Find the middle point between the player's hips
                    if pose["tracking_ok"]:
                        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2

                        # Check whether the player is standing in the middle lane
                        centred = LANE_LEFT_BOUNDARY <= hip_x <= LANE_RIGHT_BOUNDARY

                    # Only allow calibration when the player is in the middle
                    calibration_pose = pose if centred else {"tracking_ok": False}

                    # Collect the player's standing measurements
                    references = calibrator.update(calibration_pose, timestamp=now)
                    status = calibrator.status

                    # Remind the player to move back to the middle
                    if pose["tracking_ok"] and not centred:
                        status = "Move your hip centre into the middle 20% column."

                    # Start detecting movements once calibration is complete
                    if references is not None:
                        detector = MovementDetector(references)

                        print("Calibration complete. Standing references:")

                        # Display the recorded measurements in the terminal
                        for name, value in references.items():
                            print(f"  {name}: {value:.4f}")

                # Show calibration instructions and progress
                label(frame, status, 55, (0, 220, 255))
                label(frame, f"Progress: {calibrator.progress:.0%}", 80)

            else:
                label(
                    frame,
                    "Calibration complete - references stay fixed.",
                    55,
                    (0, 255, 0),
                )

                # Draw horizontal lines showing the original standing positions
                for key, color in (
                    ("chest_y", (255, 0, 255)),
                    ("hip_y", (0, 255, 255)),
                    ("left_ankle_y", (255, 200, 0)),
                    ("right_ankle_y", (0, 200, 255)),
                ):
                    # Convert the stored position back into pixels
                    y = int(references[key] * height)
                    cv2.line(frame, (0, y), (width - 1, y), color, 1)

            # Detect the player's current lane and posture after calibration
            if detector is not None:
                movement = detector.update(pose, timestamp=now)

                # Display the detected movement on the camera preview
                if movement["tracking_ok"]:
                    text = (
                        f"LANE: {movement['target_lane']}  "
                        f"POSTURE: {movement['vertical_action']}"
                    )
                    label(frame, text, 105, (0, 255, 255))

                else:
                    text = "Waiting for stable full-body tracking."
                    label(frame, text, 105, (0, 200, 255))

                # Only print when the movement changes to avoid flooding the terminal
                if text != last_display:
                    print(text)
                    last_display = text

            if pose["tracking_ok"]:

                # Find the centre of the player's hips
                hx = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                hy = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

                # Draw a green dot to show the player's hip centre
                cv2.circle(
                    frame, (int(hx * width), int(hy * height)), 7, (0, 255, 0), -1
                )

            else:
                # Show a warning when the player cannot be tracked properly
                label(
                    frame,
                    "Need ONE player and reliable head-to-ankle tracking.",
                    height - 20,
                    (0, 0, 255),
                )

            # Show the camera preview and check for keyboard input
            cv2.imshow("Subway movement test", frame)
            key = cv2.waitKey(1) & 0xFF

            # Press Q to quit the program
            if key == ord("q"):
                break

            # Press C to clear the old measurements and calibrate again
            if key == ord("c"):
                calibrator.reset()
                references = None
                detector = None
                last_display = None
                countdown_end = None

                print("Recalibrating. Stand upright in the middle.")

    finally:
        # Release the webcam and close all preview windows
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()