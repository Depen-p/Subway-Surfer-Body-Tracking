import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
import uuid

import cv2

# Import the calibration and body detection functions
from calibration import StandingCalibration
from pose_detection import (
    load_model,
    pose_from_result,
    label,
    CAMERA_INDEX,
    MIRROR,
    KP_CONF,
    POINT_INDICES,
)

from movement_rules import LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY
from shoulder_features import FEATURES, shoulder_features


# Define the information we want to save for each camera frame
COLUMNS = [
    "participant",
    "session",
    "frame_index",
    "time_seconds",
    "tracking_ok",
    "label",
]

# Add the x and y coordinates of each body point
COLUMNS += [f"{name}_{axis}" for name in POINT_INDICES for axis in ("x", "y")]

# Add the movement measurements used to train TensorFlow
COLUMNS += list(FEATURES)


# Prepare one row of data for each recorded frame
def make_row(pose, references, participant, session, index, seconds):

    row = dict(
        participant=participant,
        session=session,
        frame_index=index,
        time_seconds=seconds,

        # The nose is needed to calculate the player's head position
        tracking_ok=int(pose.get("tracking_ok") is True and "nose" in pose),

        # Leave the label empty so we can label the movement manually later
        label="",
    )

    # Leave the measurements empty if tracking fails
    # This keeps the CSV rows in the same order as the video frames
    if not row["tracking_ok"]:
        return row

    # Save the x and y coordinates of each body point
    for name in POINT_INDICES:
        row[name + "_x"], row[name + "_y"] = pose[name]

    # Find the average height of both shoulders and hips
    shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
    hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

    # Compare the current body position with the standing position
    # recorded during calibration
    values = shoulder_features(pose["nose"][1], shoulder_y, hip_y, references)

    # Match each movement measurement with its column name
    row.update(zip(FEATURES, values))

    return row


def main():

    # Allow the user to enter the participant ID and recording duration
    # through the terminal
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--participant",
        required=True,
        help="Use the same ID for the same person, e.g. P01",
    )

    # Record for 30 seconds by default
    parser.add_argument("--seconds", type=float, default=30)

    args = parser.parse_args()

    # Make sure the participant ID can be safely used as a folder name
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", args.participant):
        parser.error(
            "Participant must be 1-30 letters, digits, underscores or hyphens."
        )

    # Limit each recording to between 1 second and 5 minutes
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 300:
        parser.error("Seconds must be between 1 and 300.")

    # Load the YOLO model and open the webcam
    model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)

    # Prepare the variables needed to save the recording
    writer = csv_file = None
    folder = metadata = None

    # Keep track of the total frames and successful detections
    count = valid_count = 0

    # Store when the recording starts and when the last frame is captured
    first_time = last_time = None

    # Assume the recording was interrupted until it finishes successfully
    status = "interrupted"

    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open webcam.")

        # Calibrate the player's standing position before recording
        calibrator = StandingCalibration()
        references = None
        ready_at = None

        print("One person only. Stand upright with your head and hips visible.")
        print(
            "After calibration: 5-second countdown, then recording. Q saves and quits."
        )

        while True:

            # Read a frame from the webcam and record its capture time
            ok, frame = camera.read()
            captured_at = time.monotonic()

            if not ok:
                raise RuntimeError("Camera stopped delivering frames.")

            # Flip the camera so the player moves like they are facing a mirror
            if MIRROR:
                frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # Use YOLO to detect the player's body points
            result = model(frame, verbose=False, conf=0.4)[0]

            # Get the coordinates of the detected body points
            pose = pose_from_result(result, width, height)

            # Show the detected skeleton in the camera preview
            preview = result.plot()

            now = time.monotonic()

            # Complete calibration before starting the recording
            if references is None:
                centred = False

                if pose["tracking_ok"]:

                    # Check whether the player's hips are in the middle lane
                    hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                    centred = LANE_LEFT_BOUNDARY <= hip_x <= LANE_RIGHT_BOUNDARY

                # Only collect calibration measurements when the player is centred
                references = calibrator.update(
                    pose if centred else {"tracking_ok": False}, now
                )

                message = (
                    calibrator.status
                    if centred
                    else "Stand in the middle with your head and hips visible."
                )

                # Give the player 5 seconds to prepare after calibration
                if references is not None:
                    ready_at = now + 5
                    print("Calibrated. Recording starts in 5 seconds.")

            elif now < ready_at:

                # Show the countdown before recording starts
                message = f"Recording starts in {math.ceil(ready_at - now)} seconds"

            else:

                # Create the recording files only once per session
                if writer is None:

                    # Combine the date, time and a random ID so each recording
                    # has its own unique folder
                    session = (
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                        + "_"
                        + uuid.uuid4().hex[:8]
                    )

                    # Save each participant's recording inside training_data
                    folder = (
                        Path(__file__).resolve().parent
                        / "training_data"
                        / (args.participant + "_" + session)
                    )

                    folder.mkdir(parents=True, exist_ok=False)

                    # Save the video at a playback speed of 20 FPS
                    # The CSV stores the actual time each frame was captured
                    writer = cv2.VideoWriter(
                        str(folder / "video.avi"),
                        cv2.VideoWriter_fourcc(*"MJPG"),
                        20.0,
                        (width, height),
                    )

                    if not writer.isOpened():
                        raise RuntimeError("Cannot create video.avi (MJPG codec).")

                    # Create a CSV file to store the coordinates and movements
                    csv_file = (folder / "frames.csv").open(
                        "w", newline="", encoding="utf-8"
                    )

                    csv_writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)

                    # Write the column names at the top of the CSV file
                    csv_writer.writeheader()

                    first_time = captured_at

                    # Save the recording settings and calibration results
                    # so we can refer to them during training
                    metadata = dict(
                        schema_version=1,
                        participant=args.participant,
                        session=session,
                        references=references,
                        mirror=MIRROR,
                        keypoint_confidence=KP_CONF,
                        width=width,
                        height=height,
                        nominal_video_fps=20,
                        model=str(getattr(model, "ckpt_path", "unknown")),
                        requested_seconds=args.seconds,
                        features=list(FEATURES),
                        note="Labels are empty. Manually review frames before training. Use frame_index to match video; CSV time_seconds is capture time.",
                    )

                    print("Recording to:", folder)

                # Stop recording if the camera resolution suddenly changes
                if (width, height) != (metadata["width"], metadata["height"]):
                    raise RuntimeError(
                        "Camera resolution changed. Start a new recording."
                    )

                # Check how long the camera has been recording
                elapsed = captured_at - first_time

                # Stop when the requested recording duration is reached
                if elapsed >= args.seconds:
                    status = "complete"
                    break

                # Save the original camera frame without the skeleton overlay
                writer.write(frame)

                # Save the corresponding body measurements in the CSV file
                csv_writer.writerow(
                    make_row(
                        pose, references, args.participant, session, count, elapsed
                    )
                )

                # Save each row immediately to reduce data loss if the program stops
                csv_file.flush()

                # Update the frame counters and recording time
                count += 1
                valid_count += int(pose["tracking_ok"])
                last_time = elapsed

                message = f"RECORDING {elapsed:.1f}/{args.seconds:g}s | Frames {count}"

            # Draw the two lines that separate the three lanes
            for fraction in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY):
                x = int(width * fraction)
                cv2.line(preview, (x, 0), (x, height), (255, 255, 255), 1)

            # Display the current recording status and instructions
            label(preview, message, 30, (0, 220, 255))

            label(
                preview, "Q: save and quit | Labels will be added AFTER recording", 60
            )

            # Warn the player when body tracking is lost
            if not pose["tracking_ok"]:
                label(
                    preview,
                    "Tracking invalid - these frames cannot train the model.",
                    90,
                    (0, 0, 255),
                )

            # Show the camera preview
            cv2.imshow("Collect training data", preview)

            # Allow the player to stop recording early by pressing Q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                status = "stopped_by_user"
                break

    finally:

        # Close the recording files and release the webcam
        # even if the program stops unexpectedly
        if writer is not None:
            writer.release()

        if csv_file is not None:
            csv_file.close()

        camera.release()
        cv2.destroyAllWindows()

        # Save a summary of the completed or interrupted recording
        if metadata is not None:
            metadata.update(
                status=status,
                frame_count=count,
                valid_frames=valid_count,
                last_capture_seconds=last_time,
            )

            # Store the recording details in a JSON file
            (folder / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

            print(f"Saved {count} frames ({valid_count} valid) in {folder}")

            # Warn the user if the camera captured too few frames per second
            # because fast movements such as jumps might be missed
            if last_time and count / last_time < 10:
                print(
                    "Low capture rate: jumps may be missed. Inspect video before collecting more."
                )

            # Remind the user to label the recorded movements before training
            print(
                "Recording is UNLABELLED. Do not train directly from the blank labels."
            )

        else:
            print("No recording saved; recording did not start.")


if __name__ == "__main__":
    main()