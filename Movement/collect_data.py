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
COLUMNS = [
    "participant",
    "session",
    "frame_index",
    "time_seconds",
    "tracking_ok",
    "label",
]
COLUMNS += [f"{name}_{axis}" for name in POINT_INDICES for axis in ("x", "y")]
COLUMNS += list(FEATURES)


def make_row(pose, references, participant, session, index, seconds):
    row = dict(
        participant=participant,
        session=session,
        frame_index=index,
        time_seconds=seconds,
        tracking_ok=int(pose.get("tracking_ok") is True and "nose" in pose),
        label="",
    )
    if not row["tracking_ok"]:
        return row  # Blank measurements, not zero coordinates.
    for name in POINT_INDICES:
        row[name + "_x"], row[name + "_y"] = pose[name]
    shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
    hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2
    values = shoulder_features(pose["nose"][1], shoulder_y, hip_y, references)
    row.update(zip(FEATURES, values))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--participant",
        required=True,
        help="Use the same ID for the same person, e.g. P01",
    )
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", args.participant):
        parser.error(
            "Participant must be 1-30 letters, digits, underscores or hyphens."
        )
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 300:
        parser.error("Seconds must be between 1 and 300.")

    model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)
    writer = csv_file = None
    folder = metadata = None
    count = valid_count = 0
    first_time = last_time = None
    status = "interrupted"
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open webcam.")
        calibrator = StandingCalibration()
        references = None
        ready_at = None
        print("One person only. Stand upright in the middle with both ankles visible.")
        print(
            "After calibration: 5-second countdown, then recording. Q saves and quits."
        )
        while True:
            ok, frame = camera.read()
            captured_at = time.monotonic()
            if not ok:
                raise RuntimeError("Camera stopped delivering frames.")
            if MIRROR:
                frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            result = model(frame, verbose=False, conf=0.4)[0]
            pose = pose_from_result(result, width, height)
            preview = result.plot()
            now = time.monotonic()

            if references is None:
                centred = False
                if pose["tracking_ok"]:
                    hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
                    centred = LANE_LEFT_BOUNDARY <= hip_x <= LANE_RIGHT_BOUNDARY
                references = calibrator.update(
                    pose if centred else {"tracking_ok": False}, now
                )
                message = (
                    calibrator.status if centred else "Stand in middle; show full body."
                )
                if references is not None:
                    ready_at = now + 5
                    print("Calibrated. Recording starts in 5 seconds.")
            elif now < ready_at:
                message = f"Recording starts in {math.ceil(ready_at - now)} seconds"
            else:
                if writer is None:
                    session = (
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                        + "_"
                        + uuid.uuid4().hex[:8]
                    )
                    folder = (
                        Path(__file__).resolve().parent
                        / "training_data"
                        / (args.participant + "_" + session)
                    )
                    folder.mkdir(parents=True, exist_ok=False)
                    # Exactly one video frame per CSV row. AVI playback time is
                    # nominal; use CSV capture timestamps for speed calculations.
                    writer = cv2.VideoWriter(
                        str(folder / "video.avi"),
                        cv2.VideoWriter_fourcc(*"MJPG"),
                        20.0,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create video.avi (MJPG codec).")
                    csv_file = (folder / "frames.csv").open(
                        "w", newline="", encoding="utf-8"
                    )
                    csv_writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
                    csv_writer.writeheader()
                    first_time = captured_at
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
                if (width, height) != (metadata["width"], metadata["height"]):
                    raise RuntimeError(
                        "Camera resolution changed. Start a new recording."
                    )
                elapsed = captured_at - first_time
                if elapsed >= args.seconds:
                    status = "complete"
                    break
                writer.write(frame)
                csv_writer.writerow(
                    make_row(
                        pose, references, args.participant, session, count, elapsed
                    )
                )
                csv_file.flush()
                count += 1
                valid_count += int(pose["tracking_ok"])
                last_time = elapsed
                message = f"RECORDING {elapsed:.1f}/{args.seconds:g}s | Frames {count}"

            for fraction in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY):
                x = int(width * fraction)
                cv2.line(preview, (x, 0), (x, height), (255, 255, 255), 1)
            label(preview, message, 30, (0, 220, 255))
            label(
                preview, "Q: save and quit | Labels will be added AFTER recording", 60
            )
            if not pose["tracking_ok"]:
                label(
                    preview,
                    "Tracking invalid - these frames cannot train the model.",
                    90,
                    (0, 0, 255),
                )
            cv2.imshow("Collect training data", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                status = "stopped_by_user"
                break
    finally:
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        camera.release()
        cv2.destroyAllWindows()
        if metadata is not None:
            metadata.update(
                status=status,
                frame_count=count,
                valid_frames=valid_count,
                last_capture_seconds=last_time,
            )
            (folder / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            print(f"Saved {count} frames ({valid_count} valid) in {folder}")
            if last_time and count / last_time < 10:
                print(
                    "Low capture rate: jumps may be missed. Inspect video before collecting more."
                )
            print(
                "Recording is UNLABELLED. Do not train directly from the blank labels."
            )
        else:
            print("No recording saved; recording did not start.")


if __name__ == "__main__":
    main()
