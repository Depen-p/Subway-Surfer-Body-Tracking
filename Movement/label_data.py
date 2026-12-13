"""Manually label the recorded movements for TensorFlow training."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import os
import tempfile


# Different labels available when reviewing the recorded movements
LABELS = {
    "": "unlabelled",
    "STANDING": "standing/non-action",
    "CROUCH": "ducking",
    "JUMP": "airborne",
    "SKIP": "unusable/unclear",
}


# Read the recorded data from the CSV file
def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)

        # Get the column names and all recorded frames
        fields = reader.fieldnames
        rows = list(reader)

    # Columns that every recording should contain
    required = {
        "frame_index",
        "time_seconds",
        "tracking_ok",
        "label",
        "participant",
        "session",
    }

    # Make sure the CSV file contains the information we need
    if not fields or not required.issubset(fields) or not rows:
        raise ValueError("Expected a nonempty frames.csv created by collect_data.py.")

    for i, row in enumerate(rows):

        # Check that the frames are in order and none are missing
        if row["frame_index"] != str(i):
            raise ValueError("Frame IDs must be consecutive and start at zero.")

        # Check whether the tracking status and movement labels are valid
        if row["tracking_ok"] not in ("0", "1") or row["label"] not in LABELS:
            raise ValueError(f"Invalid tracking flag or label in row {i}.")

    return fields, rows


# Load a recording and continue from any previously saved labels
def load_session(folder):

    # Read the original recording data
    fields, original = read_csv(folder / "frames.csv")

    # Save the labelled data separately to preserve the original recording
    output = folder / "frames_labeled.csv"
    rows = original

    # Load previous progress if the user has already started labelling
    if output.exists():
        saved_fields, rows = read_csv(output)

        # Make sure both files have the same columns and number of frames
        if saved_fields != fields or len(rows) != len(original):
            raise ValueError("Saved labels do not match this recording.")

        # Check that the original measurements have not been changed
        for old, new in zip(original, rows):
            if any(old[k] != new[k] for k in fields if k != "label"):
                raise ValueError(
                    "Saved labels have different source measurements. Stopping."
                )

    # Automatically skip frames where the camera failed to track the player
    for row in rows:
        if row["tracking_ok"] == "0":
            row["label"] = "SKIP"

    return fields, rows, output


# Save the user's labelling progress
def save_labels(path, fields, rows):

    # Write to a temporary file first to protect previously saved labels
    # in case something goes wrong while saving
    name = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
        ) as f:

            name = f.name

            # Write the column names and updated labels
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

            # Make sure the data has been written to disk
            f.flush()
            os.fsync(f.fileno())

        # Replace the previous file once the new file is ready
        os.replace(name, path)

    finally:

        # Remove any temporary file left behind
        if name and os.path.exists(name):
            os.unlink(name)


# Assign a movement label to one frame or a group of frames
def assign(rows, start, end, value):

    # Allow the user to select frames in either direction
    for i in range(min(start, end), max(start, end) + 1):

        # Frames with failed tracking should always remain skipped
        rows[i]["label"] = value if rows[i]["tracking_ok"] == "1" else "SKIP"


def main():
    import cv2

    # Allow the user to provide a recording folder through the terminal
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path)
    args = parser.parse_args()

    # Open a file selection window if no folder was provided
    if args.session is None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()

        try:

            # Let the user choose which recording they want to label
            selected = filedialog.askopenfilename(
                title="Choose frames.csv from ONE recording session",
                initialdir=str(Path(__file__).resolve().parent / "training_data"),
                filetypes=[("CSV files", "*.csv")],
            )

        finally:
            root.destroy()

        # Stop the program if the user cancels the selection
        if not selected:
            return

        folder = Path(selected).parent

    else:
        folder = args.session.resolve()

    # Load the recorded measurements and any existing labels
    fields, rows, output = load_session(folder)

    # Open the video that belongs to the selected recording
    video_path = folder / "video.avi"
    cap = cv2.VideoCapture(str(video_path))

    window = "Label recording - click here for keyboard controls"

    try:
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open {video_path}")

        # Count the actual number of readable frames in the video
        print("Checking that video frames match CSV rows...")

        count = 0

        while True:
            ok, _ = cap.read()

            if not ok:
                break

            count += 1

        # Each video frame must have a corresponding row in the CSV file
        # Otherwise, we might assign labels to the wrong movements
        if count != len(rows):
            raise ValueError(
                f"Video has {count} readable frames, CSV has {len(rows)} rows. Do not label: they do not match."
            )

        save_labels(output, fields, rows)

        # Start from the first frame that has not been labelled yet
        # If everything is labelled, start from the first frame
        index = next((i for i, row in enumerate(rows) if row["label"] == ""), 0)

        # Store the starting frame when selecting multiple frames
        anchor = None

        # Create the window used to review and label movements
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1000, 800)

        while True:

            # Move to the selected frame in the video
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()

            # Make sure OpenCV has loaded the correct frame
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - (index + 1)) > 0.5:
                raise RuntimeError(
                    f"Cannot reliably seek frame {index}; labels saved up to previous action."
                )

            # Resize the preview so the instructions are easier to read
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (1000, max(1, round(h * 1000 / w))))

            # Add space above the video to display the instructions
            frame = cv2.copyMakeBorder(
                frame, 190, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)
            )

            # Count how many frames belong to each movement
            counts = Counter(row["label"] for row in rows)

            # Get the information of the current frame
            row = rows[index]

            # Display the current frame, movement label and keyboard controls
            info = [
                f"Frame {index}/{len(rows)-1} | Capture time {float(row['time_seconds']):.3f}s | Label: {row['label'] or 'UNLABELLED'}",
                "1 STANDING   2 CROUCH   3 JUMP   0 SKIP   (labels then advances)",
                "A/D: previous/next    W/E: -10/+10    U: clear label    Q: save/quit",
                "B: mark start of range; navigate to end, then press a label. Esc: cancel.",
                f"Range: {str(anchor) + ' to ' + str(index) if anchor is not None else 'none'} | Unlabelled: {counts['']} | Invalid tracking: {row['tracking_ok'] == '0'}",
                "Label what you SEE. JUMP = airborne; unclear frames = SKIP.",
            ]

            # Display each instruction on a separate line
            for n, text in enumerate(info):
                cv2.putText(
                    frame,
                    text,
                    (10, 25 + n * 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.57,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(window, frame)

            # Check which key the user pressed
            key = cv2.waitKey(50) & 0xFF

            # Exit when the user closes the window or presses Q
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or key == ord(
                "q"
            ):
                break

            # Keyboard controls for moving between frames
            navigation = {
                ord("a"): -1,
                ord("d"): 1,
                ord("w"): -10,
                ord("e"): 10,
            }

            # Match each key with its corresponding movement label
            choices = {
                ord("1"): "STANDING",
                ord("2"): "CROUCH",
                ord("3"): "JUMP",
                ord("0"): "SKIP",
                ord("u"): "",
            }

            if key in navigation:

                # Prevent the user from moving beyond the first or last frame
                index = max(0, min(len(rows) - 1, index + navigation[key]))

            elif key == ord("b"):

                # Mark the beginning of a group of frames
                anchor = index

            elif key == 27:

                # Press Escape to cancel the selected range
                anchor = None

            elif key in choices:

                # Apply the selected label to one frame or the entire range
                assign(rows, index if anchor is None else anchor, index, choices[key])

                # Save progress immediately after every change
                save_labels(output, fields, rows)
                anchor = None

                # Automatically move to the next frame after assigning a label
                # Stay on the current frame when clearing a label
                if key != ord("u"):
                    index = min(len(rows) - 1, index + 1)

        # Save the final labels before closing the program
        save_labels(output, fields, rows)

        print("Saved:", output)

        # Show the total number of frames for each movement
        print(
            "Label counts:", dict(Counter(row["label"] or "UNLABELLED" for row in rows))
        )

        print(
            "Reopen the same session to resume. Unlabelled/SKIP rows must not train the model."
        )

    finally:

        # Release the video and close the preview window
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()