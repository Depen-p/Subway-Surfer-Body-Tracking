"""Manually label collect_data.py recordings. Original CSV/video are untouched.
Run without arguments to choose frames.csv, or pass --session SESSION_FOLDER.
Controls: 1 standing, 2 crouch, 3 jump, 0 skip (label and advance).
A/D previous/next, W/E back/forward 10, B mark range start, Esc cancel range,
U clear current/range, Q save and quit. A marked range is inclusive.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path
import os
import tempfile

LABELS = {
    "": "unlabelled",
    "STANDING": "standing/non-action",
    "CROUCH": "ducking",
    "JUMP": "airborne",
    "SKIP": "unusable/unclear",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    required = {
        "frame_index",
        "time_seconds",
        "tracking_ok",
        "label",
        "participant",
        "session",
    }
    if not fields or not required.issubset(fields) or not rows:
        raise ValueError("Expected a nonempty frames.csv created by collect_data.py.")
    for i, row in enumerate(rows):
        if row["frame_index"] != str(i):
            raise ValueError("Frame IDs must be consecutive and start at zero.")
        if row["tracking_ok"] not in ("0", "1") or row["label"] not in LABELS:
            raise ValueError(f"Invalid tracking flag or label in row {i}.")
    return fields, rows


def load_session(folder):
    fields, original = read_csv(folder / "frames.csv")
    output = folder / "frames_labeled.csv"
    rows = original
    if output.exists():
        saved_fields, rows = read_csv(output)
        if saved_fields != fields or len(rows) != len(original):
            raise ValueError("Saved labels do not match this recording.")
        for old, new in zip(original, rows):
            if any(old[k] != new[k] for k in fields if k != "label"):
                raise ValueError(
                    "Saved labels have different source measurements. Stopping."
                )
    for row in rows:
        if row["tracking_ok"] == "0":
            row["label"] = "SKIP"
    return fields, rows, output


def save_labels(path, fields, rows):
    # Atomic replacement protects the previous labels if writing is interrupted.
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
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def assign(rows, start, end, value):
    for i in range(min(start, end), max(start, end) + 1):
        rows[i]["label"] = value if rows[i]["tracking_ok"] == "1" else "SKIP"


def main():
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path)
    args = parser.parse_args()
    if args.session is None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            selected = filedialog.askopenfilename(
                title="Choose frames.csv from ONE recording session",
                initialdir=str(Path(__file__).resolve().parent / "training_data"),
                filetypes=[("CSV files", "*.csv")],
            )
        finally:
            root.destroy()
        if not selected:
            return
        folder = Path(selected).parent
    else:
        folder = args.session.resolve()
    fields, rows, output = load_session(folder)
    video_path = folder / "video.avi"
    cap = cv2.VideoCapture(str(video_path))
    window = "Label recording - click here for keyboard controls"
    try:
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open {video_path}")
        # Decode to check real frame count, rather than relying on AVI metadata.
        print("Checking that video frames match CSV rows...")
        count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
        if count != len(rows):
            raise ValueError(
                f"Video has {count} readable frames, CSV has {len(rows)} rows. Do not label: they do not match."
            )
        save_labels(output, fields, rows)
        index = next((i for i, row in enumerate(rows) if row["label"] == ""), 0)
        anchor = None
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1000, 800)
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - (index + 1)) > 0.5:
                raise RuntimeError(
                    f"Cannot reliably seek frame {index}; labels saved up to previous action."
                )
            # Resize for readable instructions; raw video remains unchanged.
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (1000, max(1, round(h * 1000 / w))))
            frame = cv2.copyMakeBorder(
                frame, 190, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)
            )
            counts = Counter(row["label"] for row in rows)
            row = rows[index]
            info = [
                f"Frame {index}/{len(rows)-1} | Capture time {float(row['time_seconds']):.3f}s | Label: {row['label'] or 'UNLABELLED'}",
                "1 STANDING   2 CROUCH   3 JUMP   0 SKIP   (labels then advances)",
                "A/D: previous/next    W/E: -10/+10    U: clear label    Q: save/quit",
                "B: mark start of range; navigate to end, then press a label. Esc: cancel.",
                f"Range: {str(anchor) + ' to ' + str(index) if anchor is not None else 'none'} | Unlabelled: {counts['']} | Invalid tracking: {row['tracking_ok'] == '0'}",
                "Label what you SEE. JUMP = airborne; unclear frames = SKIP.",
            ]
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
            key = cv2.waitKey(50) & 0xFF
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or key == ord(
                "q"
            ):
                break
            navigation = {ord("a"): -1, ord("d"): 1, ord("w"): -10, ord("e"): 10}
            choices = {
                ord("1"): "STANDING",
                ord("2"): "CROUCH",
                ord("3"): "JUMP",
                ord("0"): "SKIP",
                ord("u"): "",
            }
            if key in navigation:
                index = max(0, min(len(rows) - 1, index + navigation[key]))
            elif key == ord("b"):
                anchor = index
            elif key == 27:
                anchor = None
            elif key in choices:
                assign(rows, index if anchor is None else anchor, index, choices[key])
                save_labels(output, fields, rows)
                anchor = None
                if key != ord("u"):
                    index = min(len(rows) - 1, index + 1)
        save_labels(output, fields, rows)
        print("Saved:", output)
        print(
            "Label counts:", dict(Counter(row["label"] or "UNLABELLED" for row in rows))
        )
        print(
            "Reopen the same session to resume. Unlabelled/SKIP rows must not train the model."
        )
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
