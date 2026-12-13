import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

import json
from shoulder_features import FEATURES, shoulder_features
# These columns are already saved by collect_data.py.
FEATURES = ("head_offset", "hip_rise", "shoulder_rise")
LABELS = ("STANDING", "CROUCH", "JUMP")
TEST_PLAYER = "P04"

folder = Path(__file__).resolve().parent
train_x, train_y = [], []
test_x, test_y = [], []

for path in sorted((folder / "training_data").glob("*/frames_labeled.csv")):
    metadata_path = path.parent / "metadata.json"
    with metadata_path.open(encoding="utf-8") as file:
        ref = json.load(file)["references"]

    # Older recordings saved chest and hip height.
    # Calibration used chest = shoulder + 0.35 * (hip - shoulder).
    if "shoulder_y" not in ref:
        ref["shoulder_y"] = (ref["chest_y"] - 0.35 * ref["hip_y"]) / 0.65
        ref["torso_height"] = ref["hip_y"] - ref["shoulder_y"]

    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            label = row["label"].strip().upper()

            # Only learn from labelled frames where tracking worked.
            if row["tracking_ok"] != "1" or label not in LABELS:
                continue

            shoulder_y = (
                float(row["left_shoulder_y"]) + float(row["right_shoulder_y"])
            ) / 2
            hip_y = (float(row["left_hip_y"]) + float(row["right_hip_y"])) / 2

            features = shoulder_features(
                float(row["nose_y"]), shoulder_y, hip_y, ref
            )
            if not np.isfinite(features).all():
                continue

            if row["participant"].strip() == TEST_PLAYER:
                test_x.append(features)
                test_y.append(LABELS.index(label))
            else:
                train_x.append(features)
                train_y.append(LABELS.index(label))

train_x = np.array(train_x, dtype="float32")
train_y = np.array(train_y, dtype="int32")
test_x = np.array(test_x, dtype="float32")
test_y = np.array(test_y, dtype="int32")

counts = np.bincount(train_y, minlength=len(LABELS))
if 0 in counts or len(test_y) == 0:
    raise ValueError("Check that training has all three labels and P04 has test data.")

print(f"Training frames: {len(train_y)} | Test frames: {len(test_y)}")

# Give rare jump frames more weight during training.
class_weights = {
    i: len(train_y) / (len(LABELS) * int(count))
    for i, count in enumerate(counts)
}

tf.keras.utils.set_random_seed(42)

# Learn the input scale from the training players only.
normalizer = tf.keras.layers.Normalization()
normalizer.adapt(train_x)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(len(FEATURES),)),
    normalizer,
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(len(LABELS), activation="softmax"),
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
model.fit(train_x, train_y, epochs=30, batch_size=32, class_weight=class_weights)

# Each row shows what the model predicted for one actual posture.
predicted = model.predict(test_x, verbose=0).argmax(axis=1)
print(f"\nResults for {TEST_PLAYER}")
print("Actual posture -> predicted STANDING / CROUCH / JUMP")
for i, name in enumerate(LABELS):
    totals = np.bincount(predicted[test_y == i], minlength=len(LABELS))
    print(f"{name:8} -> {totals.tolist()}")

model.save(folder / "shoulder_posture.keras")
print("\nSaved shoulder_posture.keras")