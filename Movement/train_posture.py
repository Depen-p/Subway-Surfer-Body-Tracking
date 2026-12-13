import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

import json
from shoulder_features import FEATURES, shoulder_features

# The three postures that the model needs to recognise
LABELS = ("STANDING", "CROUCH", "JUMP")

# Keep P04's recordings for testing the trained model
TEST_PLAYER = "P04"

# Get the folder where this Python file is located
folder = Path(__file__).resolve().parent

# Store body measurements in X and their corresponding labels in Y
train_x, train_y = [], []
test_x, test_y = [], []

# Go through every labelled recording in the training_data folder
for path in sorted((folder / "training_data").glob("*/frames_labeled.csv")):

    # Get the player's original standing measurements from calibration
    metadata_path = path.parent / "metadata.json"

    with metadata_path.open(encoding="utf-8") as file:
        ref = json.load(file)["references"]

    # Older recordings did not store shoulder height
    # Calculate it using the chest and hip measurements we already have
    if "shoulder_y" not in ref:
        ref["shoulder_y"] = (ref["chest_y"] - 0.35 * ref["hip_y"]) / 0.65
        ref["torso_height"] = ref["hip_y"] - ref["shoulder_y"]

    # Read each recorded frame from the labelled CSV file
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):

            # Remove extra spaces and make all labels uppercase
            label = row["label"].strip().upper()

            # Ignore frames with failed tracking, missing labels or SKIP labels
            if row["tracking_ok"] != "1" or label not in LABELS:
                continue

            # Calculate the average height of both shoulders
            shoulder_y = (
                float(row["left_shoulder_y"]) + float(row["right_shoulder_y"])
            ) / 2

            # Calculate the average height of both hips
            hip_y = (float(row["left_hip_y"]) + float(row["right_hip_y"])) / 2

            # Compare the recorded body positions with the standing measurements
            features = shoulder_features(
                float(row["nose_y"]), shoulder_y, hip_y, ref
            )

            # Skip frames containing invalid numerical values
            if not np.isfinite(features).all():
                continue

            # Use P04's recordings to test the model on a different player
            if row["participant"].strip() == TEST_PLAYER:
                test_x.append(features)
                test_y.append(LABELS.index(label))

            # Use the remaining players' recordings to train the model
            else:
                train_x.append(features)
                train_y.append(LABELS.index(label))

# Convert the lists into NumPy arrays that TensorFlow can process
train_x = np.array(train_x, dtype="float32")
train_y = np.array(train_y, dtype="int32")
test_x = np.array(test_x, dtype="float32")
test_y = np.array(test_y, dtype="int32")

# Count how many training frames belong to each posture
counts = np.bincount(train_y, minlength=len(LABELS))

# Make sure all three postures have training data and testing data is available
if 0 in counts or len(test_y) == 0:
    raise ValueError("Check that training has all three labels and P04 has test data.")

print(f"Training frames: {len(train_y)} | Test frames: {len(test_y)}")

# Some movements, especially jumping, have fewer recorded frames
# Give these movements more importance so the model can learn them better
class_weights = {
    i: len(train_y) / (len(LABELS) * int(count))
    for i, count in enumerate(counts)
}

# Use the same random seed to make training results more consistent
tf.keras.utils.set_random_seed(42)

# Put the three body measurements on a similar scale
# Only use training data to avoid giving the model information from the test player
normalizer = tf.keras.layers.Normalization()
normalizer.adapt(train_x)

# Build the neural network for posture recognition
model = tf.keras.Sequential([

    # Receive the three body measurements as input
    tf.keras.Input(shape=(len(FEATURES),)),

    # Apply the normalisation calculated from the training data
    normalizer,

    # Use 16 neurons to learn patterns between different body movements
    tf.keras.layers.Dense(16, activation="relu"),

    # Produce a probability for standing, crouching and jumping
    tf.keras.layers.Dense(len(LABELS), activation="softmax"),
])

# Use Adam to adjust the model's weights during training
# The loss function measures how far the predictions are from the correct labels
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

# Train the model by going through the dataset 30 times
# Process 32 frames at a time and apply the class weights
model.fit(train_x, train_y, epochs=30, batch_size=32, class_weight=class_weights)

# Test the trained model using P04's recordings
# Choose the posture with the highest predicted probability for each frame
predicted = model.predict(test_x, verbose=0).argmax(axis=1)

# Compare the model's predictions with the manually assigned labels
print(f"\nResults for {TEST_PLAYER}")
print("Actual posture -> predicted STANDING / CROUCH / JUMP")

# Count how many frames were classified correctly and incorrectly
for i, name in enumerate(LABELS):
    totals = np.bincount(predicted[test_y == i], minlength=len(LABELS))
    print(f"{name:8} -> {totals.tolist()}")

# Save the trained model so it can be used during gameplay
# This avoids having to retrain the model every time the program starts
model.save(folder / "shoulder_posture.keras")
print("\nSaved shoulder_posture.keras")