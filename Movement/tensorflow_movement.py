import time
import numpy as np

from shoulder_features import shoulder_features
from movement_rules import MovementDetector


# Inherit the existing movement rules and use TensorFlow for posture detection
class TensorFlowMovementDetector(MovementDetector):

    # The three possible postures that TensorFlow can predict
    labels = ("STANDING", "CROUCH", "JUMP")

    def __init__(self, references, model):
        # Get the calibration measurements and settings from MovementDetector
        super().__init__(references)

        # Store the trained TensorFlow model
        self.model = model

        # Make jumping and crouching easier to detect
        self.jump_sensitivity = 1.25
        self.crouch_sensitivity = 1.15

        # Allow the player to crouch without bending too deeply
        self.shoulder_drop = 0.12  # Shoulders drop by 12% of torso height
        self.hip_drop = 0.08       # Hips drop by 8% of torso height
        self.crouch_delay = 0.12   # How long the crouch must last in seconds

        # Keep track of when the player starts crouching
        self.crouch_start = None

    def reset(self):
        # Clear previous movements and reset the crouch timer
        super().reset()
        self.crouch_start = None

    def update(self, pose, timestamp=None):

        # Reset the crouch timer if the player is no longer tracked properly
        if not self._valid(pose):
            self.crouch_start = None

        # Use the existing movement detector to update the lane and posture
        return super().update(pose, timestamp)

    def _posture_candidate(self, pose):

        # Get the time of the current frame
        now = self.last_time

        # Use shoulder and hip movements to detect jumps
        # when the player's head goes outside the camera frame
        if "nose" not in pose:
            self.crouch_start = None
            return self._posture_without_nose(pose)

        # Find the average height of both shoulders
        shoulder_y = (
            pose["left_shoulder"][1] + pose["right_shoulder"][1]
        ) / 2

        # Find the average height of both hips
        hip_y = (
            pose["left_hip"][1] + pose["right_hip"][1]
        ) / 2

        # Compare the player's current position with their standing position
        values = shoulder_features(
            pose["nose"][1],
            shoulder_y,
            hip_y,
            self.references
        )

        # Separate the three measurements for later calculations
        head_offset, hip_rise, shoulder_rise = values

        # Convert the measurements into the input format used by TensorFlow
        features = np.array([values], dtype="float32")

        # Ask the trained model to predict the player's posture
        scores = self.model(features, training=False)

        # Get the prediction scores for standing, crouching and jumping
        predictions = np.array(scores[0], dtype=float)

        # Increase the scores for crouching and jumping to improve sensitivity
        predictions[1] *= self.crouch_sensitivity
        predictions[2] *= self.jump_sensitivity

        # Choose the posture with the highest adjusted score
        prediction = self.labels[int(np.argmax(predictions))]

        # Prioritise jumping so it can cancel a possible crouch
        if prediction == "JUMP":
            self.crouch_start = None
            return "JUMP"

        # Check whether both the shoulders and hips have moved down enough
        shoulders_down = shoulder_rise < -self.shoulder_drop
        hips_down = hip_rise < -self.hip_drop

        # Detect a crouch through body movement or TensorFlow's prediction
        if (shoulders_down and hips_down) or prediction == "CROUCH":

            # Start the timer when the player begins crouching
            if self.crouch_start is None:
                self.crouch_start = now

            # Wait a short moment to avoid counting jump preparation as a crouch
            if now - self.crouch_start >= self.crouch_delay:
                return "CROUCH"

        else:
            # Reset the timer when the player stops crouching
            self.crouch_start = None

        # Assume the player is standing if no other action is confirmed
        return "STANDING"