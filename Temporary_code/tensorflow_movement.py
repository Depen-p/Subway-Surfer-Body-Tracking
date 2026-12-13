import time
import numpy as np

from shoulder_features import shoulder_features
from movement_rules import MovementDetector


class TensorFlowMovementDetector(MovementDetector):
    labels = ("STANDING", "CROUCH", "JUMP")

    def __init__(self, references, model):
        super().__init__(references)
        self.model = model

        # Movement sensitivity
        self.jump_sensitivity = 1.25
        self.crouch_sensitivity = 1.15

        # Minimum downward movement for crouching
        self.shoulder_drop = 0.12
        self.hip_drop = 0.08
        self.crouch_delay = 0.12

        self.crouch_start = None

    def reset(self):
        super().reset()
        self.crouch_start = None

    def update(self, pose, timestamp=None):
        if not self._valid(pose):
            self.crouch_start = None

        return super().update(pose, timestamp)

    def _posture_candidate(self, pose):

        now = self.last_time

        # Continue detecting jumps if the head leaves the frame
        if "nose" not in pose:
            self.crouch_start = None
            return self._posture_without_nose(pose)

        shoulder_y = (
            pose["left_shoulder"][1] + pose["right_shoulder"][1]
        ) / 2

        hip_y = (
            pose["left_hip"][1] + pose["right_hip"][1]
        ) / 2

        values = shoulder_features(
            pose["nose"][1],
            shoulder_y,
            hip_y,
            self.references
        )

        head_offset, hip_rise, shoulder_rise = values

        features = np.array([values], dtype="float32")

        # Get TensorFlow predictions
        scores = self.model(features, training=False)
        predictions = np.array(scores[0], dtype=float)

        predictions[1] *= self.crouch_sensitivity
        predictions[2] *= self.jump_sensitivity

        prediction = self.labels[int(np.argmax(predictions))]

        # Give jumping priority
        if prediction == "JUMP":
            self.crouch_start = None
            return "JUMP"

        # Detect a shallow crouch
        shoulders_down = shoulder_rise < -self.shoulder_drop
        hips_down = hip_rise < -self.hip_drop

        if (shoulders_down and hips_down) or prediction == "CROUCH":

            if self.crouch_start is None:
                self.crouch_start = now

            # Avoid triggering crouch during a quick jump preparation
            if now - self.crouch_start >= self.crouch_delay:
                return "CROUCH"

        else:
            self.crouch_start = None

        return "STANDING"