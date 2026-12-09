import numpy as np
from shoulder_features import shoulder_features
from movement_rules import MovementDetector


class TensorFlowMovementDetector(MovementDetector):
    labels = ("STANDING", "CROUCH", "JUMP")

    def __init__(self, references, model):
        super().__init__(references)
        self.model = model

    def _posture_candidate(self, pose):
        if "nose" not in pose:
            return self._posture_without_nose(pose)
        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

        values = shoulder_features(
            pose["nose"][1], shoulder_y, hip_y, self.references
        )
        features = np.array([values], dtype="float32")
        scores = self.model(features, training=False)
        return self.labels[int(np.argmax(scores[0]))]