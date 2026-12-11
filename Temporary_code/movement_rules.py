import math
import time
from shoulder_features import shoulder_features
# The camera preview uses these same lines to draw the three lanes.
LANE_LEFT_BOUNDARY = 0.40
LANE_RIGHT_BOUNDARY = 0.60


class MovementDetector:
    def __init__(
        self,
        references,
        lane_margin=0.02,
        stable_seconds=0.06,
        foot_rise_ratio=0.03,
        hip_rise_ratio=0.02,
        crouch_margin_ratio=0.01,
    ):

        # Save the player's standing measurements from calibration.
        keys = ("chest_y", "hip_y", "shoulder_y", "torso_height")
        self.references = {key: float(references[key]) for key in keys}

        if not all(math.isfinite(v) and 0 < v <= 1 for v in self.references.values()):
            raise ValueError("References must be finite normalized values in (0, 1].")

        settings = (
            lane_margin,
            stable_seconds,
            foot_rise_ratio,
            hip_rise_ratio,
            crouch_margin_ratio,
        )

        if not all(math.isfinite(v) and v >= 0 for v in settings):
            raise ValueError("Settings must be finite and nonnegative.")

        if (
            lane_margin >= (LANE_RIGHT_BOUNDARY - LANE_LEFT_BOUNDARY) / 2
            or foot_rise_ratio == 0
            or hip_rise_ratio == 0
        ):
            raise ValueError("Use lane_margin < 0.10 and positive jump thresholds.")

        self.lane_margin = lane_margin
        self.stable_seconds = stable_seconds
        self.foot_rise_ratio = foot_rise_ratio
        self.hip_rise_ratio = hip_rise_ratio
        self.crouch_margin_ratio = crouch_margin_ratio
        self.reset()

    def reset(self):
        """Clear movement history; create a new detector after recalibration."""
        self.lane = None
        self.posture = None
        self.pending = {}
        self.last_time = None

    @staticmethod
    def _valid(pose):
        if not isinstance(pose, dict) or pose.get("tracking_ok") is not True:
            return False

        required = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        if "nose" in pose:
            required += ("nose",)

        for name in required:
            point = pose.get(name)

            if not isinstance(point, (tuple, list)) or len(point) != 2:
                return False

            if not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                and 0 <= v <= 1
                for v in point
            ):
                return False

        return True

    def _lane_candidate(self, x):
        left, right, margin = LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY, self.lane_margin

        # Cross a little past the line before switching lanes.
        # This stops small hip movements near a line from switching lanes repeatedly.
        if self.lane == "LEFT":
            if x > right + margin:
                return "RIGHT"
            return "MIDDLE" if x > left + margin else "LEFT"

        if self.lane == "RIGHT":
            if x < left - margin:
                return "LEFT"
            return "MIDDLE" if x < right - margin else "RIGHT"

        if self.lane == "MIDDLE":
            if x < left - margin:
                return "LEFT"
            if x > right + margin:
                return "RIGHT"
            return "MIDDLE"

        return "LEFT" if x < left else "RIGHT" if x > right else "MIDDLE"

    def _posture_without_nose(self, pose):
        ref = self.references
        size = ref["torso_height"]

        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

        shoulder_rise = (ref["shoulder_y"] - shoulder_y) / size
        hip_rise = (ref["hip_y"] - hip_y) / size

        # Both must rise so a shoulder shrug alone doesn't trigger a jump.
        if shoulder_rise > 0.15 and hip_rise > 0.08:
            return "JUMP"

        return "STANDING"
    def _posture_candidate(self, pose):
        if "nose" not in pose:
            return self._posture_without_nose(pose)
        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

        head_offset, hip_rise, shoulder_rise = shoulder_features(
            pose["nose"][1], shoulder_y, hip_y, self.references
        )

        # Starting thresholds for the rule-based preview.
        if shoulder_rise > 0.15 and hip_rise > 0.08:
            return "JUMP"
        if head_offset > self.crouch_margin_ratio:
            return "CROUCH"
        return "STANDING"

    def _stable(self, field, candidate, current, now):
        if candidate == current:
            self.pending.pop(field, None)
            return current
        old_candidate, started = self.pending.get(field, (None, now))
        if candidate != old_candidate:
            started = now
            self.pending[field] = (candidate, started)
        if now - started >= self.stable_seconds:
            self.pending.pop(field, None)
            return candidate
        return current

    def update(self, pose, timestamp=None):

        now = time.monotonic() if timestamp is None else timestamp
        if not math.isfinite(now):
            raise ValueError("Timestamp must be finite.")
        if self.last_time is not None and now <= self.last_time:
            raise ValueError("Timestamps must increase.")
        if self.last_time is not None and now - self.last_time > 0.5:
            self.reset()
        self.last_time = now
        invalid = {"tracking_ok": False, "target_lane": None, "vertical_action": None}
        if not self._valid(pose):
            self.lane = self.posture = None
            self.pending.clear()
            return invalid
        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
        shoulder_x = (pose["left_shoulder"][0] + pose["right_shoulder"][0]) / 2

        # Leaning lets the player steer before their hips cross the line.
        lean = shoulder_x - hip_x
        steering_x = shoulder_x + lean

        self.lane = self._stable("lane", self._lane_candidate(steering_x), self.lane, now)
        self.posture = self._stable(
            "posture", self._posture_candidate(pose), self.posture, now
        )
        if self.lane is None or self.posture is None:
            return invalid
        return {
            "tracking_ok": True,
            "target_lane": self.lane,
            "vertical_action": self.posture,
        }
