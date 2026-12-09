"""Coder 2: classify body coordinates. No camera or keyboard dependencies.

Input: the normalized pose dictionary and StandingCalibration references.
Output: tracking_ok, target_lane, vertical_action. Outputs are STATES, not
keypress events. Coder 3 must handle one-shot actions and game-lane estimates.
"""
import math
import time


# Shared with the preview so the drawing and detection agree.
LANE_LEFT_BOUNDARY = 0.40
LANE_RIGHT_BOUNDARY = 0.60


class MovementDetector:
    def __init__(self, references, lane_margin=0.02, stable_seconds=0.06,
                 foot_rise_ratio=0.03, hip_rise_ratio=0.02,
                 crouch_margin_ratio=0.01):
        # Ratios are initial tuning values, not validated physical measurements.
        keys = ("chest_y", "hip_y", "left_ankle_y", "right_ankle_y", "body_height")
        self.references = {key: float(references[key]) for key in keys}
        if not all(math.isfinite(v) and 0 < v <= 1
                   for v in self.references.values()):
            raise ValueError("References must be finite normalized values in (0, 1].")
        settings = (lane_margin, stable_seconds, foot_rise_ratio,
                    hip_rise_ratio, crouch_margin_ratio)
        if not all(math.isfinite(v) and v >= 0 for v in settings):
            raise ValueError("Settings must be finite and nonnegative.")
        if lane_margin >= (LANE_RIGHT_BOUNDARY - LANE_LEFT_BOUNDARY) / 2 or foot_rise_ratio == 0 or hip_rise_ratio == 0:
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
        for name in ("nose", "left_hip", "right_hip", "left_ankle", "right_ankle"):
            point = pose.get(name)
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                return False
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v) and 0 <= v <= 1 for v in point):
                return False
        return True

    def _lane_candidate(self, x):
        left, right, margin = LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY, self.lane_margin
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
    def _posture_candidate(self, pose):
        ref = self.references
        size = ref["body_height"]
        head_offset = pose["nose"][1] - ref["chest_y"]
        margin = self.crouch_margin_ratio * size
        # Separate entry/exit thresholds reduce flickering around the chest line.
        if head_offset > margin or (self.posture == "CROUCH" and head_offset > -margin):
            return "CROUCH"
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2
        rises = (ref["left_ankle_y"] - pose["left_ankle"][1],
                 ref["right_ankle_y"] - pose["right_ankle"][1],
                 ref["hip_y"] - hip_y)
        # Lower exit thresholds keep a jump from flickering near its peak/landing.
        factor = 0.5 if self.posture == "JUMP" else 1.0
        foot_threshold = self.foot_rise_ratio * size * factor
        hip_threshold = self.hip_rise_ratio * size * factor
        if rises[0] > foot_threshold and rises[1] > foot_threshold and rises[2] > hip_threshold:
            return "JUMP"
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
        """Call once per frame; optional timestamp is monotonic SECONDS.

        tracking_ok=False also means warming up after lost tracking. Consumers
        must ignore both output fields then. References never adapt silently.
        """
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
        x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
        self.lane = self._stable("lane", self._lane_candidate(x), self.lane, now)
        self.posture = self._stable("posture", self._posture_candidate(pose),
                                    self.posture, now)
        if self.lane is None or self.posture is None:
            return invalid
        return {"tracking_ok": True, "target_lane": self.lane,
                "vertical_action": self.posture}
