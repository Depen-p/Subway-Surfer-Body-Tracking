import math
import time
from shoulder_features import shoulder_features


# Divide the camera into three lanes
# Left 35%, middle 30% and right 35%
LANE_LEFT_BOUNDARY = 0.35
LANE_RIGHT_BOUNDARY = 0.65


class MovementDetector:
    def __init__(
        self,
        references,
        lane_margin=0.01,
        stable_seconds=0.02,
        foot_rise_ratio=0.03,
        hip_rise_ratio=0.02,
        crouch_margin_ratio=0.01,
    ):

        # Get the player's standing measurements from calibration
        keys = ("chest_y", "hip_y", "shoulder_y", "torso_height")
        self.references = {key: float(references[key]) for key in keys}

        # Make sure the calibration measurements are valid
        if not all(math.isfinite(v) and 0 < v <= 1 for v in self.references.values()):
            raise ValueError("References must be finite normalized values in (0, 1].")

        # Group the sensitivity settings so we can check them together
        settings = (
            lane_margin,
            stable_seconds,
            foot_rise_ratio,
            hip_rise_ratio,
            crouch_margin_ratio,
        )

        # Prevent negative or invalid sensitivity settings
        if not all(math.isfinite(v) and v >= 0 for v in settings):
            raise ValueError("Settings must be finite and nonnegative.")

        # Make sure the lane margin is small enough for the middle lane
        # and the jump thresholds are greater than zero
        if (
            lane_margin >= (LANE_RIGHT_BOUNDARY - LANE_LEFT_BOUNDARY) / 2
            or foot_rise_ratio == 0
            or hip_rise_ratio == 0
        ):
            raise ValueError("Use lane_margin < 0.10 and positive jump thresholds.")

        # Save the movement detection settings
        self.lane_margin = lane_margin
        self.stable_seconds = stable_seconds
        self.foot_rise_ratio = foot_rise_ratio
        self.hip_rise_ratio = hip_rise_ratio
        self.crouch_margin_ratio = crouch_margin_ratio

        self.reset()

    def reset(self):
        # Clear previous movements when restarting the detector
        self.lane = None
        self.posture = None

        # Store movements that are waiting to be confirmed
        self.pending = {}

        self.last_time = None

    @staticmethod
    def _valid(pose):

        # Check whether the camera successfully detected the player
        if not isinstance(pose, dict) or pose.get("tracking_ok") is not True:
            return False

        # Both shoulders and hips are needed to detect movement
        required = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")

        # The player's head may leave the camera frame during a jump
        # Only check the nose coordinates when they are available
        if "nose" in pose:
            required += ("nose",)

        for name in required:
            point = pose.get(name)

            # Each body point should contain an x and y coordinate
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                return False

            # Make sure the coordinates are valid numbers between 0 and 1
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

        # Get the lane boundaries and the extra movement allowed near each line
        left, right, margin = LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY, self.lane_margin

        # The player needs to move slightly past the boundary to change lanes
        # This prevents small body movements from causing accidental lane changes

        # Check where the player is moving from the left lane
        if self.lane == "LEFT":
            if x > right + margin:
                return "RIGHT"

            return "MIDDLE" if x > left + margin else "LEFT"

        # Check where the player is moving from the right lane
        if self.lane == "RIGHT":
            if x < left - margin:
                return "LEFT"

            return "MIDDLE" if x < right - margin else "RIGHT"

        # Check whether the player is leaning left or right from the middle
        if self.lane == "MIDDLE":
            if x < left - margin:
                return "LEFT"

            if x > right + margin:
                return "RIGHT"

            return "MIDDLE"

        # Determine the starting lane when there is no previous lane
        return "LEFT" if x < left else "RIGHT" if x > right else "MIDDLE"

    def _posture_without_nose(self, pose):

        # Use this method when the player's head goes outside the camera frame
        ref = self.references
        size = ref["torso_height"]

        # Find the average height of both shoulders and hips
        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

        # Compare the current position with the player's standing position
        # Divide by torso height to account for different player sizes
        shoulder_rise = (ref["shoulder_y"] - shoulder_y) / size
        hip_rise = (ref["hip_y"] - hip_y) / size

        # Both shoulders and hips must move upwards
        # This prevents a simple shoulder shrug from triggering a jump
        if shoulder_rise > 0.11 and hip_rise > 0.05:
            return "JUMP"

        return "STANDING"

    def _posture_candidate(self, pose):

        # Continue detecting jumps even when the player's head is out of frame
        if "nose" not in pose:
            return self._posture_without_nose(pose)

        # Get the current shoulder and hip positions
        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2

        # Calculate how far the player has moved from their standing position
        head_offset, hip_rise, shoulder_rise = shoulder_features(
            pose["nose"][1], shoulder_y, hip_y, self.references
        )

        # Detect a jump when the shoulders and hips rise high enough
        if shoulder_rise > 0.11 and hip_rise > 0.05:
            return "JUMP"

        # Detect a crouch when the nose moves below the standing chest level
        if head_offset > self.crouch_margin_ratio:
            return "CROUCH"

        # Otherwise, consider the player to be standing
        return "STANDING"

    def _stable(self, field, candidate, current, now):

        # Cancel any pending change if the player returns to their current position
        if candidate == current:
            self.pending.pop(field, None)
            return current

        # Get the previous movement that was waiting to be confirmed
        old_candidate, started = self.pending.get(field, (None, now))

        # Start a new timer whenever a different movement is detected
        if candidate != old_candidate:
            started = now
            self.pending[field] = (candidate, started)

        # Confirm the movement only if it lasts long enough
        # This helps prevent false detections caused by camera noise
        if now - started >= self.stable_seconds:
            self.pending.pop(field, None)
            return candidate

        # Keep the previous movement while waiting for confirmation
        return current

    def update(self, pose, timestamp=None):

        # Get the current time for each camera frame
        now = time.monotonic() if timestamp is None else timestamp

        if not math.isfinite(now):
            raise ValueError("Timestamp must be finite.")

        # Make sure frames are processed in the correct time order
        if self.last_time is not None and now <= self.last_time:
            raise ValueError("Timestamps must increase.")

        # Reset movement history if the camera pauses for over half a second
        if self.last_time is not None and now - self.last_time > 0.5:
            self.reset()

        self.last_time = now

        # Return no movement when tracking is unreliable
        invalid = {
            "tracking_ok": False,
            "target_lane": None,
            "vertical_action": None
        }

        # Clear previous movements if the player is no longer detected properly
        if not self._valid(pose):
            self.lane = self.posture = None
            self.pending.clear()
            return invalid

        # Find the horizontal centre of the player's hips and shoulders
        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
        shoulder_x = (pose["left_shoulder"][0] + pose["right_shoulder"][0]) / 2

        # Calculate how far the player is leaning to either side
        lean = shoulder_x - hip_x

        # Increase the effect of leaning so the player can change lanes
        # without having to move their entire body
        steering_x = shoulder_x + 2.0 * lean

        # Check which lane the player should move to
        # and confirm that the movement is stable
        self.lane = self._stable(
            "lane", self._lane_candidate(steering_x), self.lane, now
        )

        # Check whether the player is standing, jumping or crouching
        self.posture = self._stable(
            "posture", self._posture_candidate(pose), self.posture, now
        )

        # Wait until both the lane and posture have been confirmed
        if self.lane is None or self.posture is None:
            return invalid

        # Send the detected movements to the game controller
        return {
            "tracking_ok": True,
            "target_lane": self.lane,
            "vertical_action": self.posture,
        }