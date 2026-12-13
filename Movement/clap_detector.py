import math
import time


class ClapDetector:
    def __init__(self):
        # Distance relative to shoulder width
        self.close_distance = 0.45
        self.open_distance = 0.90

        # Maximum time allowed to bring hands together
        self.clap_time = 0.45

        # Prevent repeated clicks
        self.cooldown = 0.6
        self.last_clap = -math.inf

        self.reset()

    def reset(self):
        self.hands_open_time = None

    def update(self, pose, width, height):
        now = time.monotonic()

        if not pose.get("tracking_ok"):
            self.reset()
            return False

        # Both wrists must be visible
        if "left_wrist" not in pose or "right_wrist" not in pose:
            self.reset()
            return False

        left = pose["left_wrist"]
        right = pose["right_wrist"]

        left_shoulder = pose["left_shoulder"]
        right_shoulder = pose["right_shoulder"]

        # Calculate shoulder width in pixels
        shoulder_width = math.hypot(
            (left_shoulder[0] - right_shoulder[0]) * width,
            (left_shoulder[1] - right_shoulder[1]) * height
        )

        if shoulder_width < 10:
            self.reset()
            return False

        # Calculate distance between wrists
        hand_distance = math.hypot(
            (left[0] - right[0]) * width,
            (left[1] - right[1]) * height
        )

        distance_ratio = hand_distance / shoulder_width

        # Only detect claps above the hips
        hip_y = (
            pose["left_hip"][1] + pose["right_hip"][1]
        ) / 2

        if left[1] >= hip_y or right[1] >= hip_y:
            self.reset()
            return False

        # Hands are separated and ready to clap
        if distance_ratio >= self.open_distance:
            self.hands_open_time = now
            return False

        if self.hands_open_time is None:
            return False

        # Hands moved together too slowly
        if now - self.hands_open_time > self.clap_time:
            self.reset()
            return False

        # Detect hands coming together
        if distance_ratio <= self.close_distance:
            self.reset()

            if now - self.last_clap >= self.cooldown:
                self.last_clap = now
                return True

        return False