import math
import time


class ClapDetector:
    def __init__(self):
        # Use the player's shoulder width to decide how far apart
        # their hands should be before and during a clap
        self.close_distance = 0.45
        self.open_distance = 0.90

        # Give the player 0.45 seconds to clap
        self.clap_time = 0.45

        # Wait 0.6 seconds before allowing another click
        self.cooldown = 0.6

        # Allow the first clap without having to wait
        self.last_clap = -math.inf

        self.reset()

    def reset(self):
        # Wait for the player to separate their hands again
        self.hands_open_time = None

    def update(self, pose, width, height):
        # Keep track of time to measure how quickly the player claps
        now = time.monotonic()

        # Reset the clap detection if the camera loses track of the player
        if not pose.get("tracking_ok"):
            self.reset()
            return False

        # Both wrists need to be visible to detect a clap
        if "left_wrist" not in pose or "right_wrist" not in pose:
            self.reset()
            return False

        # Get the positions of both wrists
        left = pose["left_wrist"]
        right = pose["right_wrist"]

        # Get the positions of both shoulders
        left_shoulder = pose["left_shoulder"]
        right_shoulder = pose["right_shoulder"]

        # Convert the coordinates into pixels and find the distance
        # between the player's shoulders
        shoulder_width = math.hypot(
            (left_shoulder[0] - right_shoulder[0]) * width,
            (left_shoulder[1] - right_shoulder[1]) * height
        )

        # Ignore the frame if the shoulders appear too close together
        # since the measurement may be inaccurate
        if shoulder_width < 10:
            self.reset()
            return False

        # Find the distance between the player's wrists in pixels
        hand_distance = math.hypot(
            (left[0] - right[0]) * width,
            (left[1] - right[1]) * height
        )

        # Compare hand distance with shoulder width so players can
        # stand at different distances from the camera
        distance_ratio = hand_distance / shoulder_width

        # Find the average height of both hips
        hip_y = (
            pose["left_hip"][1] + pose["right_hip"][1]
        ) / 2

        # Only count claps above the hips to avoid accidental clicks
        # when the player is moving their arms naturally
        if left[1] >= hip_y or right[1] >= hip_y:
            self.reset()
            return False

        # Remember the last time the player's hands were apart
        if distance_ratio >= self.open_distance:
            self.hands_open_time = now
            return False

        # The player needs to open their hands before clapping
        if self.hands_open_time is None:
            return False

        # Ignore the movement if the hands come together too slowly
        if now - self.hands_open_time > self.clap_time:
            self.reset()
            return False

        # Check if the wrists are close enough to count as a clap
        if distance_ratio <= self.close_distance:

            # Make sure holding both hands together only counts once
            self.reset()

            # Check if enough time has passed since the previous clap
            if now - self.last_clap >= self.cooldown:
                self.last_clap = now
                return True

        # No clap was detected in the current frame
        return False