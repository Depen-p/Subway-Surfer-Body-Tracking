import math
import time
from statistics import mean

# Body points needed for calibration
POINTS = ("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip")


class StandingCalibration:
    def __init__(self, duration=2.5, min_samples=20, stability_ratio=0.04):

        # Make sure the calibration settings are valid
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive and finite")

        if not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError("min_samples must be an integer >= 2")

        if not math.isfinite(stability_ratio) or stability_ratio <= 0:
            raise ValueError("stability_ratio must be positive and finite")

        self.duration = duration  # How long the player needs to stand still
        self.min_samples = min_samples  # Minimum number of frames needed
        self.stability_ratio = stability_ratio  # How much movement is allowed

        self.reset()

    def reset(self):
        # Clear previous calibration when starting over
        self.samples = []
        self.started_at = None
        self.last_timestamp = None
        self.result = None
        self.progress = 0.0
        self.status = "Stand upright in the middle with your head and hips visible."

    def _restart_collection(self, message):
        # Restart the countdown if the player moves too much
        self.samples = []
        self.started_at = None
        self.progress = 0.0
        self.status = message

    @staticmethod
    def _valid_pose(pose):

        # Check if the camera successfully detected the player
        if not isinstance(pose, dict) or pose.get("tracking_ok") is not True:
            return False

        # Check whether all required body points are available
        for name in POINTS:
            point = pose.get(name)

            # Each body point should contain an x and y coordinate
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                return False

            # Coordinates must be valid numbers between 0 and 1
            for value in point:
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    return False

        return True

    def update(self, pose, timestamp=None):

        # Use the saved measurements once calibration is complete
        if self.result is not None:
            return dict(self.result)

        # Get the current time to track calibration progress
        now = time.monotonic() if timestamp is None else timestamp

        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")

        if self.last_timestamp is not None and now <= self.last_timestamp:
            raise ValueError("timestamps must increase")

        # Restart calibration if the camera pauses for over half a second
        gap = self.last_timestamp is not None and now - self.last_timestamp > 0.5
        self.last_timestamp = now

        if gap:
            self._restart_collection("Camera paused. Stand still again.")

        # Wait until the required body points are visible
        if not self._valid_pose(pose):
            self._restart_collection("Waiting for reliable upper-body tracking.")
            return None

        # Find the average position of both shoulders and hips
        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2
        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2

        # Use torso height as a reference for different player sizes
        torso_height = hip_y - shoulder_y

        # Make sure the player is upright and inside the middle 30% of the screen
        if not (
            pose["nose"][1] < shoulder_y < hip_y
            and torso_height > 0.05
            and 0.35 <= hip_x <= 0.65
        ):
            self._restart_collection("Stand upright in the middle column.")
            return None

        # Compare the current body position with the first recorded frame
        if self.samples:
            anchor = self.samples[0]

            # Allow a small amount of natural body movement
            limit = self.stability_ratio * anchor["torso_height"]

            # Calculate how far each body point has moved
            moved = any(
                math.hypot(
                    pose[name][0] - anchor["points"][name][0],
                    pose[name][1] - anchor["points"][name][1],
                )
                > limit
                for name in POINTS
            )

            # Restart if the player moves beyond the allowed distance
            if moved:
                self._restart_collection("Movement detected. Hold still again.")
                return None

        # Start the timer when the first valid frame is received
        if self.started_at is None:
            self.started_at = now

        # Save the player's measurements for the current frame
        self.samples.append(
            {
                # Estimate chest position 35% of the way from shoulders to hips
                "chest_y": shoulder_y + 0.35 * (hip_y - shoulder_y),
                "hip_y": hip_y,
                "shoulder_y": shoulder_y,
                "torso_height": torso_height,
                "points": {name: tuple(pose[name]) for name in POINTS},
            }
        )

        # Calculate calibration progress based on time and frames collected
        elapsed = now - self.started_at
        self.progress = min(
            1.0, elapsed / self.duration, len(self.samples) / self.min_samples
        )

        self.status = "Calibrating: keep standing still."

        # Finish calibration after 2.5 seconds and at least 20 valid frames
        if elapsed >= self.duration and len(self.samples) >= self.min_samples:

            keys = ("chest_y", "hip_y", "shoulder_y", "torso_height")

            # Average the measurements to reduce small tracking errors
            self.result = {
                key: mean(sample[key] for sample in self.samples) for key in keys
            }

            self.status = "Calibration complete."

            return dict(self.result)

        # Continue collecting frames until calibration is complete
        return None


if __name__ == "__main__":

    # Sample coordinates for testing without using the webcam
    example_pose = {
        "tracking_ok": True,
        "nose": (0.50, 0.15),
        "left_shoulder": (0.40, 0.30),
        "right_shoulder": (0.60, 0.30),
        "left_hip": (0.44, 0.55),
        "right_hip": (0.56, 0.55),
        "left_ankle": (0.44, 0.90),
        "right_ankle": (0.56, 0.90),
    }

    calibration = StandingCalibration()

    # Simulate a camera running at 30 frames per second
    for frame in range(80):
        references = calibration.update(example_pose, timestamp=frame / 30)

        if references is not None:
            print("Example coordinates only - not a real camera calibration.")
            print(references)
            break