
import math
import time
from statistics import mean

# define the points we need for callibration and their order
POINTS = (
    "nose", "left_shoulder", "right_shoulder", "left_hip",
    "right_hip", "left_ankle", "right_ankle",
)

# stability ratio: maximum allowed movement 
class StandingCalibration:
    def __init__(self, duration=2.5, min_samples=20, stability_ratio=0.04):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive and finite")
        if not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError("min_samples must be an integer >= 2")
        if not math.isfinite(stability_ratio) or stability_ratio <= 0:
            raise ValueError("stability_ratio must be positive and finite")
        self.duration = duration
        self.min_samples = min_samples
        self.stability_ratio = stability_ratio
        self.reset()

    def reset(self):
        """Call when the player or camera changes."""
        self.samples = []
        self.started_at = None
        self.last_timestamp = None
        self.result = None
        self.progress = 0.0
        self.status = "Stand upright in the middle with your feet visible."

    def _restart_collection(self, message):
        self.samples = []
        self.started_at = None
        self.progress = 0.0
        self.status = message

    @staticmethod
    def _valid_pose(pose):
        if not isinstance(pose, dict) or pose.get("tracking_ok") is not True:
            return False
        for name in POINTS:
            point = pose.get(name)
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                return False
            for value in point:
                if (not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value) or not 0 <= value <= 1):
                    return False
        return True

    def update(self, pose, timestamp=None):
        """Return None while collecting, then a dictionary of references.

        timestamp is monotonic seconds (not milliseconds); omit it in the app.
        Invalid tracking or excessive movement restarts the standing interval.
        Once complete, references remain fixed until reset().
        """
        if self.result is not None:
            return dict(self.result)

        now = time.monotonic() if timestamp is None else timestamp
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_timestamp is not None and now <= self.last_timestamp:
            raise ValueError("timestamps must increase")
        gap = self.last_timestamp is not None and now - self.last_timestamp > 0.5
        self.last_timestamp = now
        if gap:
            self._restart_collection("Camera paused. Stand still again.")

        if not self._valid_pose(pose):
            self._restart_collection("Waiting for reliable full-body tracking.")
            return None

        shoulder_y = (pose["left_shoulder"][1] + pose["right_shoulder"][1]) / 2
        hip_y = (pose["left_hip"][1] + pose["right_hip"][1]) / 2
        hip_x = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
        ankle_y = (pose["left_ankle"][1] + pose["right_ankle"][1]) / 2
        body_height = ankle_y - pose["nose"][1]

        if not (pose["nose"][1] < shoulder_y < hip_y < ankle_y
                and body_height > 0.1 and 1 / 3 <= hip_x <= 2 / 3):
            self._restart_collection("Stand upright in the middle column.")
            return None

        # Compare every landmark with the first sample to catch gradual drift.
        if self.samples:
            anchor = self.samples[0]
            limit = self.stability_ratio * anchor["body_height"]
            moved = any(
                math.hypot(pose[name][0] - anchor["points"][name][0],
                           pose[name][1] - anchor["points"][name][1]) > limit
                for name in POINTS
            )
            if moved:
                self._restart_collection("Movement detected. Hold still again.")
                return None

        if self.started_at is None:
            self.started_at = now

        self.samples.append({
            # Chest is an estimated reference, not a measured anatomical point.
            "chest_y": shoulder_y + 0.35 * (hip_y - shoulder_y),
            "hip_y": hip_y,
            "left_ankle_y": pose["left_ankle"][1],
            "right_ankle_y": pose["right_ankle"][1],
            "body_height": body_height,
            "points": {name: tuple(pose[name]) for name in POINTS},
        })

        elapsed = now - self.started_at
        self.progress = min(1.0, elapsed / self.duration,
                            len(self.samples) / self.min_samples)
        self.status = "Calibrating: keep standing still."
        if elapsed >= self.duration and len(self.samples) >= self.min_samples:
            keys = ("chest_y", "hip_y", "left_ankle_y", "right_ankle_y", "body_height")
            self.result = {key: mean(sample[key] for sample in self.samples)
                           for key in keys}
            self.status = "Calibration complete."
            return dict(self.result)
        return None


if __name__ == "__main__":
    # Synthetic demonstration without opening camera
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
    for frame in range(80):
        references = calibration.update(example_pose, timestamp=frame / 30)
        if references is not None:
            print("Example coordinates only - not a real camera calibration.")
            print(references)
            break
