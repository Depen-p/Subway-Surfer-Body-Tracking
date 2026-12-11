import time
from pynput.keyboard import Controller, Key, Listener
LANES = ("LEFT", "MIDDLE", "RIGHT")
KEYS = {"LEFT": Key.left, "RIGHT": Key.right, "JUMP": Key.up, "CROUCH": Key.down}

class GameControls:
    def __init__(self, lane_cooldown=0.12, key_hold=0.03):
        self.keyboard = Controller()
        self.lane_cooldown = lane_cooldown
        self.key_hold = key_hold
        self.quit_requested = False  # F9 stops play.py from any window
        Listener(on_press=self._on_key, daemon=True).start()
        self.reset()

    def reset(self):
        """Call after calibration. Every Subway Surfers run starts in the middle lane."""
        self.game_lane = "MIDDLE"
        self.last_posture = None
        self.last_lane_time = None

    def update(self, movement, timestamp=None):
        """Press the keys for one detector result and return their names."""
        if not movement.get("tracking_ok"):
            return []
        now = time.monotonic() if timestamp is None else timestamp
        pressed = []

        target = movement["target_lane"]
        ready = self.last_lane_time is None or now - self.last_lane_time >= self.lane_cooldown
        if target != self.game_lane and ready:
            step = 1 if LANES.index(target) > LANES.index(self.game_lane) else -1
            self.game_lane = LANES[LANES.index(self.game_lane) + step]
            self.last_lane_time = now
            pressed.append("RIGHT" if step == 1 else "LEFT")

        posture = movement["vertical_action"]
        if self.last_posture is not None and posture != self.last_posture and posture != "STANDING":
            pressed.append(posture)
        self.last_posture = posture

        for name in pressed:
            self.keyboard.press(KEYS[name])
            time.sleep(self.key_hold)
            self.keyboard.release(KEYS[name])
        return pressed

    def _on_key(self, key):
        if key == Key.f9:
            self.quit_requested = True

if __name__ == "__main__":
    controls = GameControls()
    print("Click Notepad or the Subway Surfers window in 3 seconds...")
    time.sleep(3)
    steps = [
        ("MIDDLE", "STANDING"), ("LEFT", "STANDING"), ("MIDDLE", "STANDING"),
        ("RIGHT", "STANDING"), ("MIDDLE", "JUMP"), ("MIDDLE", "STANDING"),
        ("MIDDLE", "CROUCH"), ("MIDDLE", "STANDING"),
    ]
    for lane, posture in steps:
        movement = {"tracking_ok": True, "target_lane": lane, "vertical_action": posture}
        print(f"{lane:<6} {posture:<8} -> {controls.update(movement)}")
        time.sleep(0.5)