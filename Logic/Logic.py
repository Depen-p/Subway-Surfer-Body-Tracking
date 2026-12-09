import sys
import time
from pynput.keyboard import Controller, Key, Listener

LANES = ("LEFT", "MIDDLE", "RIGHT")
KEYS = {"LEFT": Key.left, "RIGHT": Key.right, "JUMP": Key.up, "CROUCH": Key.down}
KEY_HOLD = 0.03   
KEY_GAP = 0.05    

class GameControls:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.keyboard = None if dry_run else Controller()
        self.quit_requested = False   
        self.enabled = True           
        Listener(on_press=self._hotkey, daemon=True).start()
        self.reset()

    def reset(self):
        self.game_lane = "MIDDLE"   
        self.last_action = None      

    def update(self, movement):
        if not movement.get("tracking_ok"):
            return []

        lane = movement.get("target_lane")
        action = movement.get("vertical_action")
        if lane not in LANES or action not in ("STANDING", "JUMP", "CROUCH"):
            return []

        sent = []
        # Lane
        while self.game_lane != lane:
            step = 1 if LANES.index(lane) > LANES.index(self.game_lane) else -1
            sent.append("RIGHT" if step == 1 else "LEFT")
            self.game_lane = LANES[LANES.index(self.game_lane) + step]

        # Jump / crouch
        if self.last_action is not None and action != self.last_action and action != "STANDING":
            sent.append(action)
        self.last_action = action

        if self.enabled:
            for name in sent:
                self._press(name)
        return sent if self.enabled else []

    def resync(self):
        for name in ("LEFT", "LEFT", "RIGHT"):
            self._press(name)
        self.game_lane = "MIDDLE"

    def _press(self, name):
        if self.dry_run:
            print(f"[Coder 3] {name}")
        else:
            self.keyboard.press(KEYS[name])
            time.sleep(KEY_HOLD)
            self.keyboard.release(KEYS[name])
        time.sleep(KEY_GAP)

    def _hotkey(self, key):
        if key == Key.f8:
            self.enabled = not self.enabled
            print("[Coder 3] Sending keys:", "ON" if self.enabled else "OFF")
        elif key == Key.f9:
            self.quit_requested = True
        elif key == Key.f10:
            self.resync()

if __name__ == "__main__":
    controls = GameControls(dry_run="--dryrun" in sys.argv)
    for i in (3, 2, 1):
        print(f"Click the Subway Surfers window... {i}")
        time.sleep(1)
    tests = [
        ("MIDDLE", "STANDING"), ("LEFT", "STANDING"), ("MIDDLE", "STANDING"),
        ("RIGHT", "STANDING"), ("MIDDLE", "STANDING"), ("MIDDLE", "JUMP"),
        ("MIDDLE", "STANDING"), ("MIDDLE", "CROUCH"), ("MIDDLE", "STANDING"),
    ]
    for lane, action in tests:
        sent = controls.update({"tracking_ok": True, "target_lane": lane, "vertical_action": action})
        print(f"{lane:<6} {action:<8} -> {sent}")
        time.sleep(1)