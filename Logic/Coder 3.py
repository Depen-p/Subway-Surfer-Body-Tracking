import queue
import sys
import threading
import time

from pynput import keyboard as kb
from pynput.keyboard import Controller, Key

# =====================================================
# SETTINGS
# =====================================================
KEYS = {"LEFT": Key.left, "RIGHT": Key.right, "JUMP": Key.up, "ROLL": Key.down}

KEY_HOLD = 0.03      # seconds a key stays pressed
KEY_GAP = 0.02       # pause between two keys
COOLDOWN = {"LEFT": 0.10, "RIGHT": 0.10, "JUMP": 0.30, "ROLL": 0.30}  # same command can't repeat faster
MAX_AGE = 0.30       # a command older than this is dropped (game already moved on)
LANES = ["LEFT", "MIDDLE", "RIGHT"]


class GameControls:
    def __init__(self, dryrun=False):
        self.dryrun = dryrun
        self.enabled = True          # F8 toggles
        self.quit_requested = False  # F9 sets this, main loop can check it
        self.sent = []               # history (for testing / report)
        self.keyboard = None if dryrun else Controller()
        self.queue = queue.Queue()
        self.last_time = {}
        threading.Thread(target=self._worker, daemon=True).start()
        kb.Listener(on_press=self._hotkey, daemon=True).start()

    # ---------- action text from Coder 1 & 2 -> command ----------
    @staticmethod
    def to_command(action):
        if action == "JUMPING":
            return "JUMP"
        if action == "CROUCHING":
            return "ROLL"
        if action.startswith("MOVE"):            # "MOVE MIDDLE -> LEFT"
            old, new = action[5:].split(" -> ")
            return "RIGHT" if LANES.index(new) > LANES.index(old) else "LEFT"
        return None                              # unknown text -> ignore

    def send(self, action):
        """Call this inside fire(action). Returns the command name, or None if skipped."""
        command = self.to_command(action)
        now = time.perf_counter()
        if command is None or not self.enabled:
            return None
        if now - self.last_time.get(command, -1e9) < COOLDOWN[command]:
            return None                          # double trigger -> skip
        self.last_time[command] = now
        self.queue.put((command, now))           # returns instantly, camera never waits
        return command

    # ---------- background thread that really presses the keys ----------
    def _worker(self):
        while True:
            item = self.queue.get()
            if item is None:
                break
            command, created = item
            if time.perf_counter() - created > MAX_AGE:
                print(f"[Coder 3] {command} dropped (too late)")
                continue
            self.sent.append(command)
            if self.dryrun:
                print(f"[Coder 3] would press {command}")
            else:
                key = KEYS[command]
                self.keyboard.press(key)
                time.sleep(KEY_HOLD)
                self.keyboard.release(key)
            time.sleep(KEY_GAP)

    def _hotkey(self, key):
        if key == kb.Key.f8:
            self.enabled = not self.enabled
            print("[Coder 3] Sending keys:", "ON" if self.enabled else "OFF")
        elif key == kb.Key.f9:
            self.quit_requested = True

    def close(self):
        self.queue.put(None)
        time.sleep(0.1)
        print(f"[Coder 3] Commands sent: {len(self.sent)}")
    

# =====================================================
# TEST WITHOUT CAMERA (same action texts Coder 1 & 2 produce)
# =====================================================
if __name__ == "__main__":
    controls = GameControls(dryrun="--dryrun" in sys.argv)
    for i in (3, 2, 1):
        print(f"Click the Subway Surfers window... {i}")
        time.sleep(1)
    for action in ["MOVE MIDDLE -> LEFT", "MOVE LEFT -> MIDDLE", "MOVE MIDDLE -> RIGHT",
                   "MOVE RIGHT -> MIDDLE", "JUMPING", "CROUCHING"]:
        command = controls.send(action)
        print(f"{action:<22} -> {command}   character moved? [ ]")
        time.sleep(1)
    controls.close()