import time
from pynput import keyboard
from pynput.keyboard import Key

# =====================================================
# SETTINGS (change these if the game uses other keys)
# =====================================================
KEY_LEFT = Key.left      # Subway Surfers (browser / BlueStacks) uses the arrow keys
KEY_RIGHT = Key.right    # for WASD use: "a", "d", "w", "s"
KEY_JUMP = Key.up
KEY_ROLL = Key.down

KEY_HOLD = 0.03          # seconds a key stays pressed
COOLDOWN = 0.15          # same move can't be sent again faster than this (stops double moves)

LANES = ["LEFT", "MIDDLE", "RIGHT"]

# =====================================================
# STATE
# =====================================================
controller = keyboard.Controller()
sending_keys = True      # F8 turns this on/off
quit_requested = False   # F9 sets this to True
last_sent = {}           # move -> time it was last sent


# =====================================================
# HELPERS
# =====================================================
def action_to_key(action):
    """Turn the text from Coder 2 into a key."""
    if action == "JUMPING":
        return KEY_JUMP
    if action == "CROUCHING":
        return KEY_ROLL
    if action.startswith("MOVE"):
        # example: "MOVE MIDDLE -> LEFT"
        parts = action.split()          # ["MOVE", "MIDDLE", "->", "LEFT"]
        old_lane, new_lane = parts[1], parts[3]
        if LANES.index(new_lane) > LANES.index(old_lane):
            return KEY_RIGHT
        return KEY_LEFT
    return None                         # unknown action -> do nothing


def press(key):
    """Press and release one key, like a quick tap."""
    controller.press(key)
    time.sleep(KEY_HOLD)
    controller.release(key)


def send(action):
    """Call this inside fire(action). Sends the move to the game."""
    if not sending_keys:
        return
    key = action_to_key(action)
    if key is None:
        return

    now = time.perf_counter()
    if action in last_sent and now - last_sent[action] < COOLDOWN:
        return                          # sent a moment ago -> skip double move
    last_sent[action] = now

    press(key)
    print("KEY SENT:", action)


def on_hotkey(key):
    """F8 = pause/resume keys, F9 = quit. Works from any window."""
    global sending_keys, quit_requested
    if key == Key.f8:
        sending_keys = not sending_keys
        print("Sending keys:", sending_keys)
    elif key == Key.f9:
        quit_requested = True


keyboard.Listener(on_press=on_hotkey, daemon=True).start()


# =====================================================
# TEST (run this file alone, no camera needed)
# =====================================================
if __name__ == "__main__":
    print("Click the Subway Surfers window in 3 seconds...")
    time.sleep(3)
    tests = ["MOVE MIDDLE -> LEFT", "MOVE LEFT -> MIDDLE", "MOVE MIDDLE -> RIGHT",
             "MOVE RIGHT -> MIDDLE", "JUMPING", "CROUCHING"]
    for action in tests:
        send(action)
        time.sleep(1)
    print("Test done. Did the character move 6 times?")