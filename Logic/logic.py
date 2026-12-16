import sys
import time
from pynput.keyboard import Controller, Key, Listener

LANES = ("LEFT", "MIDDLE", "RIGHT")
KEYS = {"LEFT": Key.left, "RIGHT": Key.right, "JUMP": Key.up, "CROUCH": Key.down}
KEY_HOLD = 0.03   #key hold time for each key press
KEY_GAP = 0.05    #gap between key presses

class GameControls:              #game controls for Subway Surfers
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.keyboard = None if dry_run else Controller()
        self.quit_requested = False   
        self.enabled = True           
        Listener(on_press=self._hotkey, daemon=True).start() #press f8 to toggle sending keys, f9 to quit, f10 to resync
        self.reset()   

    def reset(self):
        self.game_lane = "MIDDLE"   #reset the game lane to middle
        self.last_action = None      #reset the last action to None

    def update(self, movement):
        if not movement.get("tracking_ok"): #check if tracking is ok
            return []

        lane = movement.get("target_lane") #get the target lane
        action = movement.get("vertical_action") #get the vertical action
        if lane not in LANES or action not in ("STANDING", "JUMP", "CROUCH"): #check if the lane and action are valid
            return []
        sent = []
        # Lane
        while self.game_lane != lane: #move to the target lane
            step = 1 if LANES.index(lane) > LANES.index(self.game_lane) else -1 #determine the direction of movement
            sent.append("RIGHT" if step == 1 else "LEFT") #append the direction to the sent list
            self.game_lane = LANES[LANES.index(self.game_lane) + step] #update the current lane

        # Jump / crouch
        if self.last_action is not None and action != self.last_action and action != "STANDING": #check if the action is different from the last action and not standing
            sent.append(action)
        self.last_action = action

        if self.enabled: #send the keys if enabled
            for name in sent: #press the key corresponding to the action
                self._press(name) 
        return sent if self.enabled else []

    def resync(self):
        for name in ("LEFT", "LEFT", "RIGHT"): #press left twice and right once to resync the game lane to middle
            self._press(name) 
        self.game_lane = "MIDDLE" #reset the game lane to middle

    def _press(self, name): #press a key corresponding to the action
        if self.dry_run:
            print(f"[Coder 3] {name}") 
        else:
            self.keyboard.press(KEYS[name]) 
            time.sleep(KEY_HOLD)
            self.keyboard.release(KEYS[name])
        time.sleep(KEY_GAP)

    def _hotkey(self, key): 
        if key == Key.f8: #toggle sending keys
            self.enabled = not self.enabled 
            print("[Coder 3] Sending keys:", "ON" if self.enabled else "OFF")
        elif key == Key.f9: #quit the program
            self.quit_requested = True
        elif key == Key.f10: #resync the game lane to middle
            self.resync()

if __name__ == "__main__":
    controls = GameControls(dry_run="--dryrun" in sys.argv)
    for i in (3, 2, 1):     #countdown before starting the test
        print(f"Click the Subway Surfers window... {i}")
        time.sleep(1)
    tests = [
        ("MIDDLE", "STANDING"), ("LEFT", "STANDING"), ("MIDDLE", "STANDING"),
        ("RIGHT", "STANDING"), ("MIDDLE", "STANDING"), ("MIDDLE", "JUMP"),
        ("MIDDLE", "STANDING"), ("MIDDLE", "CROUCH"), ("MIDDLE", "STANDING"),
    ]
    for lane, action in tests:
        sent = controls.update({"tracking_ok": True, "target_lane": lane, "vertical_action": action}) #update the game state
        print(f"{lane:<6} {action:<8} -> {sent}") #print the sent keys
        time.sleep(1)