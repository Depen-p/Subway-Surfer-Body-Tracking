import math
import sys
import time
from pathlib import Path
import cv2
import tensorflow as tf

CODE_FOLDER = Path(__file__).resolve().parent.parent / "Temporary_code"
sys.path.append(str(CODE_FOLDER))   

from calibration import StandingCalibration
from main import CAMERA_INDEX, COUNTDOWN_SECONDS, MIRROR, label, load_model, pose_from_result
from movement_rules import LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY
from tensorflow_movement import TensorFlowMovementDetector
from Logic import GameControls

def main():     
    posture_model = tf.keras.models.load_model(CODE_FOLDER / "shoulder_posture.keras", compile=False) #load the shoulder posture model
    pose_model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX) #video capture object for the webcam
    if not camera.isOpened(): #check if camera is opened successfully
        print("Could not open the webcam.")
        return

    controls = GameControls()
    calibrator = StandingCalibration() #calibration object to calibrate the player's standing position
    detector = None
    countdown_end = time.monotonic() + COUNTDOWN_SECONDS #countdown timer for the calibration process
    last_message = None
    print("Stand in the middle. After calibration, click the Subway Surfers window.")
    print("Camera window: Q quits, C recalibrates. Any window: F9 quits.")

    try:
        while not controls.quit_requested: # loop until the user requests to quit
            ok, frame = camera.read() #read a frame from the camera
            if not ok:
                print("Could not read the camera frame.")
                break
            if MIRROR:
                frame = cv2.flip(frame, 1) #mirror the frame horizontally if MIRROR is set to True

            height, width = frame.shape[:2] # get the height and width of the frame
            result = pose_model(frame, verbose=False, conf=0.4)[0] #get the pose estimation result from the pose model
            pose = pose_from_result(result, width, height) #extract the pose information from the result
            frame = result.plot()
            now = time.monotonic() #get the current time in seconds since the epoch

            if detector is None:
                # Calibrate first: the player stands still in the middle column.
                if now < countdown_end:
                    message = f"Stand upright in the middle: {math.ceil(countdown_end - now)}" #display the countdown message for the calibration process
                else:
                    references = calibrator.update(pose, timestamp=now) #update the calibration process with the current pose and timestamp
                    message = calibrator.status #update the calibration status message if successful
                    if references is not None:
                        detector = TensorFlowMovementDetector(references, posture_model)
                        controls.reset() #reset the game controls after calibration
            else:
                movement = detector.update(pose, timestamp=now) #update the movement detection based on the current pose and timestamp
                keys = controls.update(movement, timestamp=now) #update the game controls based on the detected movement
                if keys:
                    print("KEYS:", keys) #print the keys that were pressed based on the detected movement
                if movement["tracking_ok"]:
                    message = f"LANE: {movement['target_lane']} | POSTURE: {movement['vertical_action']}" #update the message with the current lane and posture information
                else:
                    message = "Waiting for stable full-body tracking."

            for boundary in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY): #draw the lane boundaries on the frame
                x = int(width * boundary)
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1) #draw a white line at the lane boundary
            label(frame, "Subway play | C: recalibrate | Q / F9: quit", 25)
            label(frame, message, 60, (0, 255, 255))
            if message != last_message: #print the message if it has changed since the last frame
                print(message)
                last_message = message

            cv2.imshow("Subway play", frame) #display the frame in a window titled "Subway play"
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): #quit the program if the user presses 'q'
                break
            if key == ord("c"): #recalibrate the game controls if the user presses 'c'
                calibrator.reset()
                detector = None
                countdown_end = now + COUNTDOWN_SECONDS #reset the countdown timer for the calibration process
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()