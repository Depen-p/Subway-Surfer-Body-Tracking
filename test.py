#---------------1. Import Libraries and Modules----------------------

import math
import sys
import time
from pathlib import Path
import cv2
import tensorflow as tf
from threading import Thread, Lock
from Logic.logic import GameControls
from pynput.mouse import Controller as MouseController, Button


#to locate the folders within the project
PROJECT_FOLDER = Path(__file__).resolve().parent
CODE_FOLDER = PROJECT_FOLDER / "Movement"
LOGIC_FOLDER = PROJECT_FOLDER / "Logic"
CALORIE_FOLDER = Path(__file__).resolve().parent / "Calorie"

#allows Python to import modules from different folders
sys.path.insert(0,str(CODE_FOLDER))
sys.path.insert(0,str(LOGIC_FOLDER))
sys.path.insert(0,str(CALORIE_FOLDER))

from clap_detector import ClapDetector

from calorie_tracker import (
    user_data,
    initialize_calorie_data,
    update_calories,
    create_calorie_window,
    update_calorie_display
)
from calibration import StandingCalibration
from pose_detection import CAMERA_INDEX, COUNTDOWN_SECONDS, MIRROR, label, load_model, pose_from_result
from movement_rules import LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY
from tensorflow_movement import TensorFlowMovementDetector


#---------------2. Camera Stream----------------------

#to continuously capture camera frames using a separate thread
class CameraStream:

    #to initialize the camera settings and start the camera thread
    def __init__(self, index):
        self.camera = cv2.VideoCapture(index) #video capture object for the webcam

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1) #requests a smaller buffer to reduce camera delay

        self.lock = Lock() #prevents simultaneous access to shared frame data
        self.running = True
        self.frame = None
        self.frame_id = 0

        #allows camera capture to run separately from the main program
        self.thread = Thread(target=self.capture, daemon=True)
        self.thread.start()

    #to continuously capture and store the latest camera frame
    def capture(self):
        while self.running:
            success, frame = self.camera.read() #read a frame from the camera

            if not success:
                self.running = False
                break

            with self.lock:
                self.frame = frame
                self.frame_id += 1 #assigns a new ID to each captured frame

    #to return the latest camera frame and its ID
    def read(self):
        with self.lock:
            return self.frame_id, self.frame

    #to stop the camera thread and release the camera
    def release(self):
        self.running = False
        self.thread.join() #waits for the camera thread to finish
        self.camera.release()


#---------------3. Main Program----------------------

#to integrate all modules and manage the overall program flow
def main():

    #gets the player's weight and initializes the calorie tracker
    weight = user_data()
    calorie_root, calorie_label = create_calorie_window()
    calorie_data = initialize_calorie_data()

    posture_model = tf.keras.models.load_model(CODE_FOLDER / "shoulder_posture.keras", compile=False) #load the shoulder posture model
    pose_model = load_model()
    camera = CameraStream(CAMERA_INDEX)
    last_frame_id = -1 #stores the ID of the previously processed frame

    controls = GameControls()
    mouse = MouseController()
    clap_detector = ClapDetector()
    clap_display_until = 0
    calibrator = StandingCalibration() #calibration object to calibrate the player's standing position
    detector = None
    countdown_end = time.monotonic() + COUNTDOWN_SECONDS #countdown timer for the calibration process
    last_message = None
    last_calorie_update = 0


    #---------------4. Window Setup----------------------

    #to create and position the camera preview window
    cv2.namedWindow("Subway play", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Subway play", 400, 300)
    cv2.moveWindow("Subway play", 20, 40)

    #keep the camera visible while playing
    cv2.setWindowProperty(
        "Subway play", cv2.WND_PROP_TOPMOST, 1
    )

    #position the calorie window below the camera
    calorie_root.geometry("+20+400")
    calorie_root.attributes("-topmost", True)

    #initialize the FPS counter
    fps_start = time.monotonic()
    frame_count = 0
    fps = 0

    print("Stand in the middle. After calibration, click the Subway Surfers window.")
    print("Camera window: Q quits, C recalibrates. Any window: F9 quits.")


    #---------------5. Camera and Pose Detection----------------------

    try:
        while not controls.quit_requested: #loop until the user requests to quit
            frame_id, frame = camera.read() #get the latest frame and its ID from the camera

            if not camera.running:
                print("Camera disconnected.")
                break

            #prevents the program from processing the same frame repeatedly
            if frame is None or frame_id == last_frame_id:
                cv2.waitKey(1)
                time.sleep(0.001)
                continue

            last_frame_id = frame_id
            frame = frame.copy() #prevents changes to the original stored frame

            if MIRROR:
                frame = cv2.flip(frame, 1) #mirror the frame horizontally if MIRROR is set to True

            height, width = frame.shape[:2] #get the height and width of the frame

            #get the pose estimation result from the pose model
            result = pose_model(
                frame,
                imgsz=320, #image size used for model prediction
                verbose=False,
                conf=0.4, #minimum detection confidence
                max_det=1 #detect a maximum of one person
            )[0]

            pose = pose_from_result(result, width, height) #extract the pose information from the result
            now = time.monotonic() #get the current monotonic time in seconds

            #default values to prevent calorie accumulation during calibration
            activity = None
            person_detected = False


            #---------------6. Standing Calibration----------------------

            if detector is None:
                #calibrate first: the player stands still in the middle column
                if now < countdown_end:
                    message = f"Stand upright in the middle: {math.ceil(countdown_end - now)}" #display the countdown message for the calibration process

                else:
                    references = calibrator.update(pose, timestamp=now) #update the calibration process with the current pose and timestamp
                    message = calibrator.status #get the current calibration status message

                    #display a warning if body tracking fails
                    if not pose.get("tracking_ok"):
                        message = pose.get("reason", "Tracking failed.")

                    elif "nose" not in pose:
                        message = "Please show your face during calibration."

                    #initialize the movement detector after successful calibration
                    if references is not None:
                        detector = TensorFlowMovementDetector(references, posture_model)
                        controls.reset() #reset the game controls after calibration


            #---------------7. Movement Detection and Game Controls----------------------

            else:
                movement = detector.update(pose, timestamp=now) #update the movement detection based on the current pose and timestamp

                #get the activity and tracking information for calorie calculation
                activity = movement["vertical_action"]
                person_detected = movement["tracking_ok"]

                keys = controls.update(movement) #update the game controls based on the detected movement

                if keys:
                    print("KEYS:", keys) #print the keys that were pressed based on the detected movement

                #detect clapping only when game controls and body tracking are active
                if controls.enabled and movement["tracking_ok"]:
                    if clap_detector.update(pose, width, height):
                        mouse.click(Button.left, 1) #perform one left mouse click
                        clap_display_until = time.monotonic() + 0.5 #display the clap notification for 0.5 seconds
                        print("CLAP DETECTED - LEFT CLICK")
                else:
                    clap_detector.reset()

                if movement["tracking_ok"]:
                    message = f"LANE: {movement['target_lane']} | POSTURE: {movement['vertical_action']}" #update the message with the current lane and posture information
                else:
                    message = "Waiting for stable full-body tracking."


            #---------------8. Calorie Tracking----------------------

            #to calculate and update the total calories burned based on the player's detected activity
            total_calories = update_calories(
                weight,
                activity,
                calorie_data,
                person_detected
            )

            #update the calorie display at intervals of at least 0.25 seconds
            #to reduce unnecessary GUI updates
            if now - last_calorie_update >= 0.25:
                update_calorie_display(
                    calorie_root,
                    calorie_label,
                    total_calories
                )
                last_calorie_update = now


            #---------------9. Camera Display----------------------

            for boundary in (LANE_LEFT_BOUNDARY, LANE_RIGHT_BOUNDARY): #draw the lane boundaries on the frame
                x = int(width * boundary)
                cv2.line(frame, (x, 0), (x, height), (255, 255, 255), 1) #draw a white line at the lane boundary

            label(frame, "Subway play | C: recalibrate | Q / F9: quit", 25)
            label(frame, message, 60, (0, 255, 255))

            #display a temporary notification when clapping is detected
            if now < clap_display_until:
                cv2.putText(
                    frame,
                    "CLAP DETECTED!",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

            if message != last_message: #print the message if it has changed since the last frame
                print(message)
                last_message = message


            #---------------10. FPS Calculation----------------------

            frame_count += 1
            elapsed = time.monotonic() - fps_start

            #calculate the number of processed frames per second
            if elapsed >= 1:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = time.monotonic()

            #display the current FPS on the camera window
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


            #---------------11. Keyboard Input----------------------

            cv2.imshow("Subway play", frame) #display the frame in a window titled "Subway play"
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"): #quit the program if the user presses 'q'
                break

            if key == ord("c"): #restart calibration if the user presses 'c'
                calibrator.reset()
                clap_detector.reset()
                detector = None
                countdown_end = now + COUNTDOWN_SECONDS #reset the countdown timer for the calibration process


    #---------------12. Resource Cleanup----------------------

    #release the camera and close the windows when the main loop ends
    finally:
        camera.release()
        cv2.destroyAllWindows()
        calorie_root.destroy()


#to run the main function only when this file is executed directly
if __name__ == "__main__":
    main()