import cv2
import time
import numpy as np
from ultralytics import YOLO
import tkinter as tk
from tkinter import *
#import kalibrasi nya

# ==========================================
# 1. USER INPUT WINDOW (TKINTER)
# ==========================================

def get_user_data():

    root = tk.Tk()
    root.title("Player Information")
    root.geometry("350x280")
    root.resizable(False, False)

    # Window title
    title = tk.Label(
        root,
        text="PLAYER INFORMATION",
        font=("Arial", 16, "bold")
    )
    title.pack(pady=20)

    # Weight input
    weight_label = tk.Label(
        root,
        text="Enter your weight (kg):",
        font=("Arial", 11)
    )
    weight_label.pack()

    weight_entry = tk.Entry(
        root,
        font=("Arial", 12),
        justify="center"
    )
    weight_entry.pack(pady=5)

    # Height input
    height_label = tk.Label(
        root,
        text="Enter your height (m):",
        font=("Arial", 11)
    )
    height_label.pack(pady=10)

    height_entry = tk.Entry(
        root,
        font=("Arial", 12),
        justify="center"
    )
    height_entry.pack(pady=5)

    # Store user information
    user_data = {}

    # Submit function
    def submit():

        try:
            weight = float(weight_entry.get())
            height_m = float(height_entry.get())

            # Validate input
            if weight <= 0 or height_m <= 0:
                messagebox.showerror(
                    "Invalid Input",
                    "Weight and height must be greater than 0."
                )
                return

            # Save user information
            user_data["weight"] = weight
            user_data["height_m"] = height_m

            # Close input window
            root.destroy()

        except ValueError:
            messagebox.showerror(
                "Invalid Input",
                "Please enter valid numbers."
            )

    # Submit button
    submit_button = tk.Button(
        root,
        text="Submit",
        font=("Arial", 11, "bold"),
        width=15,
        command=submit
    )
    submit_button.pack(pady=20)

    root.mainloop()

    # Check whether user submitted the information
    if not user_data:
        raise SystemExit("User cancelled the input window.")

    return user_data["weight"], user_data["height_m"]

#to detect if user already click or not
def mouse_callback(event, x, y, flags, param):
    camera_index=0
    global camera_clicked

    if event == cv2.EVENT_LBUTTONDOWN:
        if game_state == WAITING:
            camera_clicked = True

def main():
    get_user_data()

    print("Please stand upright in the middle")

    #if already clicked call function calibration

    for i in range (3,0,-1):
        print (i)
        time.sleep(1)

main()