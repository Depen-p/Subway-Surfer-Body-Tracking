
#---------------1. Get user data----------------------

import tkinter as tk
from tkinter import messagebox
import time


def user_data():
    root = tk.Tk()
    root.title("Player Information")
    root.geometry("350x230")
    root.resizable(False, False)

    title = tk.Label(
        root,
        text="PLAYER INFORMATION",
        font=("Times New Roman", 16, "bold")
    )
    title.pack(pady=20)

    weight_label = tk.Label(
        root,
        text="Enter your weight (kg): ",
        font=("Times New Roman", 12)
    )
    weight_label.pack()

    weight_entry = tk.Entry(
        root,
        font=("Times New Roman", 12),
        justify="center"
    )
    weight_entry.pack(pady=10)

    user_data = {}

    def submit():
        try:
            weight = float(weight_entry.get())

            if weight <= 0:
                messagebox.showerror(
                    "Invalid input",
                    "Weight must be greater than 0."
                )
                return

            user_data["weight"] = weight
            root.destroy()

        except ValueError:
            messagebox.showerror(
                "Invalid input",
                "Please enter a valid number."
            )

    submit_button = tk.Button(
        root,
        text="Submit",
        font=("Times New Roman", 12, "bold"),
        width=15,
        command=submit
    )
    submit_button.pack(pady=15)

    root.mainloop()

    if not user_data:
        raise SystemExit("User cancelled the input window.")

    return user_data["weight"]


def main():
    weight = user_data()


if __name__ == "__main__":
    main()


#---------------2. Calorie Tracker----------------------
def get_met(activity):
    activity_met = {
        "STANDING": 1.3,
        "WALKING": 3.0,
        "CROUCH": 5.0,
        "JUMP": 7.0
    }
    activity = activity.upper()
    if activity in activity_met:
        return activity_met[activity]
    else:
        return 0
    
def calculate_calories(weight, MET, duration):
    calories = (MET * 3.5 * weight / 200) * (duration / 60)
    calories = calories * 1000
    return calories

def initialize_calorie_data():
    calorie_data = {
        "total_calories": 0,
        "last_update": None
    }
    return calorie_data

def update_calories(weight, activity, calorie_data, person_detected):
    current_time = time.time()
    if calorie_data["last_update"] is None:
        calorie_data["last_update"] = current_time
        return calorie_data["total_calories"]
    duration = current_time - calorie_data["last_update"]
    calorie_data["last_update"] = current_time
    if not person_detected:
        return calorie_data["total_calories"]
    if activity is None:
        return calorie_data["total_calories"]
    MET = get_met(activity)
    if MET == 0:
        return calorie_data["total_calories"]
    calories = calculate_calories(
        weight,
        MET,
        duration
    )
    calorie_data["total_calories"] += calories
    return calorie_data["total_calories"]

def create_calorie_window():
    root = tk.Tk()
    root.title("Calorie Tracker")
    root.geometry("350x200")
    root.resizable(False, False)

    title = tk.Label(
        root,
        text="CALORIES BURNED",
        font=("Times New Roman", 16, "bold")
    )
    title.pack(pady=20)

    calorie_label = tk.Label(
        root,
        text="0.00 cal",
        font=("Times New Roman", 24, "bold"),
        fg="green"
    )
    calorie_label.pack(pady=10)

    info_label = tk.Label(
        root,
        text="Keep moving!",
        font=("Times New Roman", 11)
    )
    info_label.pack()

    # Hide window instead of destroying it
    root.protocol("WM_DELETE_WINDOW", root.withdraw)
    return root, calorie_label

def update_calorie_display(root, calorie_label, total_calories):
    calorie_label.config(   #to update the calorie in the label
        text=f"{total_calories:.2f} cal"
    )
    root.update_idletasks()
    root.update()

