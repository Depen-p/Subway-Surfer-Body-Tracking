
#---------------1. Get user data----------------------

import tkinter as tk
from tkinter import messagebox
import time

#to create a Player Information window where users can enter their weight.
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

    #creating the weight label
    weight_label = tk.Label(    
        root,
        text="Enter your weight (kg): ",
        font=("Times New Roman", 12)
    )
    weight_label.pack()

    #creating the weight input box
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

            #checks whether the weight is less than or equal to zero
            if weight <= 0: 
                messagebox.showerror(
                    "Invalid input",
                    "Weight must be greater than 0."
                )
                return #stops the function from continuing when the input is invalid.

            user_data["weight"] = weight
            root.destroy()  #to close the window after the user enter a valid values

        #checks whether user enters letters or other invalid values
        except ValueError: 
            messagebox.showerror(
                "Invalid input",
                "Please enter a valid number."
            )

    #to create a Submit button that allows users to confirm their weight
    submit_button = tk.Button(  
        root,
        text="Submit",
        font=("Times New Roman", 12, "bold"),
        width=15,
        command=submit  #to create a submit button that allows users to confirm their weight
    )
    submit_button.pack(pady=15)

    #keeps the window running and waits for user interactions
    root.mainloop() 

    #checks whether the dictionary is still empty
    if not user_data:   
        raise SystemExit("User cancelled the input window.")

    #returns the player's weight so it can be used in the calorie calculation
    return user_data["weight"]  

#to start the user information input process
def main(): 
    weight = user_data()    #returns the entered weight


#---------------2. Calorie Tracker----------------------
#to determine the MET value based on the activity performed by the player
def get_met(activity):  
    activity_met = {    #the values of this MET is based on 2024 Adult Compendium of Physical Activities 
    "STANDING": 1.3,
    "CROUCH": 3.8,
    "JUMP": 7.0
    }

    #to converts the activity name into uppercase letters
    activity = activity.upper() 

    #to return the MET value if the activity is in the dictionary
    if activity in activity_met:   
        return activity_met[activity]
    else:
        return 0    #if not in the dictionary, return 0

#the formula to calculate the calories based on MET5
def calculate_calories(weight, MET, duration):  
    calories = (MET * 3.5 * weight / 200) * (duration / 60) #the formula is taken from:
    return calories   #Herrmann, S. D., et al. (2024). 2024 Adult Compendium of Physical Activities: A third update of the energy costs of human activities. Journal of Sport and Health Science.
                      #Lee, et al. (2025). A Personalized Energy Expenditure Estimation Method Using Modified MET and Heart Rate-Based DQN. Sensors, 25(11), 3416.

def initialize_calorie_data():
    calorie_data = {            #stores the total calories burned by the player
        "total_calories": 0,    #initially, the value is 0 because the player has not started any activity yet
        "last_update": None     #stores the time when the calorie calculation was last updated
    }                           #initially, its value is None because no previous calculation has been performed
    return calorie_data

#To continuously update the total calories burned based on the player's detected activity
def update_calories(weight, activity, calorie_data, person_detected):   
    current_time = time.monotonic()                         #retrieves the current monotonic time
    if calorie_data["last_update"] is None:
        calorie_data["last_update"] = current_time
        return calorie_data["total_calories"]
    duration = current_time - calorie_data["last_update"]   #calculates how much time has passed since the previous update
    calorie_data["last_update"] = current_time
    if not person_detected:
        return calorie_data["total_calories"]               #if the camera cannot detect the player, the program does not add any calories
    if activity is None:                                    #if no activity is recognized, the program does not calculate additional calories
        return calorie_data["total_calories"]
    MET = get_met(activity)
    if MET == 0:
        return calorie_data["total_calories"]              #if the activity is not recognized and its MET value is 0, the program skips the calorie calculation
    calories = calculate_calories(                         #to calculate the calories burned using the player's weight, MET value, and activity duration
        weight,
        MET,
        duration
    )
    calorie_data["total_calories"] += calories      #the newly calculated calories are added to the previous total
    return calorie_data["total_calories"]           #to display the value in the window

#To create a separate window that displays the total calories burned
def create_calorie_window():
    root = tk.Tk()
    root.title("Calorie Tracker")
    root.geometry("350x200")        #window size
    root.resizable(False, False)    #prevents users from resizing the window

    #creating the title
    title = tk.Label(   
        root,
        text="CALORIES BURNED",
        font=("Comic Sans MS", 16, "bold"),
        fg="orange"
    )
    title.pack(pady=20)

    #create the label to display the total calories burned
    calorie_label = tk.Label(  
        root,
        text="0.00 kcal",
        font=("Comic Sans MS", 24, "bold"),
        fg="green"
    )
    calorie_label.pack(pady=10)

    #displays an additional message to encourage the player
    info_label = tk.Label(
        root,
        text="Keep moving!",
        font=("Comic Sans MS", 11),
        fg="blue"
    )
    info_label.pack()

    # when the user clicks the X button, it hide window instead of destroying it
    root.protocol("WM_DELETE_WINDOW", root.withdraw)
    return root, calorie_label

#To update the calorie value displayed in the Calorie Tracker window
def update_calorie_display(root, calorie_label, total_calories):
    calorie_label.config(                   #changes the appearance or content of the label
        text=f"{total_calories:.2f} kcal"   #formats the calorie value to two decimal places
    )
    #These commands help refresh the Tkinter window
    root.update_idletasks()
    root.update()

if __name__ == "__main__":
    main()