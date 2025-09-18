from pathlib import Path
import numpy as np

# from colormath.color_objects import sRGBColor, LabColor
# from colormath.color_conversions import convert_color

# # Reference color.
# redRGB = sRGBColor(255,0,0)
# redLAB = convert_color(redRGB,LabColor)
# # Color to be compared to the reference.
# greenRGB = sRGBColor(0,255,0)
# greenLAB = convert_color(greenRGB,LabColor)# This is your delta E value as a float.


num_conditions = 3
num_trials = 1000
buffer_trials = 3 # number of trials that model can fail to decide
max_time = 800

HOME_DATA_PATH = r"C:\Users\sully\OneDrive\Desktop\PhD Research\kurtzer-split-task-model\data\data_df.pkl"
WORK_DATA_PATH = r"C:\Users\sully\OneDrive\Desktop\PhD Research\kurtzer-split-task-model\data\data_df.pkl"

