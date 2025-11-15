import os
import sys

# First, run fbx_to_npz.py.
print(r"Please select a folder with only 1 FBX file! Example: C:\Users\ryanw\OneDrive\05_work\02_autoRig\data\sourceData")
import fbx_to_npz
fbx_to_npz.INPUT_DIR = input("Input the PARENT FOLDER path that contains a single input FBX file: ")
if not os.path.exists(fbx_to_npz.INPUT_DIR):
    print("The input path \"" + fbx_to_npz.INPUT_DIR + "\" doesn't exist.");
    sys.exit(1)
fbx_to_npz.main()

# Run training.py to generate a predicted_joints.txt 
print("Running training...")
import training
training.main()
print("Training done!")

# Use the normalized joint locations in predicted_joints.txt + the original FBX file at fbx_to_npz.INPUT_DIR 
# to create a new TXT file with un-normalized joint positions. 
scale = fbx_to_npz.NORMALIZED_DATA_OUTPUT["scale"]
offset = fbx_to_npz.NORMALIZED_DATA_OUTPUT["offset"]

print("++++++++++++++++++++++++++++++")
print(scale)
print(offset)
print("++++++++++++++++++++++++++++++")

file = open("predicted_joints.txt")
lines = file.readlines() # skip first line (it's a header)
csv = ""
for i in range(1, len(lines)):
    line = lines[i]
    splits = line.split(',')
    normalized_pos = (float(float(splits[0]) * scale + offset[0]), float(float(splits[1]) * scale + offset[1]), float(float(splits[2]) * scale + offset[2]))
    print(normalized_pos)
    csv += str(normalized_pos[0]) + "," + str(normalized_pos[1]) + "," + str(normalized_pos[2]) + "\n"

file.close()

file = open("predicted_joints_unnormalized.csv", "w")
file.write(csv)
file.close()