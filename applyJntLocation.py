import os
import numpy as np

# Paths (adjust if needed)
project_dir = os.path.dirname(os.path.abspath(__file__))
npz_path = os.path.join(project_dir, "data", "test", "Whiteclown N Hallin_pointcloud.npz")  # <-- replace with actual npz file name
txt_path = os.path.join(project_dir, "predicted_joints.txt")

# Output folder and file
output_dir = os.path.join(project_dir, "output")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "file_with_predicted_joints.npz")

# --- Step 1: Read joint positions from txt ---
positions = []
with open(txt_path, "r") as f:
    lines = f.readlines()

    for line in lines:
        line = line.strip()
        if "," in line and not line.startswith("Joint"):  # Only process XYZ lines, skip header
            xyz = [float(val) for val in line.split(",")]
            positions.append(xyz)

predicted_joints = np.array(positions, dtype=np.float32)  # shape (22, 3)

# --- Step 2: Load original npz ---
data = np.load(npz_path, allow_pickle=True)

# --- Step 3: Add new key ---
data_dict = dict(data)
data_dict["predicted_joints"] = predicted_joints

# --- Step 4: Save as new file in output/ ---
np.savez(output_path, **data_dict)

print(f"✅ Created {output_path} with 'predicted_joints' (shape {predicted_joints.shape})")
