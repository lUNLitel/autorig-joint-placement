import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Hide main Tkinter window
Tk().withdraw()  

# Open file dialog
file_path = askopenfilename(
    title="Select NPZ file",
    filetypes=[("NumPy files", "*.npz")]
)

if not file_path:
    print("No file selected. Exiting.")
    exit()

# Load NPZ file
data = np.load(file_path, allow_pickle=True)
points = data.get('points')
if points is None:
    print("No point cloud data found in NPZ. Exiting.")
    exit()

# Extract joint data safely
joints_sets = []
joint_labels = []

if 'predicted_joints' in data:
    joints_sets.append(data['predicted_joints'])
    joint_labels.append('Predicted Joints')

if 'joint_positions_normalized' in data:
    joints_sets.append(data['joint_positions_normalized'])
    joint_labels.append('Normalized Joints')

# Use joint order if available
joint_names = data.get('joint_order', None)

x, y, z = points[:,0], points[:,1], points[:,2]

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot point cloud
ax.scatter(x, y, z, s=1, c='blue', alpha=0.5, label='Points')

# Plot all available joint sets
colors = ['red', 'orange', 'green', 'purple']  # add more if needed
markers = ['o', 's', '^', 'x']

for idx, joints in enumerate(joints_sets):
    jx, jy, jz = joints[:,0], joints[:,1], joints[:,2]
    ax.scatter(jx, jy, jz, s=50, c=colors[idx % len(colors)], 
               marker=markers[idx % len(markers)], label=joint_labels[idx])
    
    # Label joints if names are available
    if joint_names is not None and len(joint_names) == len(joints):
        for i, name in enumerate(joint_names):
            ax.text(jx[i], jy[i], jz[i], name, color=colors[idx % len(colors)], fontsize=8)

# Add legend
ax.legend()

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

# Compute axis ranges for equal aspect
max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
mid_x = (x.max()+x.min()) * 0.5
mid_y = (y.max()+y.min()) * 0.5
mid_z = (z.max()+z.min()) * 0.5

ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, mid_y + max_range)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

plt.show()
