import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================================================
# ---------------------- Dataset -----------------------------
# ============================================================
class PointCloudJointsDataset(Dataset):
    def __init__(self, folder_path):
        self.files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npz')]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        points = data['points'].astype(np.float32)      # [N, 3]
        joints = data['joint_positions_normalized'].astype(np.float32)  # [M, 3]

        # Ensure fixed number of points (e.g. 2048)
        N = points.shape[0]
        target_N = 2048
        if N >= target_N:
            choice = np.random.choice(N, target_N, replace=False)
        else:
            choice = np.random.choice(N, target_N, replace=True)
        points = points[choice, :]

        return torch.from_numpy(points), torch.from_numpy(joints)


# ============================================================
# ---------------------- Model -------------------------------
# ============================================================
class PointNetRegressor(nn.Module):
    def __init__(self, num_joints):
        super(PointNetRegressor, self).__init__()
        self.num_joints = num_joints
        self.fc1 = nn.Linear(3, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 1024)
        self.fc4 = nn.Linear(1024, 512)
        self.fc5 = nn.Linear(512, 256)
        self.fc6 = nn.Linear(256, num_joints * 3)

    def forward(self, x):
        # x shape: [B, N, 3]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.max(x, 1)[0]  # global max pooling → [B, 1024]
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = self.fc6(x)
        return x.view(-1, self.num_joints, 3)  # [B, M, 3]


# ============================================================
# ---------------------- Training ----------------------------
# ============================================================
def train_model(folder_path, num_epochs=50, batch_size=8, lr=1e-3):
    # Prepare dataset
    dataset = PointCloudJointsDataset(folder_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Get number of joints from first file
    sample = np.load(dataset.files[0])
    num_joints = sample['joint_positions_normalized'].shape[0]

    # Model
    model = PointNetRegressor(num_joints=num_joints)
    if torch.cuda.is_available():
        model = model.cuda()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Train
    for epoch in range(num_epochs):
        total_loss = 0.0
        for points, joints in dataloader:
            if torch.cuda.is_available():
                points, joints = points.cuda(), joints.cuda()

            pred = model(points)
            loss = criterion(pred, joints)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(dataloader):.6f}")

    return model, num_joints


# ============================================================
# ---------------------- Prediction --------------------------
# ============================================================
def predict(model, npz_file, num_joints):
    data = np.load(npz_file)
    points = data['points'].astype(np.float32)
    N = points.shape[0]
    target_N = 2048
    if N >= target_N:
        choice = np.random.choice(N, target_N, replace=False)
    else:
        choice = np.random.choice(N, target_N, replace=True)
    points = points[choice, :]

    points = torch.from_numpy(points).unsqueeze(0)  # [1, N, 3]
    if torch.cuda.is_available():
        points = points.cuda()

    with torch.no_grad():
        pred_joints = model(points).cpu().numpy()
    return pred_joints[0]


# ============================================================
# ---------------------- Main Script -------------------------
# ============================================================
def main():
    MODE = "predict"   # change to "predict" when you only want to use the trained model

    TRAIN_FOLDER = "data/train"
    print("Please input the path of the npz file you need. The availables ones are: ")
    for d in os.listdir("data/test"):
        print("data\\test\\" + str(d))

    TEST_FILE   = input("Input the path here: ") # "data/test/Whiteclown N Hallin_pointcloud.npz"

    if MODE == "train":
        # Train a new model
        model, num_joints = train_model(TRAIN_FOLDER, num_epochs=50, batch_size=8, lr=1e-3)
        
        # Create model directory if it doesn't exist
        model_dir = "model"
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model to the specified directory
        model_path = os.path.join(model_dir, "joint_model.pth")
        torch.save(model.state_dict(), model_path)
        print(f"✅ Model trained and saved as {model_path}")

    elif MODE == "predict":
        # Load existing model for inference
        sample = np.load(os.path.join(TRAIN_FOLDER, os.listdir(TRAIN_FOLDER)[0]))
        num_joints = sample['joint_positions_normalized'].shape[0]

        model = PointNetRegressor(num_joints=num_joints)
        if torch.cuda.is_available():
            model = model.cuda()
        
        # Load model from the specified directory
        model_dir = "model"
        model_path = os.path.join(model_dir, "joint_model.pth")
        model.load_state_dict(torch.load(model_path)) 

        pred = predict(model, TEST_FILE, num_joints)
        print("🔹 Predicted joints:\n", pred)
        
        # Save predictions to file
        output_file = "predicted_joints.txt"
        np.savetxt(output_file, pred, fmt='%.6f', delimiter=',', 
                   header=f'Joint positions (X,Y,Z) for {num_joints} joints', 
                   comments='')
        print(f"💾 Predictions saved to: {output_file}")


if __name__ == "__main__":
    main()