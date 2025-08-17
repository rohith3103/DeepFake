import os
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import cv2
import numpy as np
from PIL import Image

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Video Dataset Class
# ---------------------------
class VideoDataset(Dataset):
    def __init__(self, root_dir, num_frames=20, transform=None):
        self.videos = []
        self.labels = []
        self.num_frames = num_frames
        self.transform = transform
        # Directory structure: root_dir/real and root_dir/fake
        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print(f"Folder not found: {folder_path}")
                continue
            for filename in os.listdir(folder_path):
                if filename.lower().endswith(".mp4"):
                    self.videos.append(os.path.join(folder_path, filename))
                    self.labels.append(label)
                    
    def __len__(self):
        return len(self.videos)
    
    def __getitem__(self, idx):
        video_path = self.videos[idx]
        label = self.labels[idx]
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > self.num_frames:
            start_frame = random.randint(0, total_frames - self.num_frames)
        else:
            start_frame = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        while len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB and then to PIL Image
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            if self.transform:
                image = self.transform(image)
            frames.append(image)
        cap.release()
        if len(frames) < self.num_frames:
            # Pad by repeating the last frame if not enough frames
            while len(frames) < self.num_frames:
                frames.append(frames[-1])
        return torch.stack(frames), label

# ---------------------------
# Video Model Definition
# ---------------------------
# This model uses a pretrained ResNeXt50_32x4d as a CNN backbone plus an LSTM and a final FC layer.
class VideoModel(nn.Module):
    def __init__(self, cnn, lstm_hidden=512, lstm_layers=1, dropout=0.0):
        super(VideoModel, self).__init__()
        self.cnn = cnn  # CNN backbone that outputs feature vectors
        self.lstm = nn.LSTM(input_size=2048, hidden_size=lstm_hidden, num_layers=lstm_layers, 
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(lstm_hidden, 1)
        
    def forward(self, x):
        # x shape: (batch, T, C, H, W)
        batch_size, T, C, H, W = x.size()
        x = x.view(batch_size * T, C, H, W)
        features = self.cnn(x)  # Expected shape: (batch*T, 2048)
        features = features.view(batch_size, T, -1)
        lstm_out, _ = self.lstm(features)
        final_feature = lstm_out[:, -1, :]  # Use the output of the last time-step
        output = self.fc(final_feature)
        return output

# ---------------------------
# Prepare Pretrained CNN Backbone
# ---------------------------
cnn = models.resnext50_32x4d(pretrained=True)
# Freeze all layers initially
for param in cnn.parameters():
    param.requires_grad = False
# Unfreeze only the last block (layer4) for fine-tuning
for name, param in cnn.named_parameters():
    if "layer4" in name:
        param.requires_grad = True
# Remove the fully connected layer so the CNN outputs feature vectors
cnn.fc = nn.Identity()

# ---------------------------
# Create the VideoModel instance
# ---------------------------
model = VideoModel(cnn).to(device)

# ---------------------------
# Data Preparation
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
train_dataset = VideoDataset(root_dir="data/videos/train", num_frames=20, transform=transform)
val_dataset = VideoDataset(root_dir="data/videos/val", num_frames=20, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)

# ---------------------------
# Loss and Optimizer
# ---------------------------
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)

# ---------------------------
# Load Checkpoint for Fine-Tuning (if available)
# ---------------------------
# We use the file "deepfake_model_video_quick.pth" as the checkpoint.
checkpoint_path = "models/deepfake_model_video_quick.pth"
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # Expecting checkpoint to be a dict with keys: "model_state_dict", "optimizer_state_dict", "epoch"
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Loaded checkpoint from {checkpoint_path}. Starting from epoch {start_epoch}.")
    else:
        start_epoch = 0
        print("Checkpoint file exists but is not in the expected format; starting from scratch.")
else:
    start_epoch = 0
    print("No checkpoint found; starting fine-tuning from scratch.")

num_epochs = 3  # Number of fine-tuning epochs

# ---------------------------
# Training Loop (Fine-Tuning)
# ---------------------------
def train():
    best_val_loss = float('inf')
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")
        for videos, labels in pbar:
            videos = videos.to(device)
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * videos.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        train_loss = running_loss / len(train_dataset)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for videos, labels in tqdm(val_loader, desc="Validation", unit="batch"):
                videos = videos.to(device)
                labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
                outputs = model(videos)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * videos.size(0)
                preds = torch.sigmoid(outputs) > 0.5
                correct += (preds.float() == labels).sum().item()
        val_loss /= len(val_dataset)
        val_acc = correct / len(val_dataset) * 100
        print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}, Val Accuracy = {val_acc:.2f}%")
        
        # Save checkpoint after each epoch
        os.makedirs("models", exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss
        }, "models/deepfake_model_video_20_finetune.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/deepfake_model_video_20_best_finetune.pt")
            print("Saved best fine-tuned video model.")
    print("Fine-tuning complete.")

if __name__ == "__main__":
    train()
