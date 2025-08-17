# train_videos.py
import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.models import resnext50_32x4d, ResNeXt50_32x4d_Weights
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Custom dataset for videos
class VideoDataset(Dataset):
    def __init__(self, root_dir, transform=None, num_frames=150):
        """
        Expects the directory structure:
          root_dir/real/   --> real videos
          root_dir/fake/   --> fake videos
        num_frames: Number of frames to sample per video.
        """
        self.transform = transform
        self.videos = []
        self.labels = []
        self.num_frames = num_frames
        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            for filename in os.listdir(folder_path):
                file_path = os.path.join(folder_path, filename)
                self.videos.append(file_path)
                self.labels.append(label)
                
    def __len__(self):
        return len(self.videos)
    
    def __getitem__(self, idx):
        video_path = self.videos[idx]
        label = self.labels[idx]
        frames = self.load_video_frames(video_path, self.num_frames)
        # Process each frame
        processed_frames = []
        for frame in frames:
            # Convert BGR (OpenCV) to RGB and then to PIL Image
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if self.transform:
                image = self.transform(image)
            processed_frames.append(image)
        # Stack frames to get shape (T, C, H, W)
        frames_tensor = torch.stack(processed_frames)
        return frames_tensor, label

    def load_video_frames(self, video_path, num_frames):
        cap = cv2.VideoCapture(video_path)
        frames = []
        count = 0
        while count < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            count += 1
        cap.release()
        # If fewer frames, pad by repeating the last frame
        if len(frames) < num_frames and len(frames) > 0:
            last_frame = frames[-1]
            while len(frames) < num_frames:
                frames.append(last_frame)
        return frames

# Define transforms for video frames
video_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Create datasets and loaders
train_video_dataset = VideoDataset(root_dir="data/videos/train", transform=video_transform, num_frames=150)
val_video_dataset = VideoDataset(root_dir="data/videos/val", transform=video_transform, num_frames=150)
train_video_loader = DataLoader(train_video_dataset, batch_size=4, shuffle=True, num_workers=0)
val_video_loader = DataLoader(val_video_dataset, batch_size=4, shuffle=False, num_workers=0)

# Define the Video Model: CNN backbone + LSTM
class VideoModel(nn.Module):
    def __init__(self, cnn_out_dim=2048, lstm_hidden_dim=2048, lstm_layers=1, dropout=0.4):
        super(VideoModel, self).__init__()
        # CNN Backbone: Use ResNeXt50_32x4d for feature extraction.
        weights = ResNeXt50_32x4d_Weights.IMAGENET1K_V1
        self.cnn = resnext50_32x4d(weights=weights)
        self.cnn.fc = nn.Identity()  # Remove final FC layer, output feature vector
        # LSTM for sequence processing
        self.lstm = nn.LSTM(input_size=cnn_out_dim, hidden_size=lstm_hidden_dim,
                            num_layers=lstm_layers, batch_first=True, dropout=dropout)
        # Final classification layer
        self.fc = nn.Linear(lstm_hidden_dim, 1)
        
    def forward(self, x):
        # x shape: (batch, T, C, H, W)
        batch_size, T, C, H, W = x.size()
        # Flatten frames: (batch*T, C, H, W)
        x = x.view(batch_size * T, C, H, W)
        features = self.cnn(x)  # (batch*T, cnn_out_dim)
        # Reshape to (batch, T, cnn_out_dim)
        features = features.view(batch_size, T, -1)
        # Process with LSTM
        lstm_out, _ = self.lstm(features)  # (batch, T, lstm_hidden_dim)
        # Use the last output
        final_feature = lstm_out[:, -1, :]  # (batch, lstm_hidden_dim)
        out = self.fc(final_feature)         # (batch, 1)
        return out

video_model = VideoModel().to(device)
criterion_video = nn.BCEWithLogitsLoss()
optimizer_video = optim.Adam(video_model.parameters(), lr=1e-4)
num_epochs_video = 10
best_val_loss_video = float('inf')

for epoch in range(num_epochs_video):
    video_model.train()
    running_loss = 0.0
    for videos, labels in train_video_loader:
        videos = videos.to(device)  # (batch, T, C, H, W)
        labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
        optimizer_video.zero_grad()
        outputs = video_model(videos)
        loss = criterion_video(outputs, labels)
        loss.backward()
        optimizer_video.step()
        running_loss += loss.item() * videos.size(0)
    train_loss = running_loss / len(train_video_dataset)
    
    video_model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for videos, labels in val_video_loader:
            videos = videos.to(device)
            labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            outputs = video_model(videos)
            loss = criterion_video(outputs, labels)
            val_loss += loss.item() * videos.size(0)
    val_loss /= len(val_video_dataset)
    print(f"Epoch {epoch+1}/{num_epochs_video} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
    
    if val_loss < best_val_loss_video:
        best_val_loss_video = val_loss
        os.makedirs("models", exist_ok=True)
        torch.save(video_model.state_dict(), "models/deepfake_model_videos.pth")
        print("Saved best video model.")

print("Video model training complete.")
