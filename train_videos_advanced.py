import os
import cv2
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
from tqdm import tqdm
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
try:
    from torchvision.models import resnext50_32x4d, ResNeXt50_32x4d_Weights
    weight_enum = ResNeXt50_32x4d_Weights.IMAGENET1K_V1
except ImportError:
    from torchvision.models import resnext50_32x4d
    weight_enum = None

class VideoDataset(Dataset):
    def __init__(self, root_dir, num_frames=150):
        self.videos = []
        self.labels = []
        self.num_frames = num_frames
        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print("Folder not found:", folder_path)
                continue
            for filename in os.listdir(folder_path):
                self.videos.append(os.path.join(folder_path, filename))
                self.labels.append(label)
    def __len__(self):
        return len(self.videos)
    def __getitem__(self, idx):
        video_path = self.videos[idx]
        label = self.labels[idx]
        start_time = time.time()
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise Exception("Cannot open video")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < 1:
                raise Exception("Video has no frames")
            if total_frames >= self.num_frames:
                indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
            else:
                indices = list(range(total_frames))
            frames = []
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if not ret:
                    continue
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                grad = cv2.Laplacian(frame, cv2.CV_64F)
                grad = np.uint8(np.absolute(grad))
                grad = cv2.cvtColor(grad, cv2.COLOR_BGR2GRAY)
                grad = np.expand_dims(grad, axis=2)
                frame_4ch = np.concatenate([frame, grad], axis=2)
                frames.append(frame_4ch)
            cap.release()
            if len(frames) == 0:
                raise Exception("No frames extracted")
            if len(frames) < self.num_frames:
                last_frame = frames[-1]
                while len(frames) < self.num_frames:
                    frames.append(last_frame)
            frames = [Image.fromarray(f) for f in frames]
            transform_img = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
            frames = [transform_img(f) for f in frames]
            frames = [self.normalize_4ch(f) for f in frames]
            elapsed = time.time() - start_time
            print(f"Processed video {video_path} in {elapsed:.2f}s")
            return torch.stack(frames), label
        except Exception as e:
            print("Error reading video", video_path, ":", e)
            return torch.zeros(self.num_frames, 4, 224, 224), label
    def normalize_4ch(self, tensor):
        orig = tensor[:3,:,:]
        grad = tensor[3:4,:,:]
        orig = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])(orig)
        grad = transforms.Normalize(mean=[0.5], std=[0.5])(grad)
        return torch.cat([orig, grad], dim=0)

train_dataset = VideoDataset(root_dir="data/videos/train", num_frames=150)
val_dataset = VideoDataset(root_dir="data/videos/val", num_frames=150)
print("Train dataset length:", len(train_dataset))
print("Validation dataset length:", len(val_dataset))
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)

def modify_conv1(model):
    conv1 = model.conv1
    weight = conv1.weight.data
    new_conv = nn.Conv2d(4, conv1.out_channels, kernel_size=conv1.kernel_size, stride=conv1.stride, padding=conv1.padding, bias=(conv1.bias is not None))
    new_conv.weight.data[:,:3,:,:] = weight
    new_conv.weight.data[:,3:,:,:] = weight.mean(dim=1, keepdim=True)
    return new_conv

if weight_enum is None:
    cnn = resnext50_32x4d(pretrained=True)
else:
    cnn = resnext50_32x4d(weights=weight_enum)
cnn.conv1 = modify_conv1(cnn)
cnn.fc = nn.Identity()

class VideoModel(nn.Module):
    def __init__(self, cnn, lstm_hidden=2048):
        super(VideoModel, self).__init__()
        self.cnn = cnn
        self.lstm = nn.LSTM(input_size=2048, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, 1)
    def forward(self, x):
        batch_size, T, C, H, W = x.size()
        x = x.view(batch_size * T, C, H, W)
        features = self.cnn(x)
        features = features.view(batch_size, T, -1)
        lstm_out, _ = self.lstm(features)
        final_feature = lstm_out[:, -1, :]
        return self.fc(final_feature)

model = VideoModel(cnn).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 10
checkpoint_interval = 50
global_batch_count = 0
start_epoch = 0
start_batch = 0
best_val_loss = float('inf')
checkpoint_path = "models/deepfake_model_videos_checkpoint.pth"
best_model_path = "models/deepfake_model_videos.pth"

if os.path.exists(checkpoint_path):
    chk = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(chk["model_state_dict"])
    optimizer.load_state_dict(chk["optimizer_state_dict"])
    start_epoch = chk.get("epoch", 0)
    start_batch = chk.get("batch_index", 0)
    best_val_loss = chk.get("best_val_loss", float('inf'))
    print(f"Resumed training from epoch {start_epoch}, batch {start_batch}, best_val_loss = {best_val_loss:.4f}")
elif os.path.exists(best_model_path):
    print("No checkpoint found, best model exists; resuming from epoch 2, batch 0.")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    start_epoch = 2
    start_batch = 0
else:
    start_epoch = 0
    start_batch = 0

def train():
    global best_val_loss, global_batch_count
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        batch_index = 0
        for videos, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch"):
            if epoch == start_epoch and batch_index < start_batch:
                batch_index += 1
                global_batch_count += 1
                continue
            videos = videos.to(device)
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * videos.size(0)
            global_batch_count += 1
            if global_batch_count % checkpoint_interval == 0:
                torch.save({"epoch": epoch, "batch_index": batch_index, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "best_val_loss": best_val_loss}, checkpoint_path)
                print(f"Checkpoint saved at epoch {epoch}, batch {batch_index}")
            batch_index += 1
        train_loss = running_loss / len(train_dataset)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for videos, labels in tqdm(val_loader, desc="Validation", unit="batch"):
                videos = videos.to(device)
                labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
                outputs = model(videos)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * videos.size(0)
        val_loss /= len(val_dataset)
        print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        torch.save({"epoch": epoch, "batch_index": batch_index, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "best_val_loss": best_val_loss}, checkpoint_path)
        print(f"Epoch {epoch+1} checkpoint saved.")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print("Saved best video model.")
    print("Video model training complete.")

if __name__ == "__main__":
    import torch.multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    train()
