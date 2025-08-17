import os
import cv2
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

########################################
# Video Dataset
########################################
class VideoDataset(Dataset):
    def __init__(self, root_dir, num_frames=20, transform=None):
        """
        Expects:
            root_dir/
               real/*.mp4
               fake/*.mp4
        """
        self.videos = []
        self.labels = []
        self.num_frames = num_frames
        self.transform = transform

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print(f"Folder not found: {folder_path}")
                continue
            for fn in os.listdir(folder_path):
                if fn.endswith((".mp4", ".avi", ".mov")):
                    self.videos.append(os.path.join(folder_path, fn))
                    self.labels.append(label)

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video_path = self.videos[idx]
        label = self.labels[idx]
        frames = self._sample_frames(video_path, self.num_frames)

        # Convert frames to tensors
        frame_tensors = []
        for fr in frames:
            # BGR -> RGB
            pil_img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if self.transform:
                pil_img = self.transform(pil_img)
            frame_tensors.append(pil_img)

        # shape => (T,C,H,W)
        video_tensor = torch.stack(frame_tensors, dim=0)
        return video_tensor, label

    def _sample_frames(self, video_path, num_frames):
        cap = cv2.VideoCapture(video_path)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_f <= 0:
            cap.release()
            # Return dummy frames
            return [np.zeros((112,112,3), dtype=np.uint8)]*num_frames

        if total_f >= num_frames:
            indices = np.linspace(0, total_f-1, num_frames, dtype=int)
        else:
            # replicate last
            indices = list(range(total_f)) + [total_f-1]*(num_frames - total_f)

        frames = []
        idx_set = set(indices)
        idx_cur = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx_cur in idx_set:
                frames.append(frame)
            idx_cur += 1
        cap.release()

        # replicate last if needed
        while len(frames) < num_frames and len(frames) > 0:
            frames.append(frames[-1])
        if len(frames)==0:
            # fallback dummy
            return [np.zeros((112,112,3), dtype=np.uint8)]*num_frames
        return frames

########################################
# Model Definition
########################################
def create_video_model(freeze_cnn=True, lstm_hidden=1024):
    # Load pretrained ResNeXt
    cnn = models.resnext50_32x4d(pretrained=True)
    num_features = cnn.fc.in_features
    # remove final FC => just feature extractor
    cnn.fc = nn.Identity()

    class VideoModel(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.cnn = backbone
            self.lstm = nn.LSTM(input_size=num_features,
                                hidden_size=lstm_hidden,
                                batch_first=True)
            self.fc = nn.Linear(lstm_hidden, 1)  # single logit

        def forward(self, x):
            # x shape => (batch, T, C, H, W)
            b, T, C, H, W = x.size()
            x = x.view(b*T, C, H, W)
            feats = self.cnn(x)  # shape => (b*T, num_features)
            feats = feats.view(b, T, -1)  # (b, T, num_features)

            lstm_out, _ = self.lstm(feats)
            final_feat = lstm_out[:, -1, :]  # last time-step
            logit = self.fc(final_feat)      # single logit => P(Real) after sigmoid
            return logit

    model = VideoModel(cnn)

    if freeze_cnn:
        # Freeze the entire CNN
        for name, param in model.cnn.named_parameters():
            param.requires_grad = False

        # OPTIONAL: unfreeze layer4 if you want to fine-tune last block:
        # for name, param in model.cnn.layer4.named_parameters():
        #     param.requires_grad = True

    return model

########################################
# Train / Evaluate
########################################
def evaluate(model, loader):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for videos, labels in loader:
            videos = videos.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            out = model(videos)
            loss = criterion(out, labels)
            running_loss += loss.item() * videos.size(0)

            probs = torch.sigmoid(out)
            preds = (probs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = running_loss / len(loader.dataset)
    val_acc = correct / total
    return val_loss, val_acc

def train_quickly(model, train_loader, val_loader, epochs=2, lr=1e-4):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for videos, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            videos = videos.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            logit = model(videos)
            loss = criterion(logit, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * videos.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # validation
        val_loss, val_acc = evaluate(model, val_loader)
        print(f"Epoch {epoch+1}/{epochs} => train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc*100:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/deepfake_model_video_quick.pth")
            print("Saved best quick model so far.")

########################################
# Main
########################################
if __name__=="__main__":
    EPOCHS = 3
    BATCH_SIZE = 2
    NUM_FRAMES = 20
    LR = 1e-4

    transform_112 = transforms.Compose([
        transforms.Resize((112,112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225])
    ])

    train_dataset = VideoDataset(root_dir="data/videos/train",
                                 num_frames=NUM_FRAMES,
                                 transform=transform_112)
    val_dataset   = VideoDataset(root_dir="data/videos/val",
                                 num_frames=NUM_FRAMES,
                                 transform=transform_112)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    model = create_video_model(freeze_cnn=True, lstm_hidden=1024).to(device)

    # Attempt partial load from old model to re-use CNN weights
    old_path = "models/deepfake_model_video_20.pt"
    if os.path.exists(old_path):
        print(f"Loading old model weights from {old_path} for partial fine-tuning.")
        checkpoint = torch.load(old_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        # Remove LSTM & FC keys to avoid mismatch
        keys_to_remove = [k for k in state_dict.keys() if "lstm" in k or "fc" in k]
        for k in keys_to_remove:
            del state_dict[k]

        # Load the rest (CNN) with strict=False
        model.load_state_dict(state_dict, strict=False)

    train_quickly(model, train_loader, val_loader, epochs=EPOCHS, lr=LR)
