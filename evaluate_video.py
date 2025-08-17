import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score
import argparse

# Set device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Video Dataset Definition
# ---------------------------
class VideoDataset(Dataset):
    def __init__(self, root_dir, num_frames, transform=None):
        self.videos = []
        self.labels = []
        self.num_frames = num_frames
        self.transform = transform
        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print(f"Folder not found: {folder_path}")
                continue
            for filename in os.listdir(folder_path):
                if filename.lower().endswith((".mp4", ".avi", ".mov")):
                    self.videos.append(os.path.join(folder_path, filename))
                    self.labels.append(label)

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video_path = self.videos[idx]
        label = self.labels[idx]
        frames = []
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Sample frames uniformly if there are enough frames; otherwise, replicate last frame.
        if total_frames >= self.num_frames:
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        else:
            indices = list(range(total_frames)) + [total_frames - 1] * (self.num_frames - total_frames)
        current_frame = 0
        frame_list = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if current_frame in indices:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_list.append(frame)
            current_frame += 1
        cap.release()
        # Replicate last frame if needed
        while len(frame_list) < self.num_frames:
            frame_list.append(frame_list[-1])
        # Convert to PIL Images
        from PIL import Image
        images = [Image.fromarray(f) for f in frame_list]
        if self.transform:
            images = [self.transform(img) for img in images]
        video_tensor = torch.stack(images)  # shape: (num_frames, C, H, W)
        return video_tensor, label

# ---------------------------
# Video Model Definition
# ---------------------------
import torchvision.models as models
def get_video_model(num_frames):
    # Load base CNN from ResNeXt50_32x4d with pretrained weights
    cnn = models.resnext50_32x4d(pretrained=True)
    num_features = cnn.fc.in_features
    cnn.fc = nn.Identity()  # Remove final fully-connected layer

    # Define a VideoDeepfakeModel combining CNN + LSTM + FC.
    # IMPORTANT: We set lstm_hidden to 2048 (instead of 512) to match your checkpoint.
    class VideoDeepfakeModel(nn.Module):
        def __init__(self, cnn, lstm_hidden=2048, lstm_layers=1, dropout=0):
            super(VideoDeepfakeModel, self).__init__()
            self.cnn = cnn
            self.lstm = nn.LSTM(input_size=num_features, hidden_size=lstm_hidden, num_layers=lstm_layers, batch_first=True, dropout=dropout)
            self.fc = nn.Linear(lstm_hidden, 1)
        def forward(self, x):
            # x: (batch, num_frames, C, H, W)
            batch_size, T, C, H, W = x.shape
            x = x.view(batch_size * T, C, H, W)
            features = self.cnn(x)  # shape: (batch*T, num_features)
            features = features.view(batch_size, T, -1)
            lstm_out, _ = self.lstm(features)
            final_feature = lstm_out[:, -1, :]  # Use the output at the last time step
            return self.fc(final_feature)
    return VideoDeepfakeModel(cnn).to(device)

# ---------------------------
# Evaluation Function
# ---------------------------
def evaluate_video(model, val_loader):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for videos, labels in tqdm(val_loader, desc="Evaluating Video", unit="batch"):
            videos = videos.to(device)
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            outputs = model(videos)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * videos.size(0)
            preds = torch.sigmoid(outputs)
            all_labels.extend(labels.cpu().numpy().flatten())
            all_preds.extend(preds.cpu().numpy().flatten())
            total_samples += videos.size(0)

    avg_loss = total_loss / total_samples
    binary_preds = [1 if p > 0.5 else 0 for p in all_preds]
    acc = accuracy_score(all_labels, binary_preds) * 100
    print(f"Validation Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {acc:.2f}%")

    # Save evaluation results
    os.makedirs("results", exist_ok=True)
    with open("results/video_evaluation.txt", "w") as f:
        f.write(f"Validation Loss: {avg_loss:.4f}\n")
        f.write(f"Validation Accuracy: {acc:.2f}%\n")

    # Confusion Matrix
    cm = confusion_matrix(np.array(all_labels), np.array(binary_preds))
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Video Confusion Matrix")
    plt.savefig("results/video_confusion_matrix.png", bbox_inches="tight")
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(np.array(all_labels), np.array(all_preds))
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Video ROC Curve")
    plt.legend(loc="lower right")
    plt.savefig("results/video_roc_curve.png", bbox_inches="tight")
    plt.close()
    print("Video evaluation results saved in the results/ folder.")

# ---------------------------
# Main Execution
# ---------------------------
if __name__ == "__main__":
    import argparse
    from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_frames", type=int, default=10, help="Number of frames per video")
    parser.add_argument("--model_type", type=str, default="10", help="Choose model type: '10', '20', or '40'")
    args = parser.parse_args()

    # Map model_type to file names
    model_files = {
        "10": "models/deepfake_model_video_10.pt",
        "20": "models/deepfake_model_video_20.pt",
        "40": "models/deepfake_model_video_40.pt"
    }
    if args.model_type not in model_files:
        raise ValueError("Invalid model_type. Choose from '10', '20', or '40'.")
    model_file = model_files[args.model_type]
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")

    # Get the video model with updated LSTM hidden size (2048)
    model = get_video_model(args.num_frames)
    checkpoint = torch.load(model_file, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Define transform for video frames
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Create validation dataset and loader
    val_dataset = VideoDataset(root_dir="data/videos/val", num_frames=args.num_frames, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)

    evaluate_video(model, val_loader)
