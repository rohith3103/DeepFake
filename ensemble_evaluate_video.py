import os
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

# Set device: GPU if available, else CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#############################
# Video Model and Loading
#############################
import torchvision.models as models

def get_video_model(num_frames):
    cnn = models.resnext50_32x4d(pretrained=True)
    num_features = cnn.fc.in_features
    cnn.fc = nn.Identity()
    
    class VideoDeepfakeModel(nn.Module):
        def __init__(self, cnn, lstm_hidden=2048, lstm_layers=1, dropout=0):
            super(VideoDeepfakeModel, self).__init__()
            self.cnn = cnn
            self.lstm = nn.LSTM(input_size=num_features, hidden_size=lstm_hidden, num_layers=lstm_layers, batch_first=True, dropout=dropout)
            self.fc = nn.Linear(lstm_hidden, 1)
        def forward(self, x):
            batch_size, T, C, H, W = x.shape
            x = x.view(batch_size * T, C, H, W)
            features = self.cnn(x)
            features = features.view(batch_size, T, -1)
            lstm_out, _ = self.lstm(features)
            final_feature = lstm_out[:, -1, :]
            return self.fc(final_feature)
    return VideoDeepfakeModel(cnn).to(device)

def load_model(model_type, num_frames):
    model = get_video_model(num_frames)
    model_files = {
        "10": "models/deepfake_model_video_10.pt",
        "20": "models/deepfake_model_video_20.pt",
        "40": "models/deepfake_model_video_40.pt"
    }
    if model_type not in model_files:
        raise ValueError("Invalid model_type. Choose from '10', '20', or '40'.")
    model_file = model_files[model_type]
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")
    checkpoint = torch.load(model_file, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

#############################
# Video Frame Sampling Utility
#############################
def sample_video_frames(video_path, num_frames):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # If video has fewer frames, sample all and later replicate the last frame.
    if total_frames >= num_frames:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    else:
        indices = list(range(total_frames)) + [total_frames - 1] * (num_frames - total_frames)
    frames = []
    current_frame = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if current_frame in indices:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        current_frame += 1
    cap.release()
    if len(frames) == 0:
        raise ValueError(f"No frames extracted from video: {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames

#############################
# Transformation for Frames
#############################
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def frames_to_tensor(frames):
    from PIL import Image
    imgs = [transform(Image.fromarray(f)) for f in frames]
    return torch.stack(imgs)  # Shape: (num_frames, C, H, W)

#############################
# Ensemble Inference for a Single Video
#############################
def process_video_ensemble(video_path):
    # Sample frames for each model type
    frames10 = sample_video_frames(video_path, 10)
    frames20 = sample_video_frames(video_path, 20)
    frames40 = sample_video_frames(video_path, 40)
    
    tensor10 = frames_to_tensor(frames10).unsqueeze(0).to(device)  # (1, 10, C, H, W)
    tensor20 = frames_to_tensor(frames20).unsqueeze(0).to(device)
    tensor40 = frames_to_tensor(frames40).unsqueeze(0).to(device)
    
    # Load models
    model10 = load_model("10", 10)
    model20 = load_model("20", 20)
    model40 = load_model("40", 40)
    
    with torch.no_grad():
        out10 = torch.sigmoid(model10(tensor10)).item()
        out20 = torch.sigmoid(model20(tensor20)).item()
        out40 = torch.sigmoid(model40(tensor40)).item()
    
    ensemble_output = (out10 + out20 + out40) / 3.0
    result = "Fake" if ensemble_output > 0.5 else "Real"
    return result, ensemble_output, (out10, out20, out40)

#############################
# Evaluation Over Entire Validation Set
#############################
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
    os.makedirs("results", exist_ok=True)
    with open("results/video_evaluation.txt", "w") as f:
        f.write(f"Validation Loss: {avg_loss:.4f}\n")
        f.write(f"Validation Accuracy: {acc:.2f}%\n")
    cm = confusion_matrix(np.array(all_labels), np.array(binary_preds))
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Video Confusion Matrix")
    plt.savefig("results/video_confusion_matrix.png", bbox_inches="tight")
    plt.close()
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

#############################
# Main Execution
#############################
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, help="Path to a single video file for ensemble evaluation")
    parser.add_argument("--eval_dataset", type=str, help="Path to validation video dataset root", default=None)
    parser.add_argument("--num_frames", type=int, default=10, help="Number of frames for evaluation (for single video)")
    args = parser.parse_args()

    if args.video:
        # Single video ensemble evaluation
        result, ensemble_output, individual_outputs = process_video_ensemble(args.video)
        print(f"Ensemble Prediction: {ensemble_output:.4f} -> {result}")
        print(f"Individual Predictions: 10-frame: {individual_outputs[0]:.4f}, 20-frame: {individual_outputs[1]:.4f}, 40-frame: {individual_outputs[2]:.4f}")
    elif args.eval_dataset:
        # Evaluate on the entire dataset
        # Here we use the 20-frame model as an example (you can change as needed)
        model = load_model("20", args.num_frames)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        # Assume the dataset folder structure: data/videos/val/real and fake
        class VideoDataset(Dataset):
            def __init__(self, root_dir, num_frames, transform=None):
                self.videos = []
                self.labels = []
                self.num_frames = num_frames
                self.transform = transform
                for label, folder in enumerate(["real", "fake"]):
                    folder_path = os.path.join(root_dir, folder)
                    if not os.path.exists(folder_path):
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
                frames = sample_video_frames(video_path, self.num_frames)
                if self.transform:
                    from PIL import Image
                    frames = [self.transform(Image.fromarray(f)) for f in frames]
                video_tensor = torch.stack(frames)
                return video_tensor, label
        val_dataset = VideoDataset(root_dir=args.eval_dataset, num_frames=args.num_frames, transform=transform)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)
        evaluate_video(model, val_loader)
    else:
        print("Please provide either a --video file path for single video evaluation or --eval_dataset for dataset evaluation.")
