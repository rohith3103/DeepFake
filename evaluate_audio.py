import os
import torch
import torchaudio
import torchaudio.transforms as T
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

# Set device: GPU if available, else CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants for audio processing
N_MELS = 64             # Number of mel bands
FIXED_TIME_FRAMES = 200 # Desired fixed time frames (pad/truncate accordingly)
N_FFT = 400             # FFT window size

# Define the AudioDataset class
class AudioDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.audio_files = []
        self.labels = []
        self.transform = transform
        # Expecting two subdirectories: "real" and "fake"
        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print(f"Folder not found: {folder_path}")
                continue
            for filename in os.listdir(folder_path):
                if filename.lower().endswith(".wav"):
                    self.audio_files.append(os.path.join(folder_path, filename))
                    self.labels.append(label)
                    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        label = self.labels[idx]
        try:
            waveform, sample_rate = torchaudio.load(audio_path)
            # If stereo, convert to mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            # Create Mel Spectrogram
            mel_spec = T.MelSpectrogram(sample_rate=sample_rate, n_mels=N_MELS, n_fft=N_FFT)(waveform)
            mel_spec = T.AmplitudeToDB()(mel_spec)
            mel_spec = self.pad_spectrogram(mel_spec)
            if self.transform:
                mel_spec = self.transform(mel_spec)
            return mel_spec, label
        except Exception as e:
            print(f"Error processing audio {audio_path}: {e}")
            return torch.zeros(1, N_MELS, FIXED_TIME_FRAMES), label

    def pad_spectrogram(self, spec):
        # spec shape: (1, n_mels, time_frames)
        _, n_mels, time_frames = spec.shape
        if time_frames < FIXED_TIME_FRAMES:
            pad = torch.zeros(1, n_mels, FIXED_TIME_FRAMES - time_frames)
            spec = torch.cat([spec, pad], dim=2)
        elif time_frames > FIXED_TIME_FRAMES:
            spec = spec[:, :, :FIXED_TIME_FRAMES]
        return spec

# Define the AudioCNN model (should match your training configuration)
class AudioCNN(nn.Module):
    def __init__(self):
        super(AudioCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # After two pooling layers, dimensions: (N_MELS//4, FIXED_TIME_FRAMES//4)
        self.fc1 = nn.Linear(64 * (N_MELS // 4) * (FIXED_TIME_FRAMES // 4), 128)
        self.fc2 = nn.Linear(128, 1)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# Function to load the saved audio model
def load_audio_model(model_path="models/deepfake_model_audio.pth"):
    model = AudioCNN().to(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    # If checkpoint is a dict with "model_state_dict", use it; otherwise, use checkpoint directly.
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model_dict = model.state_dict()
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
    model.load_state_dict(filtered_state_dict, strict=False)
    model.eval()
    return model

def evaluate():
    # Create validation DataLoader
    val_dataset = AudioDataset(root_dir="data/audios/val")
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    model = load_audio_model()
    criterion = nn.BCEWithLogitsLoss()

    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_samples = 0

    model.eval()
    with torch.no_grad():
        for mel_spec, labels in tqdm(val_loader, desc="Evaluating Audio", unit="batch"):
            mel_spec = mel_spec.to(device)
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            outputs = model(mel_spec)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * mel_spec.size(0)
            preds = torch.sigmoid(outputs)
            all_labels.extend(labels.cpu().numpy().flatten())
            all_preds.extend(preds.cpu().numpy().flatten())
            total_samples += mel_spec.size(0)

    avg_loss = total_loss / total_samples
    binary_preds = [1 if p > 0.5 else 0 for p in all_preds]
    accuracy = accuracy_score(all_labels, binary_preds) * 100

    print(f"Validation Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")

    # Create a results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    
    # Save evaluation metrics to a text file
    with open("results/audio_evaluation.txt", "w") as f:
        f.write(f"Validation Loss: {avg_loss:.4f}\n")
        f.write(f"Validation Accuracy: {accuracy:.2f}%\n")

    # Generate and save the confusion matrix
    cm = confusion_matrix(np.array(all_labels), np.array(binary_preds))
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Audio Confusion Matrix")
    plt.savefig("results/audio_confusion_matrix.png", bbox_inches="tight")
    plt.close()

    # Generate and save the ROC curve
    fpr, tpr, thresholds = roc_curve(np.array(all_labels), np.array(all_preds))
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Audio ROC Curve")
    plt.legend(loc="lower right")
    plt.savefig("results/audio_roc_curve.png", bbox_inches="tight")
    plt.close()

    print("Audio evaluation results saved in the results/ folder.")

if __name__ == "__main__":
    evaluate()
