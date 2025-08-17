import os
import torch
import torchaudio
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB
import numpy as np
from tqdm import tqdm

# Set device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define Constants
N_MELS = 64  # Reduce to avoid "mel filterbank" warnings
N_FREQS = 400  # Increase frequency range to avoid zero mel values
FIXED_TIME_FRAMES = 200  # Ensure all spectrograms have the same time frame size

# Define audio dataset
class AudioDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.audio_files = []
        self.labels = []
        self.transform = transform

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print(f"Folder not found: {folder_path}")
                continue
            for filename in os.listdir(folder_path):
                if filename.endswith(".wav"):
                    self.audio_files.append(os.path.join(folder_path, filename))
                    self.labels.append(label)

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        label = self.labels[idx]

        try:
            # Load audio using torchaudio
            waveform, sample_rate = torchaudio.load(audio_path)

            # Convert to Mel Spectrogram
            mel_spectrogram = MelSpectrogram(sample_rate=sample_rate, n_mels=N_MELS, n_fft=N_FREQS)(waveform)
            mel_spectrogram = AmplitudeToDB()(mel_spectrogram)

            # Ensure all spectrograms have a fixed size
            mel_spectrogram = self.pad_spectrogram(mel_spectrogram)

            if self.transform:
                mel_spectrogram = self.transform(mel_spectrogram)

            return mel_spectrogram, label

        except Exception as e:
            print(f"Error processing audio {audio_path}: {e}")
            return torch.zeros(1, N_MELS, FIXED_TIME_FRAMES), label  # Return dummy tensor if error occurs

    def pad_spectrogram(self, spectrogram):
        """Pads or truncates the spectrogram to have a fixed time frame size."""
        _, _, time_frames = spectrogram.shape  # (1, n_mels, time_frames)
        if time_frames < FIXED_TIME_FRAMES:
            pad = torch.zeros(1, N_MELS, FIXED_TIME_FRAMES - time_frames)
            spectrogram = torch.cat([spectrogram, pad], dim=2)
        else:
            spectrogram = spectrogram[:, :, :FIXED_TIME_FRAMES]  # Truncate if too long
        return spectrogram

# Define model (CNN for spectrograms)
class AudioCNN(nn.Module):
    def __init__(self):
        super(AudioCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * (N_MELS // 4) * (FIXED_TIME_FRAMES // 4), 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x))

# Load datasets
train_dataset = AudioDataset(root_dir="data/audios/train")
val_dataset = AudioDataset(root_dir="data/audios/val")

print("Train dataset length:", len(train_dataset))
print("Validation dataset length:", len(val_dataset))

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)

# Initialize model, loss, optimizer
model = AudioCNN().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training function
def train():
    for epoch in range(10):
        model.train()
        running_loss = 0.0
        for spectrograms, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/10"):
            spectrograms, labels = spectrograms.to(device), labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {running_loss / len(train_loader):.4f}")

        # Save model checkpoint
        torch.save(model.state_dict(), "models/audio_model.pth")

if __name__ == "__main__":
    train()
