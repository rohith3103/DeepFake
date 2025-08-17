import os
import torch
import torchaudio
import torchaudio.transforms as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Set device: use GPU if available, else CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants for audio processing
N_MELS = 64            # Number of mel bands
FIXED_TIME_FRAMES = 200  # Desired fixed time dimension (pad/truncate to this)
N_FFT = 400            # FFT window size

# Define the AudioDataset class
class AudioDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.audio_files = []
        self.labels = []
        self.transform = transform
        # Expected directory structure: root_dir/real/ and root_dir/fake/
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
            # Return a dummy tensor if an error occurs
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

# Define the AudioCNN model architecture (should match your training configuration)
class AudioCNN(nn.Module):
    def __init__(self):
        super(AudioCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # After two poolings: height = N_MELS/4, width = FIXED_TIME_FRAMES/4
        self.fc1 = nn.Linear(64 * (N_MELS // 4) * (FIXED_TIME_FRAMES // 4), 128)
        self.fc2 = nn.Linear(128, 1)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# Create training and validation datasets and dataloaders
train_dataset = AudioDataset(root_dir="data/audios/train")
val_dataset   = AudioDataset(root_dir="data/audios/val")
train_loader  = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
val_loader    = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)

# Initialize model, loss function, and optimizer
model = AudioCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 10

# Training loop with validation
def train_model():
    best_val_loss = float('inf')
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_batches = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} Training", unit="batch")
        for mel_spec, labels in train_batches:
            mel_spec = mel_spec.to(device)
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(mel_spec)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * mel_spec.size(0)
            train_batches.set_postfix(loss=f"{loss.item():.4f}")
        
        avg_train_loss = running_loss / len(train_dataset)
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_batches = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} Validation", unit="batch")
            for mel_spec, labels in val_batches:
                mel_spec = mel_spec.to(device)
                labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
                outputs = model(mel_spec)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * mel_spec.size(0)
            avg_val_loss = val_loss / len(val_dataset)
        print(f"Epoch {epoch+1}: Validation Loss = {avg_val_loss:.4f}")
        
        # Save checkpoint if validation loss improves
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/deepfake_model_audio.pth")
            print("Saved best audio model checkpoint.")
            
if __name__ == "__main__":
    train_model()
