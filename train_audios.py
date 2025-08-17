# train_audios.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Custom dataset for audios
class AudioDataset(Dataset):
    def __init__(self, root_dir, sr=22050, n_mels=128, duration=5, transform=None):
        """
        Expects the directory structure:
          root_dir/real/   --> real audio files
          root_dir/fake/   --> fake audio files
        Loads each audio file (up to 'duration' seconds) and converts it to a mel spectrogram.
        """
        self.transform = transform
        self.sr = sr
        self.n_mels = n_mels
        self.duration = duration
        self.audios = []
        self.labels = []
        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            for filename in os.listdir(folder_path):
                file_path = os.path.join(folder_path, filename)
                self.audios.append(file_path)
                self.labels.append(label)
                
    def __len__(self):
        return len(self.audios)
    
    def __getitem__(self, idx):
        audio_path = self.audios[idx]
        label = self.labels[idx]
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.sr, duration=self.duration)
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        # Normalize to [0, 1]
        mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
        # Convert to PIL Image (grayscale)
        mel_image = Image.fromarray(np.uint8(mel_spec_norm * 255))
        if self.transform:
            mel_image = self.transform(mel_image)
        else:
            mel_image = transforms.ToTensor()(mel_image)
        # Ensure the tensor has shape (1, H, W)
        return mel_image, label

# Define transform for audio spectrograms
audio_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Create datasets and loaders
train_audio_dataset = AudioDataset(root_dir="data/audios/train", transform=audio_transform)
val_audio_dataset = AudioDataset(root_dir="data/audios/val", transform=audio_transform)
train_audio_loader = DataLoader(train_audio_dataset, batch_size=32, shuffle=True, num_workers=0)
val_audio_loader = DataLoader(val_audio_dataset, batch_size=32, shuffle=False, num_workers=0)

# Define a simple CNN model for audio classification
class AudioCNN(nn.Module):
    def __init__(self):
        super(AudioCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 28 * 28, 128)  # Assuming input 224x224 --> 28x28 after 3 poolings
        self.fc2 = nn.Linear(128, 1)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # x shape: (batch, 1, 224, 224)
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))  # (batch, 16, 112, 112)
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))    # (batch, 32, 56, 56)
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))    # (batch, 64, 28, 28)
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

audio_model = AudioCNN().to(device)
criterion_audio = nn.BCEWithLogitsLoss()
optimizer_audio = optim.Adam(audio_model.parameters(), lr=1e-4)
num_epochs_audio = 10
best_val_loss_audio = float('inf')

for epoch in range(num_epochs_audio):
    audio_model.train()
    running_loss = 0.0
    for audios, labels in train_audio_loader:
        audios = audios.to(device)
        labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
        optimizer_audio.zero_grad()
        outputs = audio_model(audios)
        loss = criterion_audio(outputs, labels)
        loss.backward()
        optimizer_audio.step()
        running_loss += loss.item() * audios.size(0)
    train_loss = running_loss / len(train_audio_dataset)
    
    audio_model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for audios, labels in val_audio_loader:
            audios = audios.to(device)
            labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            outputs = audio_model(audios)
            loss = criterion_audio(outputs, labels)
            val_loss += loss.item() * audios.size(0)
    val_loss /= len(val_audio_dataset)
    
    print(f"Epoch {epoch+1}/{num_epochs_audio} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
    
    if val_loss < best_val_loss_audio:
        best_val_loss_audio = val_loss
        os.makedirs("models", exist_ok=True)
        torch.save(audio_model.state_dict(), "models/deepfake_model_audios.pth")
        print("Saved best audio model.")

print("Audio model training complete.")
