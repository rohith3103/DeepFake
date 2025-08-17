import torch
import torch.nn as nn

def get_audio_model():
    class AudioCNN(nn.Module):
        def __init__(self):
            super(AudioCNN, self).__init__()
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            # For (1,64,200) => after 2 pools => shape is (64,16,50)=51200
            self.fc1 = nn.Linear(64* (64//4)* (200//4), 128)
            self.fc2 = nn.Linear(128, 1)

        def forward(self, x):
            x = self.pool(torch.relu(self.conv1(x)))
            x = self.pool(torch.relu(self.conv2(x)))
            x = x.view(x.size(0), -1)
            x = torch.relu(self.fc1(x))
            return self.fc2(x)
    return AudioCNN()
