import torch.nn as nn
import torchvision.models as models

# Custom image model that splits the network into a stem and blocks.
class CustomImageModel(nn.Module):
    def __init__(self):
        super(CustomImageModel, self).__init__()
        # Define a stem similar to a ResNet stem.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),  # Conv layer
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        # Use a standard ResNet50 for the remaining layers.
        resnet = models.resnet50(pretrained=False)
        # Instead of using resnet.conv1 and resnet.bn1, we use our stem.
        self.block1 = resnet.layer1   # Expect keys "layer1.*" in checkpoint.
        self.block2 = resnet.layer2
        self.block3 = resnet.layer3
        self.block4 = resnet.layer4
        num_features = resnet.fc.in_features  # Should be 2048.
        self.fc = nn.Linear(num_features, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def get_image_model():
    # Return our custom image model.
    return CustomImageModel()

# Audio model – note that we ensure conv2 outputs 64 channels.
def get_audio_model():
    class AudioDeepfakeModel(nn.Module):
        def __init__(self):
            super(AudioDeepfakeModel, self).__init__()
            # Expecting input mel spectrogram of size (1, 64, 100)
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool2d(2, 2)
            # After conv1+pool: (32, 32, 50)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=(1,2), padding=1)
            # After conv2: (64, 32, 25) → flattened size = 64*32*25 = 51200.
            self.fc1 = nn.Linear(64 * 32 * 25, 128)
            self.fc2 = nn.Linear(128, 1)
            
        def forward(self, x):
            x = self.relu(self.conv1(x))
            x = self.pool(x)
            x = self.relu(self.conv2(x))
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    return AudioDeepfakeModel()

# Video model – uses a ResNet18 frame feature extractor and an LSTM.
def get_video_model(num_frames):
    class VideoDeepfakeModel(nn.Module):
        def __init__(self, num_frames):
            super(VideoDeepfakeModel, self).__init__()
            self.num_frames = num_frames
            self.feature_extractor = models.resnet18(pretrained=False)
            self.feature_extractor.fc = nn.Identity()  # Remove fc.
            # For ResNet18, feature size is 512.
            self.lstm = nn.LSTM(input_size=512, hidden_size=256, num_layers=1, batch_first=True)
            self.fc = nn.Linear(256, 1)
            
        def forward(self, x):
            # x: (batch, num_frames, 3, 224, 224)
            batch_size, T, C, H, W = x.size()
            x = x.view(batch_size * T, C, H, W)
            features = self.feature_extractor(x)  # (batch*T, 512)
            features = features.view(batch_size, T, -1)
            lstm_out, _ = self.lstm(features)
            out = self.fc(lstm_out[:, -1, :])
            return out
    return VideoDeepfakeModel(num_frames)
