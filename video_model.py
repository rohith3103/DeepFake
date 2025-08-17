import torch
import torch.nn as nn
import torchvision.models as models

class VideoDeepfakeModel(nn.Module):
    def __init__(self):
        super(VideoDeepfakeModel, self).__init__()
        self.cnn = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.DEFAULT)
        self.cnn.fc = nn.Identity()  # Remove fully connected layer
        
        self.lstm = nn.LSTM(input_size=2048, hidden_size=1024, num_layers=2, batch_first=True)
        self.fc = nn.Linear(1024, 1)
        
    def forward(self, x):
        batch_size, seq_len, c, h, w = x.shape
        x = x.view(batch_size * seq_len, c, h, w)
        x = self.cnn(x)
        x = x.view(batch_size, seq_len, -1)
        x, _ = self.lstm(x)
        x = self.fc(x[:, -1, :])
        return x

def get_video_model():
    return VideoDeepfakeModel()
