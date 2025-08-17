import torch.nn as nn
import torchvision.models as models

class CustomImageModel(nn.Module):
    def __init__(self):
        super(CustomImageModel, self).__init__()
        # Use the standard ResNeXt50_32x4d architecture.
        self.base = models.resnext50_32x4d(pretrained=False)
        num_features = self.base.fc.in_features
        self.base.fc = nn.Linear(num_features, 1)
    
    def forward(self, x):
        return self.base(x)

def get_image_model():
    return CustomImageModel()
