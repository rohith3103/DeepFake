# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# Set the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Define a Custom Dataset
# ---------------------------
class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Expects the following directory structure:
        root_dir/
            real/   -> genuine images
            fake/   -> deepfake images
        """
        self.transform = transform
        self.data = []
        self.labels = []  # 0 for real, 1 for fake

        real_dir = os.path.join(root_dir, 'real')
        fake_dir = os.path.join(root_dir, 'fake')

        for img_name in os.listdir(real_dir):
            self.data.append(os.path.join(real_dir, img_name))
            self.labels.append(0)
        for img_name in os.listdir(fake_dir):
            self.data.append(os.path.join(fake_dir, img_name))
            self.labels.append(1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# ---------------------------
# Define Transforms
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------------------------
# Load Datasets and Create DataLoaders
# ---------------------------
train_dataset = DeepfakeDataset(root_dir='data/train', transform=transform)
val_dataset = DeepfakeDataset(root_dir='data/val', transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

# ---------------------------
# Define the Model
# ---------------------------
# Using a pre-trained ResNet-18 and modifying its final layer for binary classification.
model = models.resnet18(pretrained=True)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 1)  # output a single logit for binary classification
model = model.to(device)

# ---------------------------
# Loss Function and Optimizer
# ---------------------------
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ---------------------------
# Training Loop
# ---------------------------
num_epochs = 10
best_val_loss = float('inf')

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images = images.to(device)
        # Convert labels to float tensor and add a dimension: [batch_size, 1]
        labels = torch.tensor(labels, dtype=torch.float32).to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
    
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{num_epochs}, Training Loss: {epoch_loss:.4f}")
    
    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = torch.tensor(labels, dtype=torch.float32).to(device).unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
    
    val_loss /= len(val_loader.dataset)
    print(f"Epoch {epoch+1}/{num_epochs}, Validation Loss: {val_loss:.4f}")
    
    # Save the model if validation loss decreases
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        os.makedirs('models', exist_ok=True)
        torch.save(model.state_dict(), os.path.join("models", "deepfake_model.pth"))
        print("Saved best model.")

print("Training complete.")
