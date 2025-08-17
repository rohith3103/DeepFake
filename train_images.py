# train_images.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

# Optional: Set the number of CPU threads (adjust as needed)
torch.set_num_threads(4)

# Device configuration: use GPU if available, else CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Custom Dataset for Images
# ---------------------------
class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Expects the following directory structure:
          root_dir/
              real/   --> real images
              fake/   --> fake images
        """
        self.transform = transform
        self.images = []
        self.labels = []  # 0 for real, 1 for fake

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.exists(folder_path):
                print(f"Folder not found: {folder_path}")
                continue
            for filename in os.listdir(folder_path):
                file_path = os.path.join(folder_path, filename)
                self.images.append(file_path)
                self.labels.append(label)
                
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            raise e
        if self.transform:
            image = self.transform(image)
        return image, label

# ---------------------------
# Define Image Transforms
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------------------------
# Create Datasets and DataLoaders
# ---------------------------
train_dataset = ImageDataset(root_dir="data/images/train", transform=transform)
val_dataset   = ImageDataset(root_dir="data/images/val", transform=transform)

# If you're on Windows, you may try num_workers > 0 (e.g., 4); if issues occur, set to 0.
num_workers = 4  
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=num_workers)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=num_workers)

# ---------------------------
# Model Definition: Fine-Tune ResNeXt50_32x4d
# ---------------------------
# Note: The warnings about deprecated parameters can be avoided by using the appropriate weights parameter,
# but many models still support 'pretrained=True'. Here we use it for simplicity.
model = models.resnext50_32x4d(pretrained=True)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 1)  # Single output logit for binary classification
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 10  # Use the number of epochs you desire
best_val_loss = float('inf')

print(f"Starting training with {len(train_dataset)} training samples and {len(val_dataset)} validation samples.")

# ---------------------------
# Training Loop
# ---------------------------
def train():
    global best_val_loss
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")
        for images, labels in pbar:
            images = images.to(device)
            # Convert labels to float tensor and reshape to [batch, 1]
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
        train_loss = running_loss / len(train_dataset)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation", unit="batch"):
                images = images.to(device)
                labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
        val_loss /= len(val_dataset)
        
        print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        
        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/deepfake_model_images.pth")
            print("Saved best model.")

    print("Training complete.")

if __name__ == "__main__":
    train()
