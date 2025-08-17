# train_images_resume.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

# Optional: Set number of CPU threads (adjust based on your CPU)
torch.set_num_threads(4)

# Device configuration: use GPU if available, else CPU.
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
        self.labels = []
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
num_workers = 4  # Adjust as needed; set to 0 on Windows if you experience issues.
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=num_workers)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=num_workers)

# ---------------------------
# Model Definition: Fine-Tune ResNeXt50_32x4d
# ---------------------------
model = models.resnext50_32x4d(pretrained=True)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 1)  # Single output logit for binary classification
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 10  # Total epochs you wish to run
start_epoch = 0
best_val_loss = float('inf')

# Checkpoint file paths
checkpoint_path = "models/deepfake_model_images_checkpoint.pth"
best_model_path = "models/deepfake_model_images.pth"

# ---------------------------
# Resume Training if Checkpoint or Best Model Exists
# ---------------------------
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint["best_val_loss"]
    print(f"Resumed training from epoch {start_epoch}, best_val_loss = {best_val_loss:.4f}")
elif os.path.exists(best_model_path):
    # No checkpoint, but a best model exists.
    # Manually set start_epoch to the number of epochs already completed (e.g., 2)
    print("No checkpoint found. Best model found. Resuming training from epoch 2 (manually set).")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    start_epoch = 2  # Change this if you know you've completed more epochs
else:
    print("No checkpoint or best model found; starting training from scratch.")

# ---------------------------
# Training Loop with Checkpointing
# ---------------------------
def train():
    global best_val_loss
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")
        for images, labels in pbar:
            images = images.to(device)
            # Use torch.as_tensor to convert labels, then reshape to [batch, 1]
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
        
        # Save checkpoint at the end of the epoch
        os.makedirs("models", exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss
        }, checkpoint_path)
        print(f"Checkpoint saved for epoch {epoch+1}.")
        
        # Save best model if validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print("Saved best image model.")
    
    print("Training complete.")

if __name__ == "__main__":
    train()
