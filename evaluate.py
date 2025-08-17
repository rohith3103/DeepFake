import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
import seaborn as sns

# Set device: GPU if available, else CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define image transformations (must match your training configuration)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Custom dataset for validation images
class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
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

# Load validation dataset
val_dataset = ImageDataset(root_dir="data/images/val", transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

# Function to load the trained image model
def load_model(model_path="models/deepfake_model_images.pth"):
    model = models.resnext50_32x4d(pretrained=True)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 1)  # Binary classification
    model = model.to(device)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    # If checkpoint is a dict with a "model_state_dict" key, extract it
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model_dict = model.state_dict()
    # Filter keys by matching shapes
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
    model.load_state_dict(filtered_state_dict, strict=False)
    model.eval()
    return model

model = load_model()

criterion = nn.BCEWithLogitsLoss()

def evaluate():
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            labels = torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = torch.sigmoid(outputs)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            total_samples += images.size(0)
    
    avg_loss = total_loss / total_samples
    binary_preds = [1 if p > 0.5 else 0 for p in all_preds]
    accuracy = (np.array(binary_preds) == np.array(all_labels)).mean() * 100
    print(f"Validation Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.2f}%")
    
    # Generate confusion matrix
    cm = confusion_matrix(np.array(all_labels), np.array(binary_preds))
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.savefig("static/confusion_matrix.jpg", bbox_inches="tight")
    plt.close()
    
    # Generate ROC curve
    fpr, tpr, thresholds = roc_curve(np.array(all_labels), np.array(all_preds))
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.savefig("static/roc_curve.jpg", bbox_inches="tight")
    plt.close()
    
    print("Confusion matrix and ROC curve saved in the static/ folder.")

if __name__ == "__main__":
    evaluate()
