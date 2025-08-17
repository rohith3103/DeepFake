import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from video_model import get_video_model  # Ensure this file exists and defines your model architecture

# ✅ Initialize the Model
model = get_video_model()  # Load the model architecture

# ✅ Load Pretrained Weights
model_path = "models/deepfake_model_video_quick.pth"
state_dict = torch.load(model_path, map_location="cpu")

# If the state_dict is wrapped in a dictionary (like from torch.save(model.state_dict())), extract it
if "model_state_dict" in state_dict:
    state_dict = state_dict["model_state_dict"]

model.load_state_dict(state_dict, strict=False)  # Load weights
model.eval()  # Set model to evaluation mode

# ✅ Load the Test Dataset (Replace with your actual test dataset)
test_data = torch.load("data/test_video_labels.pth")  # Ensure this file exists

y_true = []
y_pred = []

for inputs, labels in test_data:
    with torch.no_grad():
        outputs = model(inputs.unsqueeze(0)) if inputs.dim() == 4 else model(inputs)
        predicted = torch.sigmoid(outputs).item()
        y_pred.append(1 if predicted > 0.5 else 0)
        y_true.append(labels.item())

# ✅ Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix for Video Model")
plt.savefig("results/video_confusion_matrix.png")
plt.close()

# ✅ Classification Report
report = classification_report(y_true, y_pred, target_names=["Real", "Fake"])
with open("results/video_classification_report.txt", "w") as f:
    f.write(report)

print("✅ Confusion Matrix & Classification Report Saved in 'results/'")

# ✅ Simulated Training Data (Replace this with actual training loss/accuracy if available)
train_losses = [0.7, 0.6, 0.5, 0.4, 0.35]  # Example losses
val_losses = [0.72, 0.62, 0.52, 0.41, 0.36]
train_accuracies = [60, 70, 80, 85, 88]  # Example accuracy values
val_accuracies = [58, 68, 78, 84, 88]

# ✅ Plot Loss Curve
plt.figure(figsize=(8, 6))
plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss", marker='o')
plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss", marker='s')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("results/video_loss_curve.png")
plt.close()

# ✅ Plot Accuracy Curve
plt.figure(figsize=(8, 6))
plt.plot(range(1, len(val_accuracies) + 1), val_accuracies, label="Validation Accuracy", color="green", marker='d')
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.title("Validation Accuracy Curve")
plt.legend()
plt.grid(True)
plt.savefig("results/video_accuracy_curve.png")
plt.close()

print("✅ Loss and Accuracy Graphs Saved in 'results/'")
