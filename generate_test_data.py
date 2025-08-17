import torch
import os

# Define sample test data with correct shape (batch_size, seq_len, channels, height, width)
test_data = [
    (torch.randn(1, 10, 3, 224, 224), torch.tensor(0)),  # Fake sample
    (torch.randn(1, 10, 3, 224, 224), torch.tensor(1)),  # Real sample
]

# Ensure the directory exists
os.makedirs("data", exist_ok=True)

# Save test dataset
torch.save(test_data, "data/test_video_labels.pth")

print("✅ Test dataset saved at 'data/test_video_labels.pth' with correct shape")
