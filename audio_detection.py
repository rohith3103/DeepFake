import os
import torch
import torchaudio
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audio_model import get_audio_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "models/deepfake_model_audio.pth"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("deepfake_model_audio.pth not found in models/ folder.")

model = get_audio_model().to(device)
checkpoint = torch.load(MODEL_PATH, map_location=device)
state_dict = checkpoint.get("model_state_dict", checkpoint)
model.load_state_dict(state_dict, strict=False)
model.eval()

def process_audio(file_path, threshold=0.6):
    waveform, sample_rate = torchaudio.load(file_path)
    # Convert stereo to mono if needed
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Create MelSpectrogram
    mel_spec_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_mels=64, n_fft=400
    )
    mel_spec = mel_spec_transform(waveform)
    mel_spec = torchaudio.transforms.AmplitudeToDB()(mel_spec)

    # Force to 200 frames
    target_time = 200
    if mel_spec.shape[2] < target_time:
        pad_amount = target_time - mel_spec.shape[2]
        mel_spec = F.pad(mel_spec, (0, pad_amount))
    elif mel_spec.shape[2] > target_time:
        mel_spec = mel_spec[:, :, :target_time]

    # Inference
    with torch.no_grad():
        out = model(mel_spec.unsqueeze(0).to(device))
        pred = torch.sigmoid(out).item()

    result = "Fake" if pred > threshold else "Real"

    # Save spectrogram plot
    spectrogram_path = "static/spectrogram.jpg"
    plt.figure(figsize=(10, 4))
    plt.imshow(torch.log2(mel_spec+1e-6).squeeze().cpu().numpy(), aspect="auto", cmap="inferno")
    plt.title(f"{result} ({pred*100:.2f}%)")
    plt.axis("off")
    plt.savefig(spectrogram_path, bbox_inches="tight")
    plt.close()

    return (result, spectrogram_path)

if __name__=="__main__":
    r, spec = process_audio("data/audios/val/test.wav", threshold=0.6)
    print(r, spec)
