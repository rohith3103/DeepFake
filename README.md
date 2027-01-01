# DeepFake Detection System (Image, Video & Audio)

A multi-modal deepfake detection system built with **PyTorch**, **OpenCV**, and **Flask** supporting **image**, **video**, and **audio** manipulation detection through a web interface and standalone Python scripts.

---

## Key Features

- **Image Deepfake Detection (`image_detection.py`)**: Uses a `resnext50_32x4d` backbone with a binary classification head (`models/deepfake_model_images.pth`) and OpenCV Haar cascade face detection (`haarcascades/haarcascade_frontalface_default.xml`). Outputs classification (`Real` / `Fake`), confidence score, and an annotated overlay image saved to `static/overlay_<filename>.jpg`.
- **Video Deepfake Detection (`video_detection.py`)**: Combines a `resnext50_32x4d` CNN frame feature extractor with a 1-layer LSTM (`hidden_size=2048`) (`models/deepfake_model_video_20.pt`). Samples frames across the video (`num_frames=20` by default), detects faces via Haar cascade, and saves a frame montage to `static/montage_<filename>.jpg`.
- **Audio Deepfake Detection (`audio_detection.py`)**: Converts audio waveforms to Mel spectrograms (`n_mels=64`, `n_fft=400`) via `torchaudio`, classifies them using the audio CNN model (`audio_model.py`, checkpoint `models/deepfake_model_audio.pth`), and saves spectrogram visualizations with `matplotlib`.
- **Web Interface (`app.py`)**: Flask server accepting uploads up to 50 MB (`.png`, `.jpg`, `.jpeg`, `.wav`, `.mp3`, `.mp4`) with dedicated routes for each modality.
- **Included Checkpoints (`models/`)**: Pretrained model weights for image, audio, and video variants are included in the repository.

---

## Models & Architecture

| Modality | Inference Script | Model Architecture | Checkpoint Path |
| --- | --- | --- | --- |
| **Image** | `image_detection.py` | `torchvision.models.resnext50_32x4d` + `Linear(in_features, 1)` | `models/deepfake_model_images.pth` |
| **Video** | `video_detection.py` | `resnext50_32x4d` CNN + 1-layer LSTM (`hidden_size=2048`) + `Linear(2048, 1)` | `models/deepfake_model_video_20.pt` |
| **Audio** | `audio_detection.py` | Mel-spectrogram 2D CNN (`audio_model.py`) | `models/deepfake_model_audio.pth` |

Additional model definition modules in the repository:
- `model.py`: Defines `CustomImageModel` (custom stem + ResNet50 blocks), `AudioDeepfakeModel` (2-layer Conv2d CNN for `(1, 64, 100)` Mel spectrograms), and `VideoDeepfakeModel` (ResNet18 + 1-layer LSTM, `hidden_size=256`).
- `image_model.py`: Image model helper module.
- `audio_model.py`: Audio model helper module used by `audio_detection.py`.

---

## Web App Routes (`app.py`)

| Route | Methods | Description |
| --- | --- | --- |
| `/` | `GET` | Renders the home page (`templates/index.html`) |
| `/upload/image` | `GET`, `POST` | Runs `process_image(..., threshold=0.6)` and renders `templates/result.html` |
| `/upload/audio` | `GET`, `POST` | Runs `process_audio(..., threshold=0.6)` and renders `templates/result.html` |
| `/upload/video` | `GET`, `POST` | Accepts `num_frames` (default `20`), runs `process_video(..., num_frames=num_frames, threshold=0.6)`, and renders `templates/result.html` |

---

## Repository Structure

```text
DeepFake/
├── app.py                        # Flask web application (image, audio, video upload routes)
├── image_detection.py            # Image inference & face bounding-box overlay
├── video_detection.py            # Video frame sampling, CNN+LSTM inference & montage generation
├── audio_detection.py            # Audio Mel-spectrogram inference & visualization
├── model.py                      # Shared PyTorch model definitions
├── image_model.py                # Image model module
├── audio_model.py                # Audio model module
├── video_model.py                # Video model module
├── train.py                      # Training script
├── train_images.py               # Image model training
├── train_images_resume.py        # Resume image model training
├── train_videos.py               # Video model training
├── train_videos_advanced.py      # Extended video model training
├── train_videos_finetune.py      # Video model fine-tuning
├── train_videos_quick.py         # Quick video training script
├── train_audios.py               # Audio model training
├── train_audios_advanced.py      # Extended audio model training
├── train_audios_full.py          # Full audio model training
├── evaluate.py                   # Image model evaluation (saves confusion matrix & ROC curve)
├── evaluate_video.py             # Video model evaluation
├── evaluate_video_plots.py       # Video evaluation plots
├── ensemble_evaluate_video.py    # Ensemble video evaluation
├── evaluate_audio.py             # Audio model evaluation
├── generate_test_data.py         # Test data generation helper
├── haarcascades/                 # OpenCV Haar cascade XML for face detection
├── models/                       # Saved model checkpoints (.pth / .pt)
│   ├── audio_model.pth
│   ├── deepfake_model_audio.pth
│   ├── deepfake_model_images.pth
│   ├── deepfake_model_video_10.pt
│   ├── deepfake_model_video_20.pt
│   ├── deepfake_model_video_40.pt
│   └── deepfake_model_video_quick.pth
├── results/                      # Saved evaluation outputs
├── static/                       # Static assets, uploads & generated overlays/plots
├── templates/                    # Flask HTML templates
└── requirements.txt              # Python dependencies
```

---

## Setup & Installation

1. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

Key pinned libraries from `requirements.txt`: `torch==2.6.0`, `torchvision==0.21.0`, `torchaudio==2.6.0`, `Flask==2.2.5`, `opencv-python==4.11.0.86`, `librosa==0.10.2.post1`, `timm==1.0.15`, `transformers==4.48.3`, `efficientnet_pytorch==0.7.1`, `scikit-learn==1.6.1`, `matplotlib==3.10.1`, `seaborn==0.13.2`, `pillow==10.4.0`, `numpy==1.26.4`, `moviepy==2.1.2`, `pydub==0.25.1`, `soundfile==0.13.1`, `gunicorn==23.0.0`.

---

## Usage

### Run the Flask Web Application
```bash
python app.py
```
By default, Flask starts in debug mode (`app.run(debug=True)`). Open the local server at port `5000` in your browser to upload images, audio clips, or videos.

### Run Inference Scripts Directly
```bash
python image_detection.py
python video_detection.py
python audio_detection.py
```
*(Update the sample input paths inside `__main__` if you do not have local test files under `data/`.)*

### Training & Evaluation Scripts
Datasets are not stored in this repository. For example, `evaluate.py` expects validation images under `data/images/val` (organized into class subfolders) and writes `static/confusion_matrix.jpg` and `static/roc_curve.jpg`.

```bash
# Evaluation
python evaluate.py
python evaluate_video.py
python evaluate_video_plots.py
python ensemble_evaluate_video.py
python evaluate_audio.py

# Training
python train_images.py
python train_images_resume.py
python train_videos.py
python train_videos_advanced.py
python train_videos_finetune.py
python train_videos_quick.py
python train_audios.py
python train_audios_advanced.py
python train_audios_full.py
```

---

## License

See `LICENSE.txt` for details.
