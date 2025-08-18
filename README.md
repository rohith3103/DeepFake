# DeepFake Detection System (Video, Image & Audio)

Detect manipulated media (deepfakes) with a multi-modal deep learning pipeline covering **videos**, **images**, and **audio**. The system combines spatial, temporal, and acoustic cues, and includes visual explanations (heatmaps) for transparency.

> **Note on data:** This repository includes a **small sample dataset** for quick testing. For the **full dataset**, **contact:** [rohithreddy3103@gmail.com](mailto:rohithreddy3103@gmail.com).

---

## ✨ Key Features

* **Video deepfake detection** using frame-level CNN features aggregated over time
* **Image forensics** with **heatmap** visualizations for explainability
* **Audio tamper detection** via **spectrogram** analysis
* End-to-end **PyTorch** training & **Flask** inference server
* Reproducible data pipelines, metrics, and evaluation scripts

Architecture highlights and performance reflect the original implementation (ResNeXt + BiLSTM; >92% accuracy on internal validation).&#x20;

---

## 🧠 Model Overview

### Multi-Modal Pipeline

* **Spatial encoder (Images/Frames):** `ResNeXt` extracts robust features from faces/frames.
* **Temporal model (Videos):** **Bi-LSTM** captures frame-to-frame inconsistencies.
* **Audio branch:** Mel-spectrograms → CNN classifier for voice artifacts.
* **Fusion (optional):** Late fusion of video/image/audio probabilities for a unified score.
* **Explainability:** Grad-CAM (images/frames) and saliency overlays; spectrogram highlight masks.

> Original project integrated a **ResNeXt CNN** with **Bi-LSTM**, plus **heatmaps** for images and **spectrogram** analysis for audio; the end-to-end system achieved **\~92.5%** accuracy in testing.&#x20;

---

## 📦 Tech Stack

* **Core:** Python, **PyTorch**, TorchVision, NumPy, OpenCV
* **Serving:** **Flask** API for local/remote inference
* **Utils:** FFmpeg (frame extraction), Librosa (audio), scikit-learn (metrics), Matplotlib (viz)

---

## 📁 Dataset

This repo ships with a **minimal sample dataset** (a few real/fake examples) to verify the pipeline quickly.

* **Full training sources used in the original project:**

  * FaceForensics++ (video/image)
  * DFDC (video)
    *(Use your own licensed copies; this repo does not redistribute them.)*&#x20;

**Request full dataset access / scripts:** **[rohithreddy3103@gmail.com](mailto:rohithreddy3103@gmail.com)**.

### Expected Directory Structure

```
data/
  sample/
    video/
      real/*.mp4
      fake/*.mp4
    image/
      real/*.jpg
      fake/*.jpg
    audio/
      real/*.wav
      fake/*.wav
  full/                # (user-provided; not tracked)
      video/...
      image/...
      audio/...
```

---

## ⚙️ Setup

```bash
# 1) Create env
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) (Optional) Install system tools
# FFmpeg for frame extraction, required by video pipeline
```

---

## ▶️ Quick Start (Inference)

### 1) Run the Flask API

```bash
python app.py
```

* Starts a local server (default: `http://127.0.0.1:5000`).
* Endpoints:

  * `POST /predict/video`  → JSON score + class
  * `POST /predict/image`  → JSON + heatmap path
  * `POST /predict/audio`  → JSON + spectrogram viz path

Examples:

```bash
curl -F "file=@data/sample/video/fake/demo.mp4" http://127.0.0.1:5000/predict/video
curl -F "file=@data/sample/image/real/001.jpg"  http://127.0.0.1:5000/predict/image
curl -F "file=@data/sample/audio/fake/001.wav"  http://127.0.0.1:5000/predict/audio
```

---

## 🏋️ Training

### 1) Prepare data

```bash
python tools/prepare_video.py --src /path/to/videos --out data/full/video --extract-fps 5
python tools/prepare_image.py --src /path/to/images --out data/full/image
python tools/prepare_audio.py --src /path/to/audio --out data/full/audio
```

### 2) Train branches

```bash
# Image branch (ResNeXt)
python train_image.py \
  --data data/full/image \
  --arch resnext50_32x4d \
  --epochs 30 --batch-size 32 --lr 3e-4 \
  --out runs/image_resnext

# Video branch (ResNeXt + BiLSTM)
python train_video.py \
  --frames data/full/video \
  --cnn resnext50_32x4d --lstm-hidden 256 --lstm-layers 2 \
  --epochs 20 --batch-size 8 --lr 1e-4 \
  --out runs/video_temporal

# Audio branch (Spectrogram CNN)
python train_audio.py \
  --data data/full/audio \
  --epochs 25 --batch-size 32 --lr 3e-4 \
  --out runs/audio_cnn
```

### 3) (Optional) Fusion

```bash
python fuse.py \
  --image runs/image_resnext/best.ckpt \
  --video runs/video_temporal/best.ckpt \
  --audio runs/audio_cnn/best.ckpt \
  --out runs/fusion
```

---

## ✅ Evaluation & Metrics

```bash
python eval_image.py  --ckpt runs/image_resnext/best.ckpt  --data data/full/image
python eval_video.py  --ckpt runs/video_temporal/best.ckpt --frames data/full/video
python eval_audio.py  --ckpt runs/audio_cnn/best.ckpt      --data data/full/audio
python eval_fusion.py --ckpt runs/fusion/best.ckpt         --lists lists/test_all.txt
```

* Reports: Accuracy, Precision/Recall/F1, ROC-AUC, Confusion Matrix
* **Reference performance:** \~**92.5%** accuracy in internal tests (varied by split and corruption level).&#x20;

---

## 🗂️ Repo Structure

```
.
├─ app.py                    # Flask API
├─ models/
│   ├─ image_resnext.py
│   ├─ video_resnext_bilstm.py
│   └─ audio_cnn.py
├─ train_image.py            # Training scripts
├─ train_video.py
├─ train_audio.py
├─ fuse.py
├─ eval_image.py             # Evaluation scripts
├─ eval_video.py
├─ eval_audio.py
├─ eval_fusion.py
├─ tools/
│   ├─ prepare_video.py      # Frame extraction, face crop, align
│   ├─ prepare_image.py
│   └─ prepare_audio.py      # Mel-spectrograms, CMVN
├─ explain/
│   ├─ gradcam.py            # Heatmaps
│   └─ spec_viz.py           # Spectrogram overlays
├─ data/
│   └─ sample/               # Tiny sample for smoke tests
└─ requirements.txt
```

---

## 🔍 Explainability

* **Images/Video frames:** Grad-CAM overlays to highlight manipulated facial regions.
* **Audio:** Regions of interest highlighted on Mel-spectrograms for tampering cues.

Artifacts are saved under `runs/*/viz/` during eval/inference.

---

## 🛣️ Roadmap

* [ ] Expand dataset loaders (DFDC variants, Celeb-DF)
* [ ] Robustness tests (compression, scaling, color jitter)
* [ ] Lightweight mobile model export (ONNX/TorchScript)
* [ ] Stream inference (webcam RTSP)
* [ ] Improved calibration & thresholding for deployment

---

## ❓ FAQ

**Q: Does this repo contain full datasets?**
A: No—only a **small sample** for testing. For full datasets or prepared splits, **email**: **[rohithreddy3103@gmail.com](mailto:rohithreddy3103@gmail.com)**.

**Q: Can I run only one modality?**
A: Yes. Each branch (image/video/audio) can be trained and used independently.

**Q: What about licensing of third-party datasets?**
A: Please obtain and follow the licenses/Terms of Use of datasets like FaceForensics++ and DFDC independently.

---

## 📬 Contact

**Rohith Reddy Bethi**
Email: **[rohithreddy3103@gmail.com](mailto:rohithreddy3103@gmail.com)**
LinkedIn: linkedin.com/in/rohithreddy3103

Project experience and metrics reflect the original work described in my resume.&#x20;

---

## 📝 License

This project is released under your chosen license (e.g., MIT).

> If you want others to **ask permission before using** your code/data, consider a **restrictive license** (e.g., “All Rights Reserved” notice in the repo) or a **custom license** stating “No redistribution/use without written consent.” If you prefer open source with attribution and same-license sharing, use **GPL-3.0**; for permissive use with credit, **MIT**.

---

### How to Add the Sample Dataset Note in Your Repo

* Create `data/sample/...` folders with a couple of files per class.
* Add this line to the top of your `README.md`:

> **Sample dataset only. For full dataset and splits, contact: [rohithreddy3103@gmail.com](mailto:rohithreddy3103@gmail.com).**
