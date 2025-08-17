import os
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_video_model():
    cnn = models.resnext50_32x4d(pretrained=True)
    num_features = cnn.fc.in_features
    cnn.fc = nn.Identity()
    class VideoDeepfakeModel(nn.Module):
        def __init__(self, cnn, lstm_hidden=2048, lstm_layers=1, dropout=0.0):
            super().__init__()
            self.cnn = cnn
            self.lstm = nn.LSTM(
                input_size=num_features,
                hidden_size=lstm_hidden,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=dropout
            )
            self.fc = nn.Linear(lstm_hidden, 1)
        def forward(self, x):
            b, T, C, H, W = x.shape
            x = x.view(b*T, C, H, W)
            feats = self.cnn(x)
            feats = feats.view(b, T, -1)
            lstm_out, _ = self.lstm(feats)
            final_feature = lstm_out[:, -1, :]
            return self.fc(final_feature)
    return VideoDeepfakeModel(cnn)

video_model_path = "models/deepfake_model_video_20.pt"
if not os.path.exists(video_model_path):
    raise FileNotFoundError("deepfake_model_video_20.pt not found.")
video_model = get_video_model().to(device)
checkpoint = torch.load(video_model_path, map_location=device)
state_dict = checkpoint.get("model_state_dict", checkpoint)
video_model.load_state_dict(state_dict, strict=False)
video_model.eval()

face_cascade_path = "haarcascades/haarcascade_frontalface_default.xml"
if not os.path.exists(face_cascade_path):
    raise FileNotFoundError("haarcascade_frontalface_default.xml not found.")
face_detector = cv2.CascadeClassifier(face_cascade_path)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

def sample_frames(video_path, num_frames=20):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        cap.release()
        raise ValueError("No frames found in video.")
    if total_frames >= num_frames:
        indices = np.linspace(0, total_frames-1, num_frames, dtype=int)
    else:
        indices = list(range(total_frames)) + [total_frames-1]*(num_frames - total_frames)
    frames_rgb = []
    idx_set = set(indices)
    idx_current = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx_current in idx_set:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames_rgb.append(frame_rgb)
        idx_current += 1
    cap.release()
    while len(frames_rgb) < num_frames:
        frames_rgb.append(frames_rgb[-1])
    return frames_rgb

def detect_face(frame_rgb):
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    if len(faces)==0:
        return None
    x,y,w,h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    return (x,y,w,h)

def frames_to_tensor(frames_rgb):
    from PIL import Image
    out = []
    for fr in frames_rgb:
        pil_img = Image.fromarray(fr)
        out.append(transform(pil_img))
    return torch.stack(out)  # shape (T,C,H,W)

def process_video(file_path, num_frames=20, threshold=0.6):
    frames_rgb = sample_frames(file_path, num_frames=num_frames)
    video_tensor = frames_to_tensor(frames_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        out = video_model(video_tensor)
        conf = torch.sigmoid(out).item()
    result = "Fake" if conf > threshold else "Real"

    # Build montage
    tile_w = 5  # 5 columns
    tile_h = (num_frames + tile_w -1)//tile_w
    thumb_w, thumb_h = 224, 224
    montage_w = tile_w * thumb_w
    montage_h = tile_h * thumb_h
    from PIL import Image
    montage = Image.new("RGB", (montage_w, montage_h), (230,230,230))

    for i, fr in enumerate(frames_rgb):
        pil_fr = Image.fromarray(fr).resize((thumb_w,thumb_h))
        # detect face
        bbox = detect_face(fr)
        draw = ImageDraw.Draw(pil_fr)
        color = (255,0,0) if result=="Fake" else (0,255,0)
        thick = 3
        if bbox:
            x,y,w,h = bbox
            scale_x = thumb_w / fr.shape[1]
            scale_y = thumb_h / fr.shape[0]
            x1 = int(x*scale_x)
            y1 = int(y*scale_y)
            x2 = int((x+w)*scale_x)
            y2 = int((y+h)*scale_y)
            for t in range(thick):
                draw.rectangle([x1+t, y1+t, x2-t, y2-t], outline=color)
        # Label
        label_text = f"{result} ({conf*100:.2f}%)"
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = None
        if font:
            try:
                box = font.getbbox(label_text)
                text_w = box[2] - box[0]
                text_h = box[3] - box[1]
            except:
                text_w = len(label_text)*12
                text_h = 24
        else:
            text_w = len(label_text)*12
            text_h = 24
        # draw label at bottom
        label_x = 0
        label_y = thumb_h - text_h
        draw.rectangle([label_x, label_y, label_x+text_w, label_y+text_h], fill=color)
        draw.text((label_x, label_y), label_text, fill=(255,255,255), font=font)

        grid_x = (i % tile_w)*thumb_w
        grid_y = (i // tile_w)*thumb_h
        montage.paste(pil_fr, (grid_x, grid_y))

    montage_filename = f"montage_{os.path.basename(file_path)}.jpg"
    montage_path = os.path.join("static", montage_filename)
    montage.save(montage_path)

    return (result, montage_path, conf)

if __name__=="__main__":
    test_video = "data/videos/val/sample.mp4"
    r, montage, c = process_video(test_video, num_frames=20)
    print(f"Video => {r}, conf={c*100:.2f}% => {montage}")
