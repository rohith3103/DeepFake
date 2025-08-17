import os
import cv2
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image, ImageDraw, ImageFont
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load face cascade
face_cascade_path = "haarcascades/haarcascade_frontalface_default.xml"
if not os.path.exists(face_cascade_path):
    raise FileNotFoundError("haarcascade_frontalface_default.xml not found.")
face_detector = cv2.CascadeClassifier(face_cascade_path)

def load_image_model():
    model = models.resnext50_32x4d(pretrained=True)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, 1)
    model = model.to(device)
    model_path = "models/deepfake_model_images.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError("deepfake_model_images.pth not found.")
    checkpoint = torch.load(model_path, map_location=device)
    # If the checkpoint is a dict with "model_state_dict", use that
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

image_model = load_image_model()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

def detect_largest_face(pil_img):
    """Returns the bounding box of the largest face (x1,y1,x2,y2) or None."""
    cv_img = np.array(pil_img)[:, :, ::-1]  # RGB -> BGR for OpenCV
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    # Adjust minNeighbors or scaleFactor if you get no faces
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    if len(faces) == 0:
        return None
    # Sort by area
    x,y,w,h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    return (x, y, x+w, y+h)

def process_image(file_path, threshold=0.6):
    try:
        img = Image.open(file_path).convert("RGB")
    except:
        return ("Error", None, 0.0)

    # Optionally detect face, crop it for classification
    bbox = detect_largest_face(img)
    if bbox:
        x1, y1, x2, y2 = bbox
        face_crop = img.crop((x1, y1, x2, y2))
    else:
        # No face -> just use the whole image
        face_crop = img

    # Inference
    input_tensor = transform(face_crop).unsqueeze(0).to(device)
    with torch.no_grad():
        output = image_model(input_tensor)
        conf = torch.sigmoid(output).item()
    result = "Fake" if conf > threshold else "Real"

    # Draw bounding box on a copy
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)
    color = (255, 0, 0) if result=="Fake" else (0, 255, 0)  # red/green
    thick = 4
    if bbox:
        x1,y1,x2,y2 = bbox
        for t in range(thick):
            draw.rectangle([x1+t, y1+t, x2-t, y2-t], outline=color)
        label_text = f"{result} (Confidence: {conf*100:.2f}%)"
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = None
        if font:
            # Attempt to measure text size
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

        text_x = x1
        text_y = max(y1 - text_h - 5, 0)
        # Draw background rect
        for t in range(2):
            draw.rectangle([text_x+t, text_y+t, text_x+text_w-t, text_y+text_h-t], fill=color)
        draw.text((text_x, text_y), label_text, fill=(255,255,255), font=font)

    overlay_path = f"static/overlay_{os.path.basename(file_path)}.jpg"
    overlay.save(overlay_path)
    return (result, overlay_path, conf)

if __name__=="__main__":
    r, overlay, c = process_image("data/images/val/test.jpg")
    print(r, overlay, c)
