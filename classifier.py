# ============================================================
# classifier.py — AI-Powered Classification Brain
# ============================================================
# Model: DenseNet-121
# Your .pth file contains DenseNet weights (denseblock1-4,
# transition1-3, norm5) — NOT EfficientNet or MobileNet.
# ============================================================

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

CLASS_NAMES = ["MisalignedLR", "MisalignedTB", "Scratch"]

# Your model file — must be in the same folder as classifier.py
MODEL_PATH = os.path.join(os.path.dirname(__file__), "densenet-121_best.pth")

NUM_CLASSES = len(CLASS_NAMES)
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────
# MODEL LOADING — DenseNet-121
# ─────────────────────────────────────────────────────────────

def load_model():
    """
    Loads DenseNet-121 architecture with your trained weights.
    DenseNet-121 classifier: model.classifier (single Linear layer)
    Key pattern in weights: features.denseblock1... features.norm5...
    """
    model = models.densenet121(weights=None)

    # Replace classifier to match your number of classes
    # DenseNet-121 in_features = 1024
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, NUM_CLASSES)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    # Handle different save formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        # Plain state_dict — your file format
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()
    print(f"[classifier] DenseNet-121 loaded from {MODEL_PATH} on {DEVICE}")
    return model


try:
    _model = load_model()
    _model_loaded = True
except Exception as e:
    print(f"[classifier] WARNING: Could not load model: {e}")
    print("[classifier] Falling back to OpenCV-only mode.")
    _model        = None
    _model_loaded = False


# ─────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING (must match training transforms)
# DenseNet-121 standard: 224x224, ImageNet normalization
# ─────────────────────────────────────────────────────────────

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ─────────────────────────────────────────────────────────────
# AI PREDICTION
# ─────────────────────────────────────────────────────────────

def predict_with_model(image_bytes):
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor    = _transform(pil_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = _model(tensor)
        probs   = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    class_name     = CLASS_NAMES[pred_idx.item()]
    confidence     = conf.item()
    confidence_pct = f"{confidence * 100:.2f}%"

    all_scores = {
        CLASS_NAMES[i]: f"{probs[0][i].item() * 100:.2f}%"
        for i in range(NUM_CLASSES)
    }

    return class_name, confidence, confidence_pct, all_scores


# ─────────────────────────────────────────────────────────────
# CHIP (RECTANGLE) DETECTION
# ─────────────────────────────────────────────────────────────

def detect_chip(image):
    img_h, img_w = image.shape[:2]
    gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray    = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (7, 7), 2)
    edges   = cv2.Canny(blurred, 30, 120)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges   = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img_w // 2, img_h // 2, img_w // 4, img_h // 4, "0.00%"

    min_area   = img_w * img_h * 0.005
    max_area   = img_w * img_h * 0.80
    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if aspect < 0.35 or aspect > 2.8:
            continue
        hull      = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity  = area / hull_area if hull_area > 0 else 0
        if solidity < 0.5:
            continue
        candidates.append((area, cnt, x, y, w, h))

    if not candidates:
        return img_w // 2, img_h // 2, img_w // 4, img_h // 4, "0.00%"

    candidates.sort(key=lambda c: c[0], reverse=True)
    _, _, bx, by, bw, bh = candidates[0]

    return bx + bw // 2, by + bh // 2, bw, bh, "100.00%"


# ─────────────────────────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────────────────────────

def classify_image(image_bytes, ref_x, ref_y, thresh_lr=25, thresh_tb=25):
    np_array = np.frombuffer(image_bytes, np.uint8)
    image    = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if image is None:
        return {'error': 'Could not decode image.'}

    img_h, img_w = image.shape[:2]

    chip_x, chip_y, chip_w, chip_h, cv_quality = detect_chip(image)

    dx     = chip_x - ref_x
    dy     = chip_y - ref_y
    abs_dx = abs(dx)
    abs_dy = abs(dy)

    if _model_loaded:
        try:
            classification, ai_confidence, confidence_pct, all_scores = predict_with_model(image_bytes)

            if classification == "MisalignedLR":
                direction = "Shifted RIGHT" if dx > 0 else "Shifted LEFT"
            elif classification == "MisalignedTB":
                direction = "Shifted DOWN" if dy > 0 else "Shifted UP"
            else:
                direction = "Centered — Scratch detected"

            confidence_label = f"AI {confidence_pct}"
            model_used       = "DenseNet-121"

        except Exception as e:
            print(f"[classifier] AI prediction error: {e}. Using OpenCV fallback.")
            classification, direction, confidence_label, all_scores = _opencv_classify(
                abs_dx, abs_dy, dx, dy, thresh_lr, thresh_tb
            )
            ai_confidence  = None
            confidence_pct = None
            model_used     = "OpenCV (fallback)"
    else:
        classification, direction, confidence_label, all_scores = _opencv_classify(
            abs_dx, abs_dy, dx, dy, thresh_lr, thresh_tb
        )
        ai_confidence  = None
        confidence_pct = None
        model_used     = "OpenCV (fallback)"

    return {
        'class':           classification,
        'direction':       direction,
        'dx':              dx,
        'dy':              dy,
        'disc_x':          chip_x,
        'disc_y':          chip_y,
        'disc_radius':     max(chip_w, chip_h) // 2,
        'chip_w':          chip_w,
        'chip_h':          chip_h,
        'ref_x':           ref_x,
        'ref_y':           ref_y,
        'thresh_lr':       thresh_lr,
        'thresh_tb':       thresh_tb,
        'confidence':      confidence_label,
        'confidence_pct':  confidence_pct,
        'ai_confidence':   round(ai_confidence, 4) if ai_confidence is not None else None,
        'all_scores':      all_scores,
        'model_used':      model_used,
        'cv_disc_quality': cv_quality,
        'image_width':     img_w,
        'image_height':    img_h
    }


# ─────────────────────────────────────────────────────────────
# OPENCV FALLBACK
# ─────────────────────────────────────────────────────────────

def _opencv_classify(abs_dx, abs_dy, dx, dy, thresh_lr, thresh_tb):
    all_scores = {name: "0.00%" for name in CLASS_NAMES}

    if abs_dx <= thresh_lr and abs_dy <= thresh_tb:
        classification = "Scratch"
        direction      = "Centered — Scratch detected"
        all_scores["Scratch"] = "100.00%"
    elif abs_dx > thresh_lr and abs_dy <= thresh_tb:
        classification = "MisalignedLR"
        direction      = "Shifted RIGHT" if dx > 0 else "Shifted LEFT"
        all_scores["MisalignedLR"] = "100.00%"
    else:
        classification = "MisalignedTB"
        direction      = "Shifted DOWN" if dy > 0 else "Shifted UP"
        all_scores["MisalignedTB"] = "100.00%"

    return classification, direction, "OpenCV 100.00%", all_scores
