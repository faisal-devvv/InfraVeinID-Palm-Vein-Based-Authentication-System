import cv2
import numpy as np
from torchvision import transforms

def preprocess_palm_vein(img_bgr):
    """
    Identical OpenCV preprocessing used for BOTH raw Kaggle images and raw Pi NoIR images:
    1. Converts to grayscale and applies Gaussian blur to suppress camera sensor noise.
    2. Segments the IR-lit palm from the dark background using Otsu thresholding.
    3. Extracts the central palm Region of Interest (ROI), cropping out fingers and background.
    4. Resizes to 224x224 and applies CLAHE to make dark subsurface veins stand out sharply.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    H, W = gray.shape
    roi = gray

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / float(H * W)
        if 0.10 < area_ratio < 0.85:
            x, y, w, h = cv2.boundingRect(largest)
            cx, cy = x + w // 2, y + h // 2
            half_box = int(min(w, h) * 0.32)
            x1, y1 = max(0, cx - half_box), max(0, cy - half_box)
            x2, y2 = min(W, cx + half_box), min(H, cy + half_box)
            if (x2 - x1) > 40 and (y2 - y1) > 40:
                roi = gray[y1:y2, x1:x2]

    roi_resized = cv2.resize(roi, (224, 224))
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(roi_resized)
    return enhanced

class RandomPiBlur:
    """Simulates Pi NoIR lens softness during training so the model generalizes to live Pi scans."""
    def __call__(self, img_pil):
        img_np = np.array(img_pil)
        if np.random.rand() < 0.75:
            k = int(np.random.choice([3, 5, 7, 9]))
            img_np = cv2.GaussianBlur(img_np, (k, k), 0)
        return transforms.functional.to_pil_image(img_np)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    RandomPiBlur(),
    transforms.RandomRotation(12),
    transforms.ColorJitter(brightness=0.25, contrast=0.25),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])