import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import models
from vein_pipeline import EVAL_TRANSFORM
from process_pi_image import process_pi_capture

MODEL_PATH = "palm_vein_classifier.pth"
TEST_IMAGE_PATH = "test_palm.jpg"
CONFIDENCE_THRESHOLD = 0.70  # 70% threshold for verified match
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"'{MODEL_PATH}' not found. Run train_base_model.py first.")

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, len(class_names))
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE).eval()
    return model, class_names

def test_image():
    if not os.path.exists(TEST_IMAGE_PATH):
        raise FileNotFoundError(
            f"'{TEST_IMAGE_PATH}' not found! Copy your Pi picture into D:\\PalmVeinCapstone\\ as 'test_palm.jpg'."
        )

    model, class_names = load_trained_model()
    raw_bgr = cv2.imread(TEST_IMAGE_PATH)

    # Run your custom Pi NoIR preprocessing
    enhanced_veins, info = process_pi_capture(raw_bgr, return_debug=True)

    # Convert 1-channel grayscale to 3-channel RGB tensor for ResNet-18
    img_rgb = cv2.cvtColor(enhanced_veins, cv2.COLOR_GRAY2RGB)
    input_tensor = EVAL_TRANSFORM(img_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()

    top5_idx = np.argsort(probs)[::-1][:5]
    best_idx = int(top5_idx[0])
    best_class = class_names[best_idx]
    best_conf = float(probs[best_idx])

    print("\n" + "=" * 52)
    print("SINGLE IMAGE MODEL TEST RESULTS")
    print("=" * 52)
    print(f"Input Image       : {TEST_IMAGE_PATH}")
    print(f"Total Model Classes: {len(class_names)} (Base Kaggle Dataset)")
    print("-" * 52)
    print("Top 5 Closest Matches:")
    for rank, idx in enumerate(top5_idx, start=1):
        print(f"  {rank}. {class_names[idx]:<20} -> {probs[idx]*100:6.2f}%")
    print("-" * 52)

    if best_conf >= CONFIDENCE_THRESHOLD:
        verdict = f"MATCHED: {best_class} ({best_conf*100:.2f}%)"
    else:
        verdict = f"UNRECOGNIZED / NEW USER (Max: {best_conf*100:.2f}% < {CONFIDENCE_THRESHOLD*100:.0f}%)"
    print(f"System Decision   : {verdict}")
    print("=" * 52)

    # Save visual presentation card
    vis_box = raw_bgr.copy()
    x1, y1, x2, y2 = info["crop_box"]
    cv2.rectangle(vis_box, (x1, y1), (x2, y2), (0, 255, 0), 3)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].imshow(cv2.cvtColor(vis_box, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Raw Pi NoIR + ROI Crop")
    axes[0].axis("off")

    axes[1].imshow(enhanced_veins, cmap="gray")
    axes[1].set_title("2. Processed Vein Input (224x224)")
    axes[1].axis("off")

    top_names = [class_names[i] for i in top5_idx][::-1]
    top_vals = [probs[i] * 100 for i in top5_idx][::-1]
    colors = ["#2ecc71" if v >= CONFIDENCE_THRESHOLD * 100 else "#e74c3c" for v in top_vals]
    axes[2].barh(top_names, top_vals, color=colors)
    axes[2].axvline(CONFIDENCE_THRESHOLD * 100, color="black", linestyle="--", label="Threshold (70%)")
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("Confidence (%)")
    axes[2].set_title("3. Model Softmax Output")
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("single_image_prediction.png", dpi=200)
    plt.close(fig)
    print("Saved visual result chart to 'single_image_prediction.png'")

if __name__ == "__main__":
    test_image()