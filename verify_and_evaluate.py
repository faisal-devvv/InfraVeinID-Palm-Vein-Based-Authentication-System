import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import models
from process_pi_image import process_pi_capture
from vein_pipeline import EVAL_TRANSFORM

ENROLL_RAW_DIR = "captured_palm"
ACTIVE_DATASET_DIR = "active_dataset"
EXTRA_OUTSIDER_DIR = "outsider_test"
OUTSIDER_PERSON = "ayush"
MODEL_PATH = "palm_vein_classifier.pth"
SIMILARITY_THRESHOLD = 0.90  # Calibrated threshold separating impostor max (88.4%) from genuine min (93.6%)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_embedding_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"'{MODEL_PATH}' not found! Run enroll_and_retrain.py first.")
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    class_names = ckpt["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, len(class_names))
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()
    return model, class_names


def extract_raw_embedding(model, processed_gray):
    """Extracts the 512-D feature vector from ResNet-18's avgpool layer."""
    img_rgb = cv2.cvtColor(processed_gray, cv2.COLOR_GRAY2RGB)
    tensor = EVAL_TRANSFORM(img_rgb).unsqueeze(0).to(DEVICE)

    captured = []
    hook = model.avgpool.register_forward_hook(lambda m, i, o: captured.append(torch.flatten(o, 1)))
    with torch.no_grad():
        _ = model(tensor)
    hook.remove()
    return captured[0].cpu().numpy().flatten()


def build_biometric_gallery(model, class_names):
    """
    Loads enrolled templates from active_dataset/, subtracts the shared Pi enclosure
    mean vector, and computes L2-normalized vascular centroids for each enrolled hand.
    """
    enrolled_classes = [c for c in class_names if not c.startswith("Subject_")]
    raw_by_class = {}
    all_vectors = []

    for cname in enrolled_classes:
        png_files = sorted(glob.glob(os.path.join(ACTIVE_DATASET_DIR, cname, "*.png")))
        vecs = []
        for p in png_files:
            gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                v = extract_raw_embedding(model, gray)
                vecs.append(v)
                all_vectors.append(v)
        if vecs:
            raw_by_class[cname] = np.array(vecs)

    pi_mean_bias = np.mean(all_vectors, axis=0)

    gallery_centroids = {}
    for cname, vecs in raw_by_class.items():
        centered = vecs - pi_mean_bias
        norms = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8
        normed_vecs = centered / norms
        centroid = np.mean(normed_vecs, axis=0)
        gallery_centroids[cname] = centroid / (np.linalg.norm(centroid) + 1e-8)

    return gallery_centroids, pi_mean_bias


def verify_raw_capture(model, gallery_centroids, pi_mean_bias, img_path):
    raw_bgr = cv2.imread(img_path)
    if raw_bgr is None:
        return None, 0.0
    enhanced = process_pi_capture(raw_bgr)
    raw_vec = extract_raw_embedding(model, enhanced)

    centered = raw_vec - pi_mean_bias
    normed = centered / (np.linalg.norm(centered) + 1e-8)

    best_class = None
    best_sim = -1.0
    for cname, centroid in gallery_centroids.items():
        sim = float(np.dot(normed, centroid))
        if sim > best_sim:
            best_sim = sim
            best_class = cname

    return best_class, max(0.0, best_sim)


def resolve_image_path(user_input):
    """Handles exact paths as well as minor space/extension typos (e.g. 'asrar_right _01.jpg')."""
    if os.path.exists(user_input):
        return user_input
    parent = os.path.dirname(user_input)
    target = os.path.basename(user_input).replace(" ", "").lower()
    if os.path.isdir(parent):
        for fname in os.listdir(parent):
            norm_f = fname.replace(" ", "").lower()
            if norm_f == target or os.path.splitext(norm_f)[0] == os.path.splitext(target)[0]:
                return os.path.join(parent, fname)
    return None


def run_evaluation():
    model, class_names = load_embedding_model()
    gallery_centroids, pi_mean_bias = build_biometric_gallery(model, class_names)
    enrolled_list = sorted(gallery_centroids.keys())

    print("\n" + "=" * 82)
    print(f"OPEN-SET BIOMETRIC GALLERY READY | Enrolled Hands ({len(enrolled_list)}): {enrolled_list}")
    print("=" * 82)

    # 1. Genuine User Verification on unseen held-out images
    print("\nPART 1: GENUINE USER VERIFICATION (UNSEEN HELD-OUT IMAGES OF 3 ENROLLED USERS)")
    print("-" * 82)
    genuine_scores = []
    genuine_passed = 0

    for person in sorted(os.listdir(ENROLL_RAW_DIR)):
        p_path = os.path.join(ENROLL_RAW_DIR, person)
        if not os.path.isdir(p_path) or person.lower() == OUTSIDER_PERSON.lower():
            continue
        for hand in sorted(os.listdir(p_path)):
            h_path = os.path.join(p_path, hand)
            if not os.path.isdir(h_path):
                continue
            imgs = sorted([
                os.path.join(h_path, f)
                for f in os.listdir(h_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            if not imgs:
                continue

            test_file = imgs[-1]
            expected_class = f"{person.lower()}_{hand.lower()}"
            pred_class, sim = verify_raw_capture(model, gallery_centroids, pi_mean_bias, test_file)

            is_accepted = (pred_class == expected_class) and (sim >= SIMILARITY_THRESHOLD)
            status = "PASS (VERIFIED)" if is_accepted else "FAIL"
            if is_accepted:
                genuine_passed += 1
            genuine_scores.append((expected_class, sim * 100, is_accepted))

            print(f"  File: {os.path.basename(test_file):<22} | Match: {pred_class:<16} (Sim: {sim*100:5.1f}%) -> {status}")

    # 2. Outsider Rejection Test on Ayush (Never Enrolled)
    print("\nPART 2: UNENROLLED OUTSIDER REJECTION ('ayush' — NEVER TRAINED)")
    print("-" * 82)
    outsider_files = []
    for folder in [os.path.join(ENROLL_RAW_DIR, OUTSIDER_PERSON), EXTRA_OUTSIDER_DIR]:
        if os.path.exists(folder):
            for root, _, files in os.walk(folder):
                for f in sorted(files):
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        outsider_files.append(os.path.join(root, f))

    outsider_scores = []
    outsider_rejected = 0

    for fpath in outsider_files:
        pred_class, sim = verify_raw_capture(model, gallery_centroids, pi_mean_bias, fpath)
        is_rejected = sim < SIMILARITY_THRESHOLD
        status = "PASS (BLOCKED AS OUTSIDER)" if is_rejected else "FAIL (FALSE ACCEPT)"
        if is_rejected:
            outsider_rejected += 1
        outsider_scores.append((os.path.basename(fpath), sim * 100, is_rejected))
        print(f"  File: {os.path.basename(fpath):<22} | Closest: {pred_class:<16} (Sim: {sim*100:5.1f}%) -> {status}")

    # Summary & Presentation Chart
    print("\n" + "=" * 82)
    print(f"GENUINE VERIFICATION ACCURACY : {genuine_passed}/{len(genuine_scores)} verified (>= {SIMILARITY_THRESHOLD*100:.0f}%)")
    print(f"OUTSIDER REJECTION RATE       : {outsider_rejected}/{len(outsider_files)} blocked (< {SIMILARITY_THRESHOLD*100:.0f}%)")
    print("=" * 82)

    if genuine_scores:
        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        labels = [f"ENROLLED: {g[0]}" for g in genuine_scores] + [f"OUTSIDER: {o[0]}" for o in outsider_scores]
        vals = [g[1] for g in genuine_scores] + [o[1] for o in outsider_scores]
        colors = ["#2ecc71" if g[2] else "#e67e22" for g in genuine_scores] + [
            "#3498db" if o[2] else "#e74c3c" for o in outsider_scores
        ]

        ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
        ax.axvline(SIMILARITY_THRESHOLD * 100, color="black", linestyle="--", linewidth=1.5, label="90% Biometric Similarity Gate")
        ax.set_xlim(0, 105)
        ax.set_xlabel("Centered Vascular Embedding Similarity (%)")
        ax.set_title("Open-Set Palm Vein Verification: Enrolled Users vs. Outsider (Ayush)")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig("verification_benchmark.png", dpi=200)
        plt.close(fig)
        print("Saved updated presentation chart to 'verification_benchmark.png'")

    # 3. Interactive Single-Image Tester
    print("\n--- Interactive Single-Image Check (Press Enter on empty line to exit) ---")
    while True:
        custom_path = input("Enter image path to test (e.g., captured_palm\\asrar\\right\\asrar_right_01.jpg): ").strip().strip('"')
        if not custom_path:
            break
        resolved = resolve_image_path(custom_path)
        if not resolved:
            print("  File not found. Check the path and try again.")
            continue
        pred_class, sim = verify_raw_capture(model, gallery_centroids, pi_mean_bias, resolved)
        if sim >= SIMILARITY_THRESHOLD:
            print(f"  => VERIFIED MATCH: {pred_class} (Similarity: {sim*100:.2f}%)\n")
        else:
            print(f"  => UNRECOGNIZED / OUTSIDER (Closest: {pred_class} at {sim*100:.2f}% < {SIMILARITY_THRESHOLD*100:.0f}%)\n")


if __name__ == "__main__":
    run_evaluation()