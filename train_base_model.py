import os
import glob
import shutil
from collections import defaultdict
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from vein_pipeline import preprocess_palm_vein, TRAIN_TRANSFORM, EVAL_TRANSFORM

KAGGLE_RAW_DIR = "kaggle_raw"
ACTIVE_DATASET_DIR = "active_dataset"
MODEL_PATH = "palm_vein_classifier.pth"

EPOCHS = 18
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PalmDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img_tensor = self.transform(img_rgb)
        return img_tensor, self.labels[idx]

def prepare_sash_vpv_raw():
    """
    Pairs Raw-Session-1 and Raw-Session-2 for each (Subject, Left/Right) hand,
    applies ROI + CLAHE preprocessing to every raw image, and saves to active_dataset/.
    """
    if os.path.exists(ACTIVE_DATASET_DIR):
        shutil.rmtree(ACTIVE_DATASET_DIR)
    os.makedirs(ACTIVE_DATASET_DIR, exist_ok=True)

    session_dirs = []
    for root, dirs, _ in os.walk(KAGGLE_RAW_DIR):
        for d in dirs:
            if d in ("Raw-Session-1", "Raw-Session-2"):
                session_dirs.append(os.path.join(root, d))

    if not session_dirs:
        raise RuntimeError(
            f"Could not find 'Raw-Session-1' or 'Raw-Session-2' inside '{KAGGLE_RAW_DIR}'. "
            "Make sure the Kaggle zip is extracted into kaggle_raw."
        )

    grouped_images = defaultdict(list)
    for s_dir in sorted(session_dirs):
        for subj_id in sorted(os.listdir(s_dir)):
            subj_path = os.path.join(s_dir, subj_id)
            if not os.path.isdir(subj_path):
                continue
            for hand in ("Left", "Right"):
                hand_path = os.path.join(subj_path, hand)
                if not os.path.isdir(hand_path):
                    continue
                imgs = sorted([
                    os.path.join(hand_path, f)
                    for f in os.listdir(hand_path)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
                ])
                if imgs:
                    class_name = f"Subject_{subj_id}_{hand}"
                    grouped_images[class_name].extend(imgs)

    if not grouped_images:
        raise RuntimeError("No palm images found inside Raw-Session-1 / Raw-Session-2 subfolders.")

    print(f"Found {len(grouped_images)} palm identities across Raw-Session-1 & Raw-Session-2.")
    preview_saved = False

    for class_name, img_list in sorted(grouped_images.items()):
        out_dir = os.path.join(ACTIVE_DATASET_DIR, class_name)
        os.makedirs(out_dir, exist_ok=True)
        for idx, img_path in enumerate(img_list, start=1):
            raw_img = cv2.imread(img_path)
            if raw_img is not None:
                enhanced = preprocess_palm_vein(raw_img)
                cv2.imwrite(os.path.join(out_dir, f"img_{idx:02d}.png"), enhanced)

                if not preview_saved:
                    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
                    ax[0].imshow(cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB))
                    ax[0].set_title("1. Raw NIR Input")
                    ax[0].axis("off")
                    ax[1].imshow(enhanced, cmap="gray")
                    ax[1].set_title("2. ROI Cropped + CLAHE Veins")
                    ax[1].axis("off")
                    plt.tight_layout()
                    plt.savefig("preprocessing_preview.png", dpi=200)
                    plt.close(fig)
                    preview_saved = True

    print(f"Preprocessed all raw images into '{ACTIVE_DATASET_DIR}/' and saved 'preprocessing_preview.png'.")

def build_classifier(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model.to(DEVICE)

def train_base():
    prepare_sash_vpv_raw()

    class_names = sorted([
        d for d in os.listdir(ACTIVE_DATASET_DIR)
        if os.path.isdir(os.path.join(ACTIVE_DATASET_DIR, d))
    ])
    paths, labels = [], []
    for label_idx, cname in enumerate(class_names):
        for p in sorted(glob.glob(os.path.join(ACTIVE_DATASET_DIR, cname, "*.png"))):
            paths.append(p)
            labels.append(label_idx)

    X_train, X_val, y_train, y_val = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=42
    )

    train_loader = DataLoader(PalmDataset(X_train, y_train, TRAIN_TRANSFORM), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(PalmDataset(X_val, y_val, EVAL_TRANSFORM), batch_size=BATCH_SIZE, shuffle=False)

    model = build_classifier(len(class_names))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    train_losses, val_accs = [], []
    print(f"\nTraining ResNet-18 on {len(class_names)} classes ({len(X_train)} train, {len(X_val)} validation images)...")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(X_train)
        train_losses.append(epoch_loss)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                out = model(imgs.to(DEVICE))
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                trues.extend(lbls.numpy())

        acc = accuracy_score(trues, preds)
        val_accs.append(acc * 100)
        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] - Loss: {epoch_loss:.4f} | Validation Accuracy: {acc*100:.2f}%")

    torch.save({
        "model_state": model.state_dict(),
        "class_names": class_names
    }, MODEL_PATH)
    print(f"\nSaved base trained model to '{MODEL_PATH}'!")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(range(1, EPOCHS + 1), train_losses, marker="o")
    ax[0].set_title("Training Loss (With Pi Blur Augmentation)")
    ax[0].set_xlabel("Epoch")
    ax[1].plot(range(1, EPOCHS + 1), val_accs, marker="o", color="green")
    ax[1].set_title(f"Validation Accuracy (Final: {val_accs[-1]:.1f}%)")
    ax[1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig("base_training_metrics.png", dpi=200)
    plt.close(fig)
    print("Saved training plot to 'base_training_metrics.png'")

if __name__ == "__main__":
    train_base()