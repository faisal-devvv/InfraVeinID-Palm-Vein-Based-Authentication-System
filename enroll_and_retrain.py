import os
import glob
import time
import shutil
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from process_pi_image import process_pi_capture

ENROLL_RAW_DIR = "captured_palm"
ACTIVE_DATASET_DIR = "active_dataset"
MODEL_PATH = "palm_vein_classifier.pth"
OUTSIDER_PERSON = "ayush"  # Excluded from training; used strictly as the outsider test
EPOCHS = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RETRAIN_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ColorJitter(brightness=0.20, contrast=0.20),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class PalmTrainDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img_rgb), self.labels[idx]

def build_model(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model.to(DEVICE)

def prepare_enrolled_users():
    """
    Preprocesses and enrolls asrar, bhuvnesh, and surendra into active_dataset/
    (holding out the last image _05 per hand for unseen verification testing)
    while leaving ayush completely out of the enrolled database.
    """
    if not os.path.exists(ENROLL_RAW_DIR):
        raise FileNotFoundError(f"Folder '{ENROLL_RAW_DIR}' not found inside D:\\PalmVeinCapstone\\!")

    # Clean any previous non-Kaggle classes so only the 3 chosen people are enrolled
    for folder in os.listdir(ACTIVE_DATASET_DIR):
        full_p = os.path.join(ACTIVE_DATASET_DIR, folder)
        if os.path.isdir(full_p) and not folder.startswith("Subject_"):
            shutil.rmtree(full_p)

    enrolled_summary = []
    for person in sorted(os.listdir(ENROLL_RAW_DIR)):
        person_path = os.path.join(ENROLL_RAW_DIR, person)
        if not os.path.isdir(person_path):
            continue
        if person.lower() == OUTSIDER_PERSON.lower():
            continue

        for hand in sorted(os.listdir(person_path)):
            hand_path = os.path.join(person_path, hand)
            if not os.path.isdir(hand_path):
                continue

            imgs = sorted([
                os.path.join(hand_path, f)
                for f in os.listdir(hand_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            if not imgs:
                continue

            # Enroll _01 to _04 in the database; hold out _05 for unseen evaluation
            train_imgs = imgs[:-1] if len(imgs) >= 3 else imgs
            held_out = os.path.basename(imgs[-1]) if len(imgs) >= 3 else "None"

            class_name = f"{person.lower()}_{hand.lower()}"
            out_dir = os.path.join(ACTIVE_DATASET_DIR, class_name)
            os.makedirs(out_dir, exist_ok=True)

            for idx, img_path in enumerate(train_imgs, start=1):
                raw_bgr = cv2.imread(img_path)
                if raw_bgr is not None:
                    enhanced = process_pi_capture(raw_bgr)
                    cv2.imwrite(os.path.join(out_dir, f"enroll_{idx:02d}.png"), enhanced)

            enrolled_summary.append((class_name, len(train_imgs), held_out))

    if not enrolled_summary:
        raise RuntimeError("No valid <person>/<left|right> folders found inside 'captured_palm/'.")

    print("\n" + "=" * 70)
    print(f"ENROLLMENT DATABASE SUMMARY (Excluded Outsider: '{OUTSIDER_PERSON}')")
    print("=" * 70)
    for cname, n_train, held in enrolled_summary:
        print(f"  Enrolled Class: {cname:<16} | Database Imgs: {n_train} | Held-Out Test: {held}")
    print("=" * 70)

def incremental_retrain():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Base model '{MODEL_PATH}' not found! Run train_base_model.py first.")

    prepare_enrolled_users()

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    old_classes = checkpoint["class_names"]
    old_state = checkpoint["model_state"]

    new_classes = sorted([
        d for d in os.listdir(ACTIVE_DATASET_DIR)
        if os.path.isdir(os.path.join(ACTIVE_DATASET_DIR, d))
    ])

    model = build_model(len(new_classes))
    new_state = model.state_dict()

    # Preserve pretrained backbone weights and prior class weights
    for k, v in old_state.items():
        if not k.startswith("fc.1."):
            new_state[k] = v
    for idx, cname in enumerate(old_classes):
        if cname in new_classes:
            new_idx = new_classes.index(cname)
            new_state["fc.1.weight"][new_idx] = old_state["fc.1.weight"][idx]
            new_state["fc.1.bias"][new_idx] = old_state["fc.1.bias"][idx]
    model.load_state_dict(new_state)

    # Fine-tune upper residual block (layer4) + classification head (fc)
    for name, param in model.named_parameters():
        param.requires_grad = ("layer4" in name or "fc" in name)

    paths, labels = [], []
    for idx, cname in enumerate(new_classes):
        class_imgs = sorted(glob.glob(os.path.join(ACTIVE_DATASET_DIR, cname, "*.png")))
        if not class_imgs:
            continue
        # Balance the 4 enrolled images per hand to 16 augmented samples per epoch
        balanced = list(class_imgs)
        while len(balanced) < 16:
            balanced.extend(class_imgs)
        balanced = balanced[:max(16, len(class_imgs))]

        for p in balanced:
            paths.append(p)
            labels.append(idx)

    loader = DataLoader(PalmTrainDataset(paths, labels, RETRAIN_TRANSFORM), batch_size=16, shuffle=True)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4)
    criterion = nn.CrossEntropyLoss()

    enrolled_only = [c for c in new_classes if not c.startswith("Subject_")]
    print(f"\nFine-tuning ResNet-18 on {len(new_classes)} total classes (30 Base + {len(enrolled_only)} Enrolled)...")
    start = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        print(f"  Epoch [{ep:02d}/{EPOCHS:02d}] - Loss: {running_loss / len(paths):.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "class_names": new_classes
    }, MODEL_PATH)

    print("\n" + "=" * 70)
    print(f"RETRAINING COMPLETE in {time.time() - start:.1f}s")
    print(f"Active Enrolled Classes ({len(enrolled_only)}): {enrolled_only}")
    print("=" * 70)

if __name__ == "__main__":
    incremental_retrain()