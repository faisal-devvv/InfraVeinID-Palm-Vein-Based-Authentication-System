import os
import glob
import re
import time
import shutil
import requests
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
from process_pi_image import process_pi_capture
from vein_pipeline import EVAL_TRANSFORM

st.set_page_config(page_title="Palm Vein Biometric System", layout="wide")

ACTIVE_DATASET_DIR = "active_dataset"
MODEL_PATH = "palm_vein_classifier.pth"
EMPTY_REF_PATH = "empty_box_ref.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.sidebar.header("Hardware & Biometric Gate")
pi_ip = st.sidebar.text_input("Raspberry Pi IP Address", value="10.119.186.17")
sim_threshold = st.sidebar.slider("Biometric Similarity Gate", 0.70, 0.98, 0.88, 0.01)
strictness = st.sidebar.slider("Background Edge Rejection", 1, 5, 2)


def capture_from_pi(ip_addr):
    try:
        resp = requests.get(f"http://{ip_addr}:8000/capture", timeout=10)
        resp.raise_for_status()
        arr = np.frombuffer(resp.content, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as e:
        st.error(f"Raspberry Pi Capture Error: {e}")
        return None


if st.sidebar.button("Test Raspberry Pi Connection"):
    try:
        r = requests.get(f"http://{pi_ip}:8000/", timeout=3)
        st.sidebar.success(f"Connected: {r.text}")
    except Exception as e:
        st.sidebar.error(f"Pi unreachable at {pi_ip}:8000 ({e})")

st.sidebar.divider()
st.sidebar.subheader("Empty-Box Calibration")
if st.sidebar.button("Calibrate Empty Box (No Hand)"):
    ref_bgr = capture_from_pi(pi_ip)
    if ref_bgr is not None:
        cv2.imwrite(EMPTY_REF_PATH, ref_bgr)
        st.sidebar.success("Saved empty-box reference!")

if os.path.exists(EMPTY_REF_PATH):
    st.sidebar.caption("Empty-box reference active.")
    if st.sidebar.button("Clear Empty-Box Reference"):
        os.remove(EMPTY_REF_PATH)
        st.rerun()


def detect_palm_presence(raw_bgr, crop_box, level=2):
    """
    Allows real palms (even under dim 9V battery IR lighting) while blocking:
      1. Dark / IR-OFF frames (mean brightness < 22)
      2. Empty-box ceiling views matching the calibrated empty-box reference
      3. Sharp ceiling fan / wall molding edges in the raw ROI
    """
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = crop_box
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return False, "Invalid sensor ROI"

    roi_mean = float(np.mean(roi))
    if roi_mean < 22.0:
        return False, f"Sensor ROI too dark (brightness: {roi_mean:.0f}/255 — check IR LEDs)"

    # Compare against saved empty-box reference if calibrated
    if os.path.exists(EMPTY_REF_PATH):
        ref_bgr = cv2.imread(EMPTY_REF_PATH)
        if ref_bgr is not None:
            ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
            ref_roi = ref_gray[y1:y2, x1:x2]
            if ref_roi.size > 0:
                cur_small = cv2.resize(roi, (64, 64)).astype(np.float32)
                ref_small = cv2.resize(ref_roi, (64, 64)).astype(np.float32)
                cur_norm = cur_small - np.mean(cur_small)
                ref_norm = ref_small - np.mean(ref_small)
                denom = (np.linalg.norm(cur_norm) * np.linalg.norm(ref_norm)) + 1e-8
                corr = float(np.sum(cur_norm * ref_norm) / denom)
                if corr > 0.78:
                    return False, f"Empty enclosure detected (matches empty-box view: {corr * 100:.0f}%)"

    # Real IR palm skin is soft/diffuse; ceiling fans & wall molding have sharp gradients
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edge_p95 = float(np.percentile(grad_mag, 95))
    max_allowed_edge = 48.0 - (level * 5.0)  # 38.0 at level 2 (palms are ~8–22)

    if edge_p95 > max_allowed_edge:
        return False, f"Sharp background structure detected (edge score: {edge_p95:.1f} > {max_allowed_edge:.0f})"

    return True, f"Palm detected (brightness: {roi_mean:.0f}, edge score: {edge_p95:.1f})"


def build_model(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model.to(DEVICE)


def extract_raw_embedding(model, processed_gray):
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    norm_gray = clahe.apply(processed_gray)
    img_rgb = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2RGB)
    tensor = EVAL_TRANSFORM(img_rgb).unsqueeze(0).to(DEVICE)

    captured = []
    hook = model.avgpool.register_forward_hook(lambda m, i, o: captured.append(torch.flatten(o, 1)))
    with torch.no_grad():
        _ = model(tensor)
    hook.remove()
    return captured[0].cpu().numpy().flatten()


@st.cache_resource
def load_model_and_gallery(model_mtime, enrolled_signature):
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    class_names = ckpt["class_names"]

    model = build_model(len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    enrolled_folders = sorted([
        d for d in os.listdir(ACTIVE_DATASET_DIR)
        if os.path.isdir(os.path.join(ACTIVE_DATASET_DIR, d)) and not d.startswith("Subject_")
    ])

    raw_by_class = {}
    class_means = []

    for cname in enrolled_folders:
        png_files = sorted(glob.glob(os.path.join(ACTIVE_DATASET_DIR, cname, "*.png")))
        vecs = []
        for p in png_files:
            gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                vecs.append(extract_raw_embedding(model, gray))
        if vecs:
            arr = np.array(vecs)
            raw_by_class[cname] = arr
            class_means.append(np.mean(arr, axis=0))

    if not class_means:
        return model, {}, None

    pi_mean_bias = np.mean(class_means, axis=0)

    gallery = {}
    for cname, vecs in raw_by_class.items():
        centered = vecs - pi_mean_bias
        norms = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8
        normed_vecs = centered / norms
        centroid = np.mean(normed_vecs, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        gallery[cname] = {
            "centroid": centroid,
            "templates": normed_vecs,
        }

    return model, gallery, pi_mean_bias


def match_palm_embedding(model, gallery, pi_mean_bias, enhanced_gray):
    raw_vec = extract_raw_embedding(model, enhanced_gray)
    centered = raw_vec - pi_mean_bias
    normed = centered / (np.linalg.norm(centered) + 1e-8)

    scores = []
    for cname, entry in gallery.items():
        centroid_sim = float(np.dot(normed, entry["centroid"]))
        best_template_sim = float(np.max(entry["templates"] @ normed))
        combined_sim = max(0.0, 0.5 * centroid_sim + 0.5 * best_template_sim)
        scores.append((cname, combined_sim))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[0]


# ---------------------------------------------------------
# STREAMLIT LIVE AUTHENTICATION & ENROLLMENT DASHBOARD
# ---------------------------------------------------------
st.title("Contactless NIR Palm Vein Biometric Authentication")

if not os.path.exists(MODEL_PATH):
    st.error("Model file 'palm_vein_classifier.pth' not found!")
    st.stop()

enrolled_folders = sorted([
    d for d in os.listdir(ACTIVE_DATASET_DIR)
    if os.path.isdir(os.path.join(ACTIVE_DATASET_DIR, d)) and not d.startswith("Subject_")
])
gallery_sig = tuple((d, len(os.listdir(os.path.join(ACTIVE_DATASET_DIR, d)))) for d in enrolled_folders)
model, gallery, pi_mean_bias = load_model_and_gallery(os.path.getmtime(MODEL_PATH), gallery_sig)

st.info(
    f"**Enrolled Biometric Gallery ({len(gallery)} Hands):** "
    f"{', '.join(sorted(gallery.keys())) if gallery else 'None yet'}"
)

tab1, tab2 = st.tabs([
    "1. Live Palm Vein Authentication",
    "2. Live New User Enrollment & Gallery Management"
])

with tab1:
    st.subheader("Real-Time Identity Verification")
    c_btn1, c_btn2 = st.columns(2)

    with c_btn1:
        if st.button("Scan Live Hand from Raspberry Pi", type="primary"):
            captured = capture_from_pi(pi_ip)
            if captured is not None:
                st.session_state["last_scan_bgr"] = captured

    with c_btn2:
        up_test = st.file_uploader("Or test a saved capture file", type=["jpg", "jpeg", "png"], key="live_test_up")
        if up_test is not None:
            arr = np.frombuffer(up_test.read(), np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is not None:
                st.session_state["last_scan_bgr"] = decoded

    if "last_scan_bgr" in st.session_state and gallery:
        raw_bgr = st.session_state["last_scan_bgr"]
        enhanced, info = process_pi_capture(raw_bgr, return_debug=True)
        x1, y1, x2, y2 = info["crop_box"]

        palm_present, presence_msg = detect_palm_presence(raw_bgr, info["crop_box"], strictness)

        if not palm_present:
            vis = raw_bgr.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            col1, col2 = st.columns([1.2, 1.5])
            col1.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Raw Capture (No Palm Detected)")
            with col2:
                st.warning(
                    f"**NO PALM DETECTED IN FRONT OF CAMERA**\n\n"
                    f"Reason: {presence_msg}\n\n"
                    "No biometric matching was performed. Place a palm over the enclosure and scan again."
                )
        else:
            best_user, best_sim = match_palm_embedding(model, gallery, pi_mean_bias, enhanced)
            vis = raw_bgr.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)

            col1, col2, col3 = st.columns([1.2, 1, 1.3])
            col1.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption=f"1. Raw Pi NoIR Capture ({presence_msg})")
            col2.image(enhanced, caption="2. Extracted Subsurface Veins (224x224)")

            with col3:
                st.markdown("### Verification Result")
                st.metric(
                    label="Highest Biometric Match",
                    value=best_user,
                    delta=f"{best_sim * 100:.2f}% Similarity",
                    delta_color="off"
                )

                st.divider()
                if best_sim >= sim_threshold:
                    st.success(f"ACCESS GRANTED: {best_user}\n(Similarity: {best_sim * 100:.2f}% >= {sim_threshold * 100:.0f}%)")
                else:
                    st.error(f"ACCESS DENIED / UNRECOGNIZED\n(Highest Match: {best_user} at {best_sim * 100:.2f}% < {sim_threshold * 100:.0f}%)")

with tab2:
    st.subheader("Enroll a New User Live (Zero-Drift Instant Embedding)")
    raw_label = st.text_input("Enter User & Hand Label (e.g., ayush_right):").strip().lower()
    clean_label = re.sub(r"[^a-z0-9_-]+", "_", raw_label).strip("_")

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        if st.button("Capture Enrollment Sample from Pi"):
            if not clean_label:
                st.error("Enter a label like 'ayush_right' first.")
            else:
                raw_bgr = capture_from_pi(pi_ip)
                if raw_bgr is not None:
                    enhanced, info = process_pi_capture(raw_bgr, return_debug=True)
                    palm_present, presence_msg = detect_palm_presence(raw_bgr, info["crop_box"], strictness)

                    if not palm_present:
                        st.warning(f"Capture skipped — {presence_msg}. Place your palm over the sensor first.")
                    else:
                        user_dir = os.path.join(ACTIVE_DATASET_DIR, clean_label)
                        os.makedirs(user_dir, exist_ok=True)
                        count = len(os.listdir(user_dir)) + 1
                        cv2.imwrite(os.path.join(user_dir, f"live_{count:02d}.png"), enhanced)

                        vis = raw_bgr.copy()
                        x1, y1, x2, y2 = info["crop_box"]
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption=f"Saved {clean_label} sample #{count}", width=340)
                        st.success(f"Saved sample #{count} for '{clean_label}'. Capture 4–5 samples.")

        if st.button("Refresh Biometric Gallery Now", type="primary"):
            st.cache_resource.clear()
            st.success("Biometric gallery updated with equal-weighted embeddings!")
            time.sleep(0.5)
            st.rerun()

    with col_e2:
        st.markdown("### Manage Enrolled Hands")
        if enrolled_folders:
            del_target = st.selectbox("Select enrolled hand to remove:", enrolled_folders)
            if st.button("Remove Selected Hand"):
                shutil.rmtree(os.path.join(ACTIVE_DATASET_DIR, del_target))
                st.cache_resource.clear()
                st.warning(f"Removed '{del_target}' from gallery.")
                time.sleep(0.5)
                st.rerun()
        else:
            st.write("No live users enrolled yet.")