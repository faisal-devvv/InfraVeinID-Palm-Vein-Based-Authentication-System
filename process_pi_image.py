import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def process_pi_capture(img_bgr, return_debug=False):
    """
    Refined preprocessing for your Pi NoIR + Enclosure IR setup:
    1. Denoises raw sensor grain without hard-clipping highlights.
    2. Crops strictly inside the clean central palm area (excluding enclosure walls,
       finger webs, and the bottom white glare strip).
    3. Applies smooth divisive illumination flattening to remove the LED hotspot.
    4. Applies CLAHE contrast stretching + gentle unsharp masking at 224x224.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # Locate the illuminated cutout window inside the dark enclosure
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(largest)
        # Tight central palm crop: avoids bottom white glare strip and right-side fingers
        x1 = int(bx + 0.05 * bw)
        x2 = int(bx + 0.48 * bw)
        y1 = int(by + 0.14 * bh)
        y2 = int(by + 0.66 * bh)
    else:
        x1, x2 = int(0.16 * W), int(0.42 * W)
        y1, y2 = int(0.30 * H), int(0.60 * H)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, max(x1 + 50, x2)), min(H, max(y1 + 50, y2))
    roi = denoised[y1:y2, x1:x2]

    # Smooth Illumination Flattening (removes LED hotspot without flat-oval artifacts)
    bg_illumination = cv2.GaussianBlur(roi, (0, 0), sigmaX=35)
    bg_illumination = np.maximum(bg_illumination, 1)
    flat = cv2.divide(roi, bg_illumination, scale=128)

    # Resize to 224x224 + CLAHE + Gentle Vein Sharpening
    roi_224 = cv2.resize(flat, (224, 224), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    veins_clahe = clahe.apply(roi_224)

    blur_soft = cv2.GaussianBlur(veins_clahe, (0, 0), sigmaX=3)
    enhanced_veins = cv2.addWeighted(veins_clahe, 1.45, blur_soft, -0.45, 0)

    if return_debug:
        debug_info = {
            "crop_box": (x1, y1, x2, y2),
            "raw_roi": cv2.resize(roi, (224, 224)),
            "flattened": roi_224,
            "enhanced": enhanced_veins,
        }
        return enhanced_veins, debug_info

    return enhanced_veins

if __name__ == "__main__":
    input_path = "test_palm.jpg"
    if not os.path.exists(input_path):
        raise FileNotFoundError("Save your captured Pi image as 'test_palm.jpg' first!")

    raw_bgr = cv2.imread(input_path)
    enhanced, info = process_pi_capture(raw_bgr, return_debug=True)
    cv2.imwrite("processed_test_palm.png", enhanced)

    vis_box = raw_bgr.copy()
    x1, y1, x2, y2 = info["crop_box"]
    cv2.rectangle(vis_box, (x1, y1), (x2, y2), (0, 255, 0), 3)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].imshow(cv2.cvtColor(vis_box, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Raw Pi Capture + Tight Palm ROI")
    axes[0].axis("off")

    axes[1].imshow(info["raw_roi"], cmap="gray")
    axes[1].set_title("2. Clean Palm Center")
    axes[1].axis("off")

    axes[2].imshow(info["flattened"], cmap="gray")
    axes[2].set_title("3. Smooth Illumination")
    axes[2].axis("off")

    axes[3].imshow(enhanced, cmap="gray")
    axes[3].set_title("4. CLAHE + Sharpened Veins")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig("pi_processing_result.png", dpi=200)
    plt.close(fig)
    print("Updated 'pi_processing_result.png' successfully!")