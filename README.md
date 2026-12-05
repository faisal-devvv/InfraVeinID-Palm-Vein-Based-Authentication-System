I’m reviewing the project scripts and existing dataset notes so the README matches the implementation, commands, and outputs accurately.

Read , lines 1 to 240
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\train_base_model.py",
  "view_range": [
    1,
    240
  ]
}

Read , lines 1 to 220
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\demo_app.py",
  "view_range": [
    1,
    220
  ]
}

Read , lines 1 to 220
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\enroll_and_retrain.py",
  "view_range": [
    1,
    220
  ]
}

Read , lines 1 to 220
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\verify_and_evaluate.py",
  "view_range": [
    1,
    220
  ]
}

Read , lines 1 to 220
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\vein_pipeline.py",
  "view_range": [
    1,
    220
  ]
}

Read , lines 1 to 200
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\kaggle_raw\\DATASET_README.md",
  "view_range": [
    1,
    200
  ]
}

Read , lines 1 to 220
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\process_pi_image.py",
  "view_range": [
    1,
    220
  ]
}

Read , lines 1 to 220
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\test_single_image.py",
  "view_range": [
    1,
    220
  ]
}

Read , lines 220 to 440
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\demo_app.py",
  "view_range": [
    220,
    440
  ]
}

Read , lines 1 to 100
Completed with input: {
  "path": "C:\\Users\\faisa\\Downloads\\NEW\\PalmVeinCapstone - Copy\\.gitignore",
  "view_range": [
    1,
    100
  ]
}

Find files matching `*{requirements,README,pyproject,environment,setup}*`

# Palm Vein Biometric Authentication System

A contactless palm-vein recognition system that uses near-infrared (NIR) images, image preprocessing, and a ResNet-18 deep-learning model for identity verification.

The project combines a Kaggle palm-vein dataset with images captured using a Raspberry Pi NoIR camera. It supports base model training, incremental enrollment, live authentication, outsider rejection, and gallery management through a Streamlit interface.

---

## Features

- Palm vein preprocessing with ROI extraction and CLAHE enhancement
- Base identity classification using ResNet-18
- Raspberry Pi NoIR live image capture
- Incremental enrollment of new users
- 512-dimensional vascular feature embeddings
- Similarity-based open-set verification
- Empty-box calibration and palm-presence detection
- Outsider or unrecognized-user rejection
- Live Streamlit authentication dashboard
- Visualization of preprocessing and evaluation results

---

## Project Structure

```text
PalmVeinCapstone/
├── active_dataset/
├── captured_palm/
├── kaggle_raw/
├── outsider_test/
├── demo_app.py
├── enroll_and_retrain.py
├── palm_vein_classifier.pth
├── process_pi_image.py
├── train_base_model.py
├── test_single_image.py
├── vein_pipeline.py
├── verify_and_evaluate.py
├── base_training_metrics.png
├── empty_box_ref.png
├── pi_processing_result.png
├── preprocessing_preview.png
├── processed_test_palm.png
├── single_image_prediction.png
├── verification_benchmark.png
└── test_palm.jpg
```

---

## System Requirements

- Windows or Linux
- Python 3.9 or later
- NVIDIA GPU recommended, but CPU is supported
- Raspberry Pi with NoIR camera for live capture
- NIR LED illumination
- Internet access to download the Kaggle dataset

---

## Python Dependencies

Install the required packages:

```bash
pip install opencv-python numpy matplotlib torch torchvision streamlit requests scikit-learn
```

---

## Dataset Setup

### Kaggle Dataset

Place the extracted Kaggle palm-vein dataset inside:

```text
kaggle_raw/
```

The training script searches for `Raw-Session-1` and `Raw-Session-2` directories.

Expected capture structure:

```text
kaggle_raw/
└── SASH-VPV(Sample)/
    └── Raw-Session-1/
        └── subject_id/
            ├── Left/
            └── Right/
```

### Raspberry Pi Captures

Store live enrollment images using the following structure:

```text
captured_palm/
├── person_name/
│   ├── left/
│   └── right/
└── another_person/
    ├── left/
    └── right/
```

Example:

```text
captured_palm/asrar/right/asrar_right_01.jpg
captured_palm/asrar/right/asrar_right_02.jpg
```

---

## Installation

Clone or download the project, open a terminal in the project directory, and install dependencies:

```bash
cd PalmVeinCapstone
pip install -r requirements.txt
```

If `requirements.txt` is unavailable, install the dependencies manually:

```bash
pip install opencv-python numpy matplotlib torch torchvision streamlit requests scikit-learn
```

---

## Training and Usage

### 1. Train the Base Model

```bash
python train_base_model.py
```

This command:

- Reads the Kaggle raw dataset
- Applies palm preprocessing
- Creates the `active_dataset` directory
- Splits images into training and validation sets
- Trains a ResNet-18 classifier
- Saves `palm_vein_classifier.pth`
- Generates `base_training_metrics.png`
- Generates `preprocessing_preview.png`

---

### 2. Process a Single Pi Capture

Place a captured image in the project directory as:

```text
test_palm.jpg
```

Run:

```bash
python process_pi_image.py
```

This generates:

- `processed_test_palm.png`
- `pi_processing_result.png`

---

### 3. Test a Single Captured Image

```bash
python test_single_image.py
```

The script:

- Processes `test_palm.jpg`
- Generates the top five model predictions
- Applies a confidence threshold
- Saves `single_image_prediction.png`

---

### 4. Enroll and Retrain Users

```bash
python enroll_and_retrain.py
```

The script:

- Preprocesses Raspberry Pi enrollment images
- Removes previous live-user folders from `active_dataset`
- Preserves the Kaggle base classes
- Incrementally retrains the model
- Creates or updates the live biometric gallery
- Saves the retrained `palm_vein_classifier.pth`

---

### 5. Run Verification Evaluation

```bash
python verify_and_evaluate.py
```

This evaluates:

- Genuine enrolled-user verification
- Unenrolled outsider rejection
- Held-out palm captures
- Similarity-threshold performance
- Interactive single-image testing

It generates:

```text
verification_benchmark.png
```

---

### 6. Launch the Live Streamlit Application

```bash
streamlit run demo_app.py
```

Open the address shown in the terminal, usually:

```text
http://localhost:8501
```

---

## Raspberry Pi Setup

The application expects a Raspberry Pi HTTP server to expose:

```text
http://<RASPBERRY_PI_IP>:8000/
http://<RASPBERRY_PI_IP>:8000/capture
```

In the Streamlit sidebar:

1. Enter the Raspberry Pi IP address.
2. Test the Raspberry Pi connection.
3. Calibrate an empty box.
4. Adjust the similarity gate.
5. Adjust background-edge strictness.

The live capture endpoint must return a JPEG or PNG image as HTTP response data.

---

## Image Processing Pipeline

### Kaggle Processing

The base pipeline:

1. Converts the image to grayscale
2. Applies Gaussian denoising
3. Uses Otsu thresholding
4. Finds the largest illuminated region
5. Extracts a central palm ROI
6. Resizes the image to 224 × 224
7. Applies CLAHE for vein contrast enhancement

### Raspberry Pi Processing

The live pipeline:

1. Converts the capture to grayscale
2. Applies Gaussian denoising
3. Locates the illuminated enclosure region
4. Crops the central palm area
5. Removes illumination hotspots
6. Resizes to 224 × 224
7. Applies CLAHE
8. Sharpens the visible vein pattern

---

## Verification Method

The system extracts an embedding vector from the ResNet-18 average-pooling layer.

Each enrolled palm:

- Has multiple normalized template embeddings
- Uses a normalized centroid
- Is compared using cosine similarity
- Is accepted only when similarity exceeds the configured threshold

A captured palm can also be rejected as an unknown outsider when no enrolled template crosses the similarity threshold.

---

## Default Configuration

| Setting | Default |
|---|---|
| Base training epochs | 18 |
| Retraining epochs | 16 |
| Batch size | 16 |
| Base learning rate | 0.0003 |
| Retraining learning rate | 0.0005 |
| Verification similarity threshold | 90% |
| Live similarity gate | 88% |
| Image size | 224 × 224 |
| Embedding dimension | 512 |

---

## Generated Outputs

- `base_training_metrics.png` – Training loss and validation accuracy
- `preprocessing_preview.png` – Raw image versus processed vein ROI
- `pi_processing_result.png` – Raspberry Pi preprocessing stages
- `processed_test_palm.png` – Processed test image
- `single_image_prediction.png` – Model prediction visualization
- `verification_benchmark.png` – Genuine-user and outsider comparison
- `palm_vein_classifier.pth` – Trained PyTorch model and class names
- `empty_box_ref.png` – Empty enclosure calibration reference

---

## Troubleshooting

### Model file not found

Run:

```bash
python train_base_model.py
```

Then, if enrollment is required:

```bash
python enroll_and_retrain.py
```

### Raspberry Pi not reachable

- Ensure both devices are on the same network.
- Verify the Raspberry Pi IP address.
- Confirm port `8000` is available.
- Test the endpoint using a browser or HTTP client.

### No palm detected

- Check IR LED power and wiring.
- Place the hand clearly inside the enclosure.
- Calibrate the empty box.
- Increase or decrease the background-edge strictness.
- Ensure the sensor is not covered or saturated.

### Low verification accuracy

- Capture at least four to five samples per hand.
- Use consistent hand orientation and distance.
- Avoid strong external lighting.
- Use the same preprocessing settings during enrollment and testing.
- Calibrate an empty-box reference for live capture.

---

## Security and Privacy Notice

Palm-vein data is personal biometric information. Before deploying this project:

- Obtain informed consent from enrolled users
- Store biometric embeddings securely
- Restrict access to image and model directories
- Avoid logging raw palm images unnecessarily
- Establish deletion and retention policies
- Add authentication and authorization before production use

This repository is suitable for academic demonstration and controlled prototype testing.

---

## License

The licensing terms for the project should be added by the project owner. The accompanying SASH-VPV dataset description is distributed under the Creative Commons Attribution 4.0 license.
