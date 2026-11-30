# SignatureAI – Handwritten Signature Verification

An offline handwritten signature verification system using a **Siamese Convolutional Neural Network (CNN)** and **Contrastive Loss**.

## Project Overview

SignatureAI compares two handwritten signature images and predicts whether they are from the same writer or are forged/different.

The system uses deep learning to extract signature features, generate embeddings, and calculate the Euclidean distance between two signatures.

## Key Features

- Compare two handwritten signature images.
- Siamese CNN architecture with shared weights.
- Contrastive Loss for similarity learning.
- Image preprocessing using OpenCV.
- Euclidean distance-based verification.
- Interactive web interface built with Gradio.
- Deployable as a web application.

## Technology Stack

- Python
- TensorFlow / Keras
- Convolutional Neural Network (CNN)
- Siamese Network
- Contrastive Loss
- OpenCV
- NumPy
- Gradio

## Model Details

| Parameter | Value |
|---|---|
| Model | Siamese CNN |
| Input image size | 128 × 128 |
| Embedding dimension | 128 |
| Loss function | Contrastive Loss |
| Optimizer | Adam |
| Decision threshold | 0.56034 |

## Test Results

| Metric | Score |
|---|---:|
| Accuracy | 80.87% |
| Precision | 78.70% |
| Recall | 84.66% |
| F1-score | 81.57% |
| ROC-AUC | 88.80% |

*Results are from the held-out test pairs using the threshold selected on the validation set.*

## Project Structure

```text
SignatureAI/
├── app.py
├── best_siamese_model.keras
├── requirements.txt
└── README.md
```

## Run Locally

1. Clone this repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd signature-verification-system
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the application:

```bash
python app.py
```

4. Open the local Gradio URL shown in your terminal.

## How It Works

1. Upload two signature images.
2. The images are converted to grayscale and resized to 128 × 128 pixels.
3. The Siamese CNN generates feature embeddings for both images.
4. Euclidean distance measures the difference between the embeddings.
5. The validation-selected threshold determines the prediction.

## Important Note

This project performs **pairwise signature comparison**. It does not authenticate a single signature without a reference signature.

## Author

**Keshav Kumar**

B.Tech – Information Technology

Haldia Institute of Technology
