# Smart Leaf Doctor

**Plant Disease Detection Using Leaf Image Processing**

Smart Leaf Doctor is a web application built with Python, OpenCV, PyTorch, and Streamlit. A user uploads a photo of a plant leaf, and the app segments the leaf from the background, estimates the damaged area, classifies the disease using two machine learning models, highlights the area of focus with Grad-CAM, and provides basic treatment guidance. Every scan is saved in a local SQLite database so plant health can be tracked over time.

## Features
* **Leaf Segmentation & Lesion Analysis:** Uses OpenCV (Gaussian blur, Excess-Green + Otsu thresholding, HSV rules, and morphology) to separate the leaf from the background, count spots, and estimate yellow/brown discoloration.
* **Feature Extraction:** Extracts 68 colour, texture (GLCM and LBP), and shape features (HSV/Lab stats, lesion shape, leaf shape).
* **Dual Classification:** Runs a classical ML classifier (RandomForest/SVM) alongside a fine-tuned MobileNetV2 CNN and warns if the two models disagree.
* **Explainability & Reporting:** Generates Grad-CAM heatmaps, assigns a risk level (Low / Medium / High), exports a downloadable PDF report, and supports batch CSV scouting.
* **Scan History:** Saves scans in SQLite to track plant condition over time.

## Project Structure
```text
smart-leaf-doctor/
├── app.py                  # Streamlit web app
├── requirements.txt        # Python dependencies
├── src/
│   ├── segment.py          # Preprocessing, segmentation, lesion count
│   ├── features.py         # Colour, texture, and shape feature extraction
│   ├── classical.py        # RandomForest / SVM classifier
│   ├── model_io.py         # MobileNetV2 model and transforms
│   ├── gradcam.py          # Grad-CAM heatmap generation
│   ├── predictor.py        # Combined diagnosis and risk level
│   ├── evaluation.py       # Accuracy, confusion matrix, charts
│   ├── advice.py           # Treatment and prevention guidance
│   ├── database.py         # SQLite scan history
│   ├── report.py           # PDF report generator
│   └── data_utils.py       # Folder helpers
├── scripts/
│   ├── prepare_data.py     # Download PlantVillage + Rice datasets
│   ├── import_folder.py    # Import custom Kaggle dataset folders
│   └── train.py            # Train and evaluate both models
├── tests/test_core.py      # Unit tests
├── models/                 # Saved models, metrics, and evaluation charts
└── examples/               # Sample leaf images
