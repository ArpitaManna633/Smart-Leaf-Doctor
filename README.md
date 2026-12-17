# Smart Leaf Doctor

**Project 4: Smart Agriculture – Plant Disease Detection Using Leaf Image Processing**

A farmer uploads a photo of a leaf. The system separates the leaf from the background, measures the damage, names the disease with **two different methods**, explains its decision, and gives treatment advice. Every scan is saved so a plant can be tracked over time.

---

## 1. Step-by-step: how to run it

You need **Python 3.10 or newer** (check with `python --version`). Open a terminal (Command Prompt or PowerShell on Windows, Terminal on Mac) and go into this folder.

### Step 1. Go to the project folder
```
cd smart-leaf-doctor
```

### Step 2. Make a virtual environment (keeps libraries tidy)
Windows:
```
python -m venv venv
venv\Scripts\activate
```
Mac / Linux:
```
python3 -m venv venv
source venv/bin/activate
```

### Step 3. Install the libraries
```
pip install -r requirements.txt
```
This downloads about 1 GB (PyTorch is large). It can take 5–10 minutes.

### Step 4. Get the images (pick ONE option)

| Option | When to use | Command |
|---|---|---|
| **A. Automatic download** (best) | You have internet | `python scripts/prepare_data.py` |
| **B. Kaggle download** | A is slow/blocked, or you want PlantDoc | download the dataset from Kaggle, unzip it, then `python scripts/import_folder.py "path/to/unzipped/folder"` |
| **C. Quick test only** | No internet, just checking the code runs | `python scripts/make_demo_data.py` (drawn leaves, **not real**) |

Notes:
- Option A downloads PlantVillage (tomato, potato, maize) and the rice leaf set. Default is 80 train and 20 test photos per disease. For a stronger model use `python scripts/prepare_data.py --per-class 200 --val-per-class 50`.
- Option B for rice: `python scripts/import_folder.py "path/to/RiceLeaf" --crop Rice`. You can run the importer several times (PlantVillage, then rice, then PlantDoc). Photos are added together.
- Option C results are meaningless for your report. Never present them as real accuracy. The app prints a warning if you used it.

### Step 5. Train the models
```
python scripts/train.py
```
- Roughly 5–20 minutes on a normal laptop CPU with option A (it depends on your computer).
- It trains the feature classifier and MobileNetV2, tests both on photos they never saw, and saves everything in `models/`.
- No PyTorch or want it fast? `python scripts/train.py --skip-cnn` (finishes in about a minute).
- Better accuracy: `python scripts/train.py --head-epochs 5 --tune-epochs 8`.

At the end it prints accuracy for each method. **Write these numbers in your report.**

### Step 6. Start the app
```
streamlit run app.py
```
Your browser opens at `http://localhost:8501`. Pick a sample leaf (or upload a photo) and click **Analyze leaf**.

### Step 7 (optional). Run the tests
```
python -m unittest discover -s tests -v
```

### If something goes wrong
| Problem | Fix |
|---|---|
| `python` not found | Try `python3`, or install Python from python.org and tick "Add to PATH" |
| `pip install` is very slow | Use `pip install -r requirements.txt --default-timeout=200` |
| `No training images found` | You skipped Step 4 |
| `Could not download ImageNet weights` | No internet. Connect and run `python scripts/train.py` again |
| `The CNN ... will NOT be used` | The CNN was weaker than the feature model (usually too few epochs). Use more epochs as in Step 5 |
| App shows "Classifier not trained yet" | Do Step 5 |
| `streamlit` not found | Activate the virtual environment again (Step 2) |

---

## 2. What makes this project advanced / unique

| # | Feature | Why it matters |
|---|---|---|
| 1 | **Two classifiers, combined**: RandomForest/SVM on hand-made features + MobileNetV2 CNN | Shows both classical machine learning and deep learning. The app warns when they disagree |
| 2 | **Full feature extraction**: HSV and Lab colour statistics, GLCM and LBP texture, lesion shape, leaf shape (68 numbers) | Directly matches "feature extraction" in the brief |
| 3 | **Lesion analysis**: counts each spot, measures its size and roundness, splits damage into yellow vs brown | Goes beyond one label |
| 4 | **Grad-CAM explainability** | Shows *where* the CNN looked, so the result can be trusted or questioned |
| 5 | **Risk level** (Low / Medium / High) from disease type and damaged area | Tells the farmer how urgent it is |
| 6 | **Step-by-step image-processing view** (resize, blur, mask, cut-out, damage) | Makes the image processing visible for the teacher |
| 7 | **Plant tracking over time** with a trend chart ("damage went up / down") | Monitoring, not just one-off detection |
| 8 | **Batch field scouting** with CSV download | Scan many leaves at once |
| 9 | **PDF report** with photo, damage overlay, heatmap and advice | Something a farmer can show an officer |
| 10 | **Honest evaluation**: confusion matrix, per-class F1, method comparison chart, healthy-vs-diseased test | Proper evidence for the report |

---

## 3. How it matches the teacher's objective

| Teacher's requirement | Where it is done |
|---|---|
| Colour segmentation | `src/segment.py` (Gaussian blur, Excess-Green + Otsu, HSV rules, morphology) |
| Feature extraction | `src/features.py` (colour, texture, shape, lesions) |
| Classification | `src/classical.py` (RandomForest/SVM) and `src/model_io.py` + `scripts/train.py` (MobileNetV2) |
| Help farmers take timely action | `src/advice.py` (treatment and prevention), risk level, PDF report |
| PlantVillage / PlantDoc / Rice datasets | `scripts/prepare_data.py` (PlantVillage + Rice) and `scripts/import_folder.py` (any Kaggle dataset incl. PlantDoc) |

**One-paragraph explanation for your teacher:**
"My system takes a leaf photo and runs a traditional image-processing pipeline with OpenCV: resizing, Gaussian blur, Excess-Green and Otsu thresholding to cut out the leaf, and HSV colour rules to find damaged tissue. From that I extract colour, texture (GLCM and LBP) and shape features and train a RandomForest/SVM classifier. In parallel I fine-tune a MobileNetV2 network by transfer learning. The two predictions are combined, Grad-CAM shows what the network looked at, and the app gives a risk level, treatment advice, a PDF report, and a history so plant health can be tracked over time."

---

## 4. Folder guide

```
smart-leaf-doctor/
├── app.py                  Streamlit web app (5 pages)
├── requirements.txt
├── README.md
├── src/
│   ├── segment.py          Step 1-2: preprocessing + colour segmentation + lesion count
│   ├── features.py         Step 3: feature extraction
│   ├── classical.py        RandomForest / SVM classifier
│   ├── model_io.py         MobileNetV2 model and image transforms
│   ├── gradcam.py          Grad-CAM heatmap
│   ├── predictor.py        Combines everything into one diagnosis + risk level
│   ├── evaluation.py       Accuracy, confusion matrix, charts
│   ├── advice.py           Treatment and prevention for 21 crop-disease cards
│   ├── database.py         SQLite scan history
│   ├── report.py           PDF report
│   └── data_utils.py       Folder helpers
├── scripts/
│   ├── prepare_data.py     Download PlantVillage + rice
│   ├── import_folder.py    Import any Kaggle dataset folder
│   ├── make_demo_data.py   Fake drawn leaves for a quick code test
│   └── train.py            Train + evaluate both models
├── tests/test_core.py      20 automatic tests
├── data/                   train/, val/, history.db, uploads/ (created by the scripts)
├── models/                 leaf_doctor.pt, classical.joblib, metrics.json, charts (created by train.py)
└── examples/               sample leaves for the app (created by train.py)
```

---

## 5. Things to say honestly in your report (limitations)

- PlantVillage photos are taken on a plain background in a lab, so accuracy on **real field photos** will be lower. Say this, and test with a few photos of your own.
- The rice dataset has **no healthy class**, so the app cannot name a healthy rice leaf. It warns about this.
- The colour method describes damage but cannot name a disease. Only the classifiers do.
- The advice is general guidance, **not a pesticide prescription**. Product and dose must come from a local agriculture officer.
- Accuracy depends on how many photos you train with. More photos per class give better results.

## 6. Changes from the first version of the code

- Results no longer disappear when you click "Download PDF" (Streamlit reruns the page; results are now kept in session state).
- Database connections are now closed properly, and old `history.db` files are upgraded automatically.
- PlantVillage train/test split is the official one, so no photo is in both sets.
- PDF report handles special characters (such as long dashes) that crashed the standard PDF font.
- Grayscale / transparent PNG uploads no longer crash segmentation.
- Sample leaf names are readable, and the crop list adapts to whatever the model was trained on.
- Training now saves a confusion matrix, per-class scores and a method comparison, and refuses to use a CNN that trained badly.

## 7. References

- Hughes, D. P. and Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage).
- Sethy, P. K. et al. Rice leaf disease image samples (Mendeley Data).
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*.
