
---
title: Recylo
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# ♻️ Recylo – Smart Waste Object Recognition and Segregation System

Upload or snap a photo of a waste item. The CNN recognises it, and the website tells you the waste type, whether it is
biodegradable, non-biodegradable or hazardous, and animates it into the right dustbin. Photos that are not waste
(people, animals, scenes) are rejected instead of being guessed.

## Project structure

```
EcoSort_AI/
├── EcoSort_AI_CNN_Training.ipynb   # data loading, training, evaluation (with outputs)
├── app.py                          # Flask backend (model, not-waste check, disposal guide, bins)
├── ecosort_cnn_model.keras         # trained model
├── class_labels.json               # class order, image size, real test results
├── waste_reference.npz             # reference features for the "not waste" check
├── mobilenet_v2_..._no_top.h5      # pretrained MobileNetV2 weights (only needed to retrain offline)
├── requirements.txt
├── sample_waste_images/            # 13 unseen test photos to try on the website
├── templates/index.html
└── static/  (style.css, script.js, images/)
```

## Datasets (real photos only)

Most classes mix **landfill photos** with **web-style photos**, so the model learns the object and not the background.

| Source | Used for |
|---|---|
| **RealWaste**, UCI Machine Learning Repository (Single et al., 2023), https://archive.ics.uci.edu/dataset/908/realwaste. Landfill photos. | Cardboard, Food Organics, Glass, Metal, Misc Trash, Paper, Plastic, Textile, Vegetation |
| **Garbage Classification**, Mostafa Mohamed, Kaggle, https://www.kaggle.com/datasets/mostafaabla/garbage-classification. Web-style photos. | Battery, Shoes, plus extra photos for Cardboard, Food Organics, Glass, Metal, Misc Trash, Paper, Plastic, Textile |

Each class has up to 900 unique images (e.g. 450 landfill + 450 web), 9,235 images in total. Exact duplicates are removed with MD5 hashes.
The data is split 70 / 15 / 15 (stratified): 6,464 training, 1,385 validation and 1,386 test images.

## Model

The model uses **transfer learning**. It starts from **MobileNetV2**, a CNN pretrained on ImageNet, and adds our own classifier
layers (GlobalAveragePooling, then Dense 256 + ReLU, then Dropout, then Dense 11 + Softmax). Training has two phases: first only the new
layers learn, then the top 60 MobileNetV2 layers are fine-tuned with a very small learning rate. Data augmentation, class weights,
EarlyStopping, ReduceLROnPlateau and ModelCheckpoint are all used.

## Results (1,386 test images never used in training)

| Metric | Score |
|---|---|
| Accuracy | **92.5 %** |
| Accuracy on web-style photos | 94.8 % |
| Accuracy on landfill photos | 89.2 % |
| Precision / Recall / F1 (macro) | 92.5 % / 92.8 % / 92.6 % |
| Same task with a CNN trained from scratch | 40.3 % |

Accuracy uses test-time augmentation (each photo is also predicted mirrored and flipped, and the answers averaged); without it the score is 91.1 %.
The weakest classes are Plastic (F1 0.85) and Glass (0.90), which are often confused with each other.
Both go in the **blue bin**, so the bin advice is still right in those cases.

## Not-waste check

The notebook saves the "features" of every training photo in `waste_reference.npz`. For a new photo, the app finds its
most similar training photo. The website says **"Could not identify a single waste item"** instead of guessing when:
- the photo is very different from all waste photos (clearly below the similarity reached by 99 % of real waste photos), or
- it is only borderline similar **and** the model has no clear answer (below 50 % confidence).

Photos that pass but where the model is unsure (under 70 % confidence) get a low-confidence warning.
In testing, this rejected 6 of 8 non-waste photos (people, a cat, a temple, a rocket, a motorbike) and wrongly rejected
0.4 % of real waste test photos. Recylo is designed for **one item per photo**; piles of mixed waste are not supported.

## Dustbins on the website

| Bin | Classes |
|---|---|
| 🟢 Green – Wet Waste | Food Organics, Vegetation |
| 🔵 Blue – Dry Waste | Cardboard, Paper, Plastic, Glass, Metal, Textile, Shoes |
| 🔴 Red – Rejected Waste | Misc Trash, Battery |

To move a class to another bin, edit its `"bin"` value in `DISPOSAL_GUIDE` in `app.py` (`"wet"`, `"dry"` or `"reject"`).

## 1. Install

Use **Python 3.9 – 3.13**.

```bash
cd EcoSort_AI
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## 2. Run the website

```bash
python app.py
```

Open http://127.0.0.1:5000. Click **Choose Image**, or **Take Photo** to open the camera on a phone, then **Classify Waste**.

## 3. Retrain (optional – a trained model is included)

Unzip both datasets in the folder **that contains** `EcoSort_AI` (`realwaste-main/RealWaste/` and `garbage_classification/`),
then run all cells of `EcoSort_AI_CNN_Training.ipynb`. On a laptop CPU this takes about 1–1.5 hours. You need about 6 GB of free RAM.

## Notes

- The notebook and `app.py` use the **same** `load_and_preprocess_image` function: EXIF rotation, then RGB, then a 224×224
  bilinear resize. Normalisation to −1..1 happens inside the model.
- Predictions below 70 % confidence show a warning.
- Local disposal rules differ, so adjust `DISPOSAL_GUIDE` and `BINS` in `app.py` for your city.
