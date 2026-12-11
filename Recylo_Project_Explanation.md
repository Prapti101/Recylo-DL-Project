# Recylo – Smart Waste Object Recognition and Segregation System
### Deep Learning Mini Project – complete explanation

---

## 1. Problem statement

Waste in India is only recycled or composted properly if it is **segregated at the source**, at the moment a person
throws an item away. People often do not know which bin an item belongs in. Is a paper cup dry waste? Where does
a battery go? Mixed waste ends up in landfills, recyclables get contaminated, and hazardous items such as batteries
pollute soil and water.

This has become a legal duty. India's **Solid Waste Management Rules, 2026** (in force from 1 April 2026) make
segregation at source mandatory for every household, with penalties for failing to segregate and higher landfill fees for mixed
waste.

**Goal:** build a deep-learning system that looks at a photo of **one waste item**, recognises what it is, and tells the
user the waste type, whether it is biodegradable, non-biodegradable or hazardous, and which bin it belongs in.

---

## 2. Why it is impactful

| Aspect | How Recylo helps |
|---|---|
| **Real, current problem** | Segregation at source is now mandatory under the SWM Rules 2026; people need help deciding. |
| **Simple to use** | Take a photo, get the bin. No knowledge of waste rules needed. |
| **Works on real waste** | Trained on photos of dirty, crushed, real waste from a landfill, not just clean product photos. |
| **Safe behaviour** | Hazardous items such as batteries are flagged and sent to a separate collection point. |
| **Honest** | It says when it is unsure (low-confidence warning) and refuses photos that are not waste. |
| **Scalable** | Could run on a phone, or behind a QR code at campus or housing-society bins. |

**Future impact path:** QR codes on college bins → students check before throwing → measure how much less mixed waste there is.

---

## 3. Datasets

Only real photos with genuine labels are used. Nothing is invented or duplicated.

| Dataset | What it contains | Used for |
|---|---|---|
| **RealWaste** (UCI Machine Learning Repository, Single et al., 2023) | 4,752 photos of real waste taken at a landfill in Australia (524×524) | Cardboard, Food Organics, Glass, Metal, Misc Trash, Paper, Plastic, Textile, Vegetation |
| **Garbage Classification** (Kaggle, Mostafa Mohamed) | About 15,000 web-style photos in 12 classes | Battery, Shoes, plus extra photos for 8 of the classes above |

**11 final classes:** Battery, Cardboard, Food Organics, Glass, Metal, Misc Trash, Paper, Plastic, Shoes, Textile, Vegetation.

**Data selection**
- Exact duplicate images are removed using **MD5 hashes** (19 duplicates found), so the same photo cannot be in both training and test.
- Each class takes up to 900 images, **split equally between landfill and web photos** (e.g. 450 + 450).
- Total: **9,235 images** → **stratified 70 / 15 / 15 split**: 6,464 train, 1,385 validation, 1,386 test.

---

## 4. Preprocessing (identical in the notebook and the website)

1. Open the image and apply the camera rotation (EXIF).
2. Convert to RGB.
3. Resize to **224 × 224** (bilinear).
4. Normalise pixels from 0–255 to −1..1. This is done by a `Rescaling` layer *inside* the model, so the website cannot forget it.

The same `load_and_preprocess_image` function is copied into `app.py`, so training and prediction use exactly the same steps.

---

## 5. Data augmentation

Random changes are applied **only during training**, so the model learns the object rather than memorising exact photos:
- Horizontal **and** vertical flips (waste can lie in any direction)
- Rotation up to 90°
- Zoom ±15 %
- Contrast ±15 %

---

## 6. Model architecture

**Transfer learning with MobileNetV2** (a CNN pretrained on 1.4 million ImageNet photos) plus our own classifier layers:

```
Input 224×224×3
 → Data augmentation (training only)
 → Rescaling (0..255 → −1..1)
 → MobileNetV2 base (Conv2D + BatchNorm + ReLU6 blocks, pretrained)   → 7×7×1280 feature maps
 → GlobalAveragePooling2D ("features": 1,280 numbers per photo)
 → Dropout 0.3
 → Dense 256 + ReLU
 → Dropout 0.3
 → Dense 11 + Softmax  → probability for each class
```

**Why MobileNetV2?** It is small and fast (it runs on a laptop CPU or a phone), and its pretrained filters already detect edges,
textures and shapes, so far less waste data is needed.

**Comparison model (built from scratch, in the notebook):** five blocks of Conv2D → BatchNorm → ReLU → MaxPooling → Dropout,
then Flatten → Dense 256 → Dropout → Dense 11 Softmax. It is trained on the same data for comparison.

---

## 7. Training

| Setting | Value |
|---|---|
| Loss | Sparse categorical cross-entropy |
| Optimizer | Adam |
| Batch size | 32 |
| Class weights | Yes (balances classes with fewer images) |
| Callbacks | EarlyStopping (restore best weights), ReduceLROnPlateau, ModelCheckpoint |

**Two-phase training**
1. **Phase 1:** MobileNetV2 frozen; only the new layers learn (learning rate 0.001, up to 10 epochs).
2. **Phase 2 – fine-tuning:** the top 60 MobileNetV2 layers are unfrozen and trained gently (learning rate 0.00005, up to 20 epochs).

**Test-time augmentation (TTA):** at prediction time, each photo is predicted as-is, mirrored and flipped, and the
three answers are averaged. This makes predictions more stable.

---

## 8. Results (1,386 test photos never used in training)

| Metric | Score |
|---|---|
| **Test accuracy** | **92.5 %** (91.1 % without TTA) |
| Macro precision / recall / F1 | 92.5 % / 92.8 % / 92.6 % |
| Accuracy on landfill photos | 89.2 % |
| Accuracy on web-style photos | 94.8 % |
| From-scratch CNN, same data | 40.3 % |

**F1-score per class:** Battery 0.98 · Shoes 0.97 · Food Organics 0.97 · Textile 0.95 · Vegetation 0.95 · Paper 0.92 ·
Misc Trash 0.91 · Glass 0.90 · Cardboard 0.90 · Metal 0.89 · Plastic 0.85

**Most common confusions:** Plastic ↔ Glass (both clear and shiny), Cardboard ↔ Paper, Food ↔ Vegetation.
In most of these the item still goes in the **same bin**.

The notebook also shows the accuracy/loss graphs and the confusion matrix.

---

## 9. Experiments and challenges (what went wrong and how it was fixed)

This is the most valuable part for a viva: it shows real deep-learning problem-solving.

| # | Challenge | What happened | Fix |
|---|---|---|---|
| 1 | **Dataset too large** | The first choice, HGI-30, is 7.2 GB, too big to download and train on a laptop. | Switched to smaller, openly available datasets. |
| 2 | **Clean product photos** | The Kaggle set is mostly web/product photos, which don't look like real waste. | Added **RealWaste**, real landfill photos. |
| 3 | **From-scratch CNN plateaued** | Custom CNNs reached 65.7 % → 76.8 % (Kaggle data) and only 63–65 % (RealWaste), and underfitted. | Used **transfer learning (MobileNetV2)**: 87 % → 92.5 %. |
| 4 | **Shortcut learning** | Battery/Shoes came only from web photos and everything else from the landfill, so the model learned "clean background = Battery". It was only **33 %** accurate on web photos. | Mixed **both photo types in every class**. Web-photo accuracy rose to **94.8 %**. |
| 5 | **Out-of-memory crashes** | Training on 9,235 images at 224×224 crashed twice (8 GB RAM limit). | Built the `tf.data` pipeline **once** and freed the original arrays. |
| 6 | **Model stopped improving early** | Fine-tuning only 40 layers with a tiny learning rate plateaued at about 89 % validation accuracy. | Fine-tuned 60 layers with a higher learning rate, and added TTA: **88.1 % → 92.5 %**. |
| 7 | **Non-waste photos** | A photo of a person was classified as "Shoes 98 %". A softmax classifier must always pick a class. | Added a **not-waste check** (see below). |
| 8 | **Balancing that check** | A strict rule rejected real waste, such as a crushed can on grass. | Tuned the rule to reject only 0.4 % of real waste while catching 6 of 8 non-waste test photos. |

---

## 10. Not-waste detection

The output of the `GlobalAveragePooling2D` layer (1,280 numbers) describes what a photo looks like. The notebook saves these
features for all training photos (`waste_reference.npz`). For a new photo, the website finds its **most similar training
photo** (cosine similarity). The photo is rejected if:
- it is very different from every waste photo, or
- it is only borderline similar **and** the model has no clear answer (below 50 % confidence).

Photos that pass but where the model is unsure (below 70 %) get a low-confidence warning.

---

## 11. Website (Flask)

- **Backend `app.py`:** loads the model once, validates the upload (type, size, readable image), applies the same
  preprocessing, predicts with TTA, runs the not-waste check, and returns the top-3 predictions and disposal advice as JSON.
- **Frontend:** drag-and-drop upload, *Choose Image* or *Take Photo* (opens the phone camera), image preview, result card
  (object, confidence, waste type, biodegradable/non-biodegradable/hazardous, recommended bin, tip, top-3), and an
  **animated dustbin section**. The photo flies into the correct bin:
  - **Green – Wet Waste:** Food Organics, Vegetation
  - **Blue – Dry Waste:** Cardboard, Paper, Plastic, Glass, Metal, Textile, Shoes
  - **Red – Rejected Waste:** Misc Trash, Battery (with advice to use an e-waste collection point)
- The disposal rules are a configurable dictionary in `app.py`.

---

## 12. Limitations (be honest about these)

- One item per photo; piles of mixed waste are not supported. That would need an object-detection model.
- Clear plastic vs glass is the weakest pair.
- Training photos are mostly on concrete or plain backgrounds, so items on grass or leaves get lower confidence.
- Classes common in India (chip packets, Tetra Paks, sanitary waste, medicines) are not yet included.
- Bin colours follow a simple 3-bin scheme. The 2026 rules use 4 streams (wet, dry, sanitary, special care).

## 13. Future work

1. Collect photos of Indian household waste and add them to training.
2. Align the bins with the 4 streams of the SWM Rules 2026.
3. Use object detection (e.g. YOLO) to sort mixed piles.
4. Deploy online with QR codes at campus bins, and measure the reduction in mixed waste.
5. Hindi and regional-language support.

---

## 14. Likely viva questions

**Q: Why not train only from scratch?**
A: We did. It is in the notebook. From scratch, the CNN reached only about 40–65 % because 9,000 images are not enough to learn visual
features from zero. Transfer learning reuses features learned from 1.4 million images and reaches 92.5 %.

**Q: What is transfer learning?**
A: Reusing a network trained on one task (ImageNet) as the starting point for another task (waste). We replace its last
layer with our own classifier and fine-tune the top layers.

**Q: How did you avoid overfitting?**
A: Data augmentation, dropout, early stopping with best-weight restore, a separate validation set, and a held-out test set used once.

**Q: Why stratified splitting?**
A: So every class has the same proportion in train, validation and test sets. Otherwise small classes could be missing from the test set.

**Q: What is a confusion matrix?**
A: A table of true vs predicted classes. The diagonal shows correct predictions and everything off the diagonal is a mistake (e.g. Plastic predicted as Glass).

**Q: What is shortcut learning?**
A: When a model uses an unintended clue (here the photo background) instead of the object itself. We found it by testing on a different
photo style and fixed it by mixing photo sources in every class.

**Q: How does the website know a photo is not waste?**
A: It compares the photo's deep features with those of all training photos. If nothing is similar enough, it refuses to guess.
