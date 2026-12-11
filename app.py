"""
Recylo - Smart Waste Object Recognition and Segregation System
Flask web app

Run with:   python app.py
Then open:  http://127.0.0.1:5000
"""

import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL_PATH = "ecosort_cnn_model.keras"
LABELS_PATH = "class_labels.json"
REFERENCE_PATH = "waste_reference.npz"   # reference features for the "not waste" check

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_MB = 10
LOW_CONFIDENCE_THRESHOLD = 0.70   # below 70 % we warn the user
NOT_WASTE_MARGIN = 0.05           # width of the "borderline similar" zone around the not-waste threshold
NOT_WASTE_MIN_CONFIDENCE = 0.50   # borderline photos are rejected only if the model is below 50 % sure

# ---------------------------------------------------------------------------
# The three dustbins shown on the website
# ---------------------------------------------------------------------------
BINS = {
    "wet":    {"name": "Green Bin", "title": "Wet Waste",      "color": "#2fae4a",
               "description": "Food scraps and garden waste – can be composted"},
    "dry":    {"name": "Blue Bin",  "title": "Dry Waste",      "color": "#3b82f6",
               "description": "Paper, cardboard, plastic, glass, metal, cloth – can be recycled or reused"},
    "reject": {"name": "Red Bin",   "title": "Rejected Waste", "color": "#e0503f",
               "description": "Waste that cannot be recycled or composted"},
}

# ---------------------------------------------------------------------------
# Disposal guide - which bin each class goes into, plus a short tip.
# Edit this to match the rules in your city.
# Keys must match the class names in class_labels.json.
# ---------------------------------------------------------------------------
DISPOSAL_GUIDE = {
    "Battery": {
        "bin": "reject",
        "waste_type": "Hazardous Waste (E-waste)",
        "category": "Hazardous",
        "tip": "Batteries can leak toxic metals or start fires. Tape the terminals and, if possible, "
               "hand them over at a battery / e-waste collection point instead of the bin.",
    },
    "Cardboard": {
        "bin": "dry",
        "waste_type": "Paper & Cardboard Waste",
        "category": "Biodegradable",
        "tip": "Flatten boxes and keep them dry. Wet or food-soiled cardboard goes in the green bin.",
    },
    "Food Organics": {
        "bin": "wet",
        "waste_type": "Organic / Food Waste",
        "category": "Biodegradable",
        "tip": "Remove plastic wrapping, bags and stickers. Food scraps can also be composted at home.",
    },
    "Glass": {
        "bin": "dry",
        "waste_type": "Glass Waste",
        "category": "Non-biodegradable",
        "tip": "Rinse bottles and jars and remove caps. Wrap broken glass in paper to protect waste workers.",
    },
    "Metal": {
        "bin": "dry",
        "waste_type": "Metal Waste",
        "category": "Non-biodegradable",
        "tip": "Empty and rinse cans and tins. Crushing them saves space. Aerosol cans must be completely empty.",
    },
    "Misc Trash": {
        "bin": "reject",
        "waste_type": "General / Mixed Waste",
        "category": "Non-biodegradable",
        "tip": "Separate anything recyclable or compostable first. Only items that cannot be recycled go here.",
    },
    "Paper": {
        "bin": "dry",
        "waste_type": "Paper Waste",
        "category": "Biodegradable",
        "tip": "Keep paper clean and dry. Tissues and food-stained paper belong in the green bin.",
    },
    "Plastic": {
        "bin": "dry",
        "waste_type": "Plastic Waste",
        "category": "Non-biodegradable",
        "tip": "Empty and rinse bottles and containers. Crush bottles to save space.",
    },
    "Shoes": {
        "bin": "dry",
        "waste_type": "Footwear / Mixed Material Waste",
        "category": "Non-biodegradable",
        "tip": "Shoes in good condition can be donated (tie pairs together) instead of thrown away.",
    },
    "Textile": {
        "bin": "dry",
        "waste_type": "Textile Waste",
        "category": "Non-biodegradable",
        "tip": "Clothes that can still be worn can be donated. Worn-out fabric can go to textile recycling.",
    },
    "Vegetation": {
        "bin": "wet",
        "waste_type": "Garden / Green Waste",
        "category": "Biodegradable",
        "tip": "Leaves, grass and small branches can be composted. Keep soil, stones and plastic pots out.",
    },
}

# ---------------------------------------------------------------------------
# Load the model and labels ONCE when the app starts
# ---------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
    raise SystemExit(
        f"Could not find '{MODEL_PATH}' or '{LABELS_PATH}'.\n"
        "Run EcoSort_AI_CNN_Training.ipynb first to train and save the model."
    )

print("Loading model...")
model = keras.models.load_model(MODEL_PATH)

# One model that returns BOTH the class probabilities and the "features" (1,280 numbers describing the photo)
model_with_features = keras.Model(model.input, [model.output, model.get_layer("features").output])

# Reference features of the training photos (saved by the notebook, step 11b)
reference_features, not_waste_threshold = None, None
if os.path.exists(REFERENCE_PATH):
    reference = np.load(REFERENCE_PATH)
    reference_features = reference["features"].astype(np.float32)
    not_waste_threshold = float(reference["threshold"])
    print(f"Not-waste check enabled (threshold {not_waste_threshold:.3f})")
else:
    print("WARNING: waste_reference.npz not found - the 'not waste' check is disabled.")

with open(LABELS_PATH) as f:
    labels_info = json.load(f)

CLASS_NAMES = labels_info["class_names"]
IMG_SIZE = labels_info["img_size"]

missing = [name for name in CLASS_NAMES if name not in DISPOSAL_GUIDE]
if missing:
    print("WARNING: no disposal guide for:", missing)

print(f"Model ready. Classes: {CLASS_NAMES}")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ---------------------------------------------------------------------------
# Preprocessing - an exact copy of the function in the training notebook.
# Normalisation (divide by 255) happens inside the model's Rescaling layer.
# ---------------------------------------------------------------------------
def load_and_preprocess_image(path_or_file):
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)            # respect the camera rotation
    img = img.convert("RGB")                      # 3 colour channels
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)          # shape (128, 128, 3), values 0..255


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    model_info = {
        "classes": CLASS_NAMES,
        "test_accuracy": labels_info.get("test_accuracy"),
        "precision": labels_info.get("test_macro_precision"),
        "recall": labels_info.get("test_macro_recall"),
        "f1": labels_info.get("test_macro_f1"),
        "num_test": labels_info.get("num_test", 0),
        "num_images": labels_info.get("num_train", 0)
        + labels_info.get("num_val", 0)
        + labels_info.get("num_test", 0),
        # graphs saved by the notebook (shown in the Analytics section)
        "has_curves": os.path.exists("static/images/training_curves.png"),
        "has_cm": os.path.exists("static/images/confusion_matrix.png"),
    }
    # the three dustbins, each with the list of classes that go into it
    bins = []
    for key, info in BINS.items():
        items = [name for name in CLASS_NAMES if DISPOSAL_GUIDE.get(name, {}).get("bin") == key]
        bins.append({"key": key, **info, "items": items})
    return render_template("index.html", model_info=model_info, bins=bins)


@app.route("/predict", methods=["POST"])
def predict():
    # 1. Check the upload
    if "image" not in request.files:
        return jsonify({"error": "No image was uploaded."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Please choose an image first."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Please upload a JPG, PNG or WEBP image."}), 400

    # 2. Preprocess exactly like in training
    try:
        image_array = load_and_preprocess_image(file.stream)
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "This file could not be read as an image."}), 400

    # 3. Real prediction from the CNN, with test-time augmentation (same as the notebook):
    #    predict the photo as it is, mirrored left-right and flipped upside-down, and average the answers
    batch = np.stack([image_array, image_array[:, ::-1], image_array[::-1]])
    all_probabilities, all_features = model_with_features.predict(batch, verbose=0)
    probabilities = all_probabilities.mean(axis=0)
    features = all_features[:1]          # features of the original photo, for the not-waste check
    top3_indices = np.argsort(probabilities)[::-1][:3]
    top3 = [
        {"label": CLASS_NAMES[i], "confidence": round(float(probabilities[i]) * 100, 2)}
        for i in top3_indices
    ]

    # 4. Is this photo a waste item at all?
    #    Compare it with the training photos: real waste is almost always similar to at least one of them.
    #    Rejected if: very different from all training photos,
    #    OR only borderline similar AND the model has no clear answer (below 50 %).
    if reference_features is not None:
        features = features[0] / np.linalg.norm(features[0])
        similarity = float(np.max(reference_features @ features))
        top_confidence = float(probabilities[top3_indices[0]])
        clearly_different = similarity < not_waste_threshold - NOT_WASTE_MARGIN
        borderline_and_unsure = (similarity < not_waste_threshold + NOT_WASTE_MARGIN
                                 and top_confidence < NOT_WASTE_MIN_CONFIDENCE)
        if clearly_different or borderline_and_unsure:
            return jsonify({
                "not_waste": True,
                "similarity": round(similarity, 3),
                "message": "Recylo recognises one waste item per photo. This photo doesn't look like a single "
                           "item it knows. It may be a pile or mix of waste, or not waste at all "
                           "(for example a person or an animal). For piles, photograph the items one at a time.",
                "top3": top3,
            })

    best_label = top3[0]["label"]
    best_confidence = float(probabilities[top3_indices[0]])

    # 5. Disposal advice
    guide = DISPOSAL_GUIDE.get(best_label, {
        "bin": "reject",
        "waste_type": "Unknown",
        "category": "Unknown",
        "tip": "No disposal information has been configured for this class.",
    })
    bin_info = BINS[guide["bin"]]

    warning = None
    if best_confidence < LOW_CONFIDENCE_THRESHOLD:
        warning = (
            f"Low confidence ({best_confidence * 100:.1f}%). The model is not sure about this image. "
            "Try a clearer photo of a single item on a plain background. "
            f"The model only knows these {len(CLASS_NAMES)} classes: {', '.join(CLASS_NAMES)}."
        )

    return jsonify({
        "not_waste": False,
        "label": best_label,
        "confidence": round(best_confidence * 100, 2),
        "waste_type": guide["waste_type"],
        "category": guide["category"],
        "bin_key": guide["bin"],
        "bin": f"{bin_info['name']} – {bin_info['title']}",
        "color": bin_info["color"],
        "tip": guide["tip"],
        "top3": top3,
        "warning": warning,
    })


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": f"The image is too large. The maximum size is {MAX_UPLOAD_MB} MB."}), 413


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
