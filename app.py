from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "cifar10_advanced_cnn.h5"
CONFIG_PATH = BASE_DIR / "model_config.json"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "gif", "webp"}
TARGET_SIZE = (32, 32)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # 4 MB upload limit

tf.get_logger().setLevel("ERROR")


@lru_cache(maxsize=1)
def load_config() -> Dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config file at {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


@lru_cache(maxsize=1)
def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model file 'cifar10_advanced_cnn.h5' was not found in the project root."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(file_storage) -> np.ndarray:
    file_storage.stream.seek(0)
    try:
        image = Image.open(file_storage.stream).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Unable to read the uploaded file as an image.") from exc

    target_size = tuple(load_config().get("preprocessing", {}).get("target_size", TARGET_SIZE))
    image = image.resize(target_size)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def format_predictions(probabilities: np.ndarray) -> List[Dict[str, float]]:
    class_names = load_config()["classes"]["class_names"]
    indexed = (
        {"class": class_names[idx], "confidence": float(prob)}
        for idx, prob in enumerate(probabilities)
    )
    return sorted(indexed, key=lambda item: item["confidence"], reverse=True)


@app.get("/")
def index():
    return render_template("index.html", class_names=load_config()["classes"]["class_names"])


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image file provided."}), 400
    if file.filename == "":
        return jsonify({"error": "The selected file has no name."}), 400
    if not allowed_file(file.filename):
        return (
            jsonify({"error": f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."}),
            415,
        )

    try:
        image_tensor = preprocess_image(file)
        model = load_model()
        probabilities = model.predict(image_tensor, verbose=0)[0]
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:  # pragma: no cover - defensive guard
        app.logger.exception("Prediction failed: %s", exc)
        return jsonify({"error": "Model inference failed."}), 500

    ordered_predictions = format_predictions(probabilities)
    top_prediction = ordered_predictions[0]
    response = {
        "predicted_class": top_prediction["class"],
        "confidence": round(top_prediction["confidence"], 4),
        "all_predictions": [
            {"class": item["class"], "confidence": round(item["confidence"], 4)}
            for item in ordered_predictions
        ],
    }
    return jsonify(response)


@app.get("/health")
def healthcheck():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
