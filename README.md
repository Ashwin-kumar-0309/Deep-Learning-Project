# CIFAR-10 Advanced CNN Web Demo

This project wraps the trained CIFAR-10 Advanced CNN (`cifar10_advanced_cnn.h5`) in a Flask application with a simple web UI for uploading an image and receiving predictions.

## Project Structure

```
app.py                # Flask entry point with / and /predict endpoints
templates/index.html  # Frontend template for uploads and displaying results
static/styles.css     # Styling for the frontend
requirements.txt      # Python dependencies
model_config.json     # Metadata about the trained model
cifar10_advanced_cnn.h5 # Trained TensorFlow/Keras model
```

## Setup

1. Create a virtual environment (optional but recommended).
2. Install dependencies.
3. Run the Flask server.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The app listens on `http://127.0.0.1:5000` by default.

## Usage

1. Open the web UI at `http://127.0.0.1:5000`.
2. Drag-and-drop or select an image (PNG, JPG, JPEG, BMP, GIF, WEBP).
3. Click **Run Prediction** to see the predicted CIFAR-10 class along with confidence scores for all 10 classes.

## API Reference

`POST /predict`

- Body: multipart form with a file field named `image`.
- Response: JSON containing the predicted class, top confidence, and all class probabilities.

```json
{
  "predicted_class": "Airplane",
  "confidence": 0.8734,
  "all_predictions": [
    {"class": "Airplane", "confidence": 0.8734},
    {"class": "Ship", "confidence": 0.0421},
    {"class": "Automobile", "confidence": 0.0244},
    ...
  ]
}
```

## Notes

- The upload size is limited to 4 MB. Adjust `app.config["MAX_CONTENT_LENGTH"]` in `app.py` if needed.
- Ensure `cifar10_advanced_cnn.h5` and `model_config.json` remain in the project root.
