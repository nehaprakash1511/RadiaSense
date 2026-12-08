
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps

from src.models.resnet_model import extract_features, CLASSES


# Model location
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "radiasense_model.joblib"


def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained RadiaSense model not found. "
            "Please run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


def predict_xray(image):

    """
    Classify an X-ray image using the trained
    lightweight HOG + SVM model.

    Educational prototype only.
    Not for medical diagnosis.
    """

    # Prepare image
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)

    # Extract image features
    features = extract_features(image)

    features = np.asarray(features).reshape(1, -1)

    # Load model
    model = load_trained_model()

    # Predict class
    prediction = int(model.predict(features)[0])

    # Get prediction probabilities
    probabilities = model.predict_proba(features)[0]

    predicted_class = CLASSES[prediction]

    confidence = float(probabilities[prediction]) * 100

    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": {
            CLASSES[i]: round(float(probabilities[i]) * 100, 2)
            for i in range(len(CLASSES))
        },
        "model": "HOG + Linear SVM",
        "disclaimer": (
            "Experimental educational output. "
            "Not a medical diagnosis."
        )
    }


if __name__ == "__main__":

    print("RadiaSense prediction module is ready!")
    print("Model path:", MODEL_PATH)
