
from pathlib import Path

import joblib
import numpy as np

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


IMAGE_SIZE = (128, 128)
CLASSES = ["NORMAL", "PNEUMONIA"]


def extract_features(image):
    """Extract HOG features from a grayscale X-ray image."""

    image = image.convert("L")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(image, dtype=np.float32) / 255.0

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


def build_model():
    """Create a lightweight SVM classifier."""

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="linear",
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    )

    return model


def save_model(model, output_path="models/radiasense_model.joblib"):
    """Save the trained classifier."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_path)

    return output_path


def load_model(model_path="models/radiasense_model.joblib"):
    """Load a saved classifier."""

    return joblib.load(model_path)


if __name__ == "__main__":
    model = build_model()

    print("RadiaSense lightweight AI model created!")
    print("Architecture: HOG + Linear SVM")
    print("Image size:", IMAGE_SIZE)
    print("Classes:", CLASSES)
