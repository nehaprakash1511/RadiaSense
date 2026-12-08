
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.models.resnet_model import build_model, extract_features, save_model


# ---------------------------------------
# RADIASENSE CONFIGURATION
# ---------------------------------------

DATASET_PATH = Path(
    "data/chest_xray/Chest-X-Ray-Pneumonia-classification-main"
)

CLASSES = ["normal", "pneumonia"]


# ---------------------------------------
# LOAD DATASET
# ---------------------------------------

def load_dataset(split):

    features = []
    labels = []

    split_path = DATASET_PATH / split

    for label, class_name in enumerate(CLASSES):

        class_path = split_path / class_name

        if not class_path.exists():
            raise FileNotFoundError(
                f"Missing dataset folder: {class_path}"
            )

        image_files = [
            path for path in class_path.iterdir()
            if path.is_file()
            and path.suffix.lower() in
            [".jpg", ".jpeg", ".png", ".bmp"]
        ]

        print(f"{split} - {class_name}: {len(image_files)} images")

        for image_path in image_files:

            try:
                with Image.open(image_path) as image:

                    image = ImageOps.grayscale(image)
                    image = ImageOps.autocontrast(image)

                    feature = extract_features(image)

                    features.append(feature)
                    labels.append(label)

            except Exception as error:
                print(f"Skipping {image_path.name}: {error}")

    if not features:
        raise ValueError(f"No usable images found in {split}")

    return np.asarray(features), np.asarray(labels)


# ---------------------------------------
# MAIN TRAINING FUNCTION
# ---------------------------------------

def main():

    print("\n================================")
    print("       RADIASENSE AI")
    print("   LIGHTWEIGHT MODEL TRAINING")
    print("================================\n")

    # Load training data
    X_train, y_train = load_dataset("train")

    # Load validation data
    X_valid, y_valid = load_dataset("valid")

    # Load testing data
    X_test, y_test = load_dataset("test")

    print("\nDataset loading completed!")

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_valid))
    print("Testing samples:", len(X_test))

    # Build classifier
    print("\nCreating HOG + SVM classifier...")

    model = build_model()

    # Train model
    print("\nTraining RadiaSense AI model...")

    model.fit(X_train, y_train)

    print("Training completed!")

    # Validation evaluation
    valid_predictions = model.predict(X_valid)

    print("\n========== VALIDATION RESULTS ==========")

    print(
        "Validation Accuracy:",
        round(accuracy_score(y_valid, valid_predictions) * 100, 2),
        "%"
    )

    # Final test evaluation
    test_predictions = model.predict(X_test)

    print("\n========== FINAL TEST RESULTS ==========")

    print(
        "Test Accuracy:",
        round(accuracy_score(y_test, test_predictions) * 100, 2),
        "%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Normal", "Pneumonia"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

    # Save trained model
    output_path = save_model(
        model,
        "models/radiasense_model.joblib"
    )

    print("\n================================")
    print("RADIASENSE MODEL SAVED!")
    print("Location:", output_path)
    print("================================")

    print(
        "\nNote: This small educational dataset "
        "is not suitable for clinical diagnosis."
    )


if __name__ == "__main__":
    main()
