
from pathlib import Path
from PIL import Image, ImageOps


IMAGE_SIZE = (224, 224)


def preprocess_image(input_path, output_path):
    """
    Prepare a chest X-ray image for the AI model.
    Resize, improve contrast and convert to RGB.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as image:
        image = ImageOps.grayscale(image)
        image = ImageOps.autocontrast(image)
        image = image.resize(IMAGE_SIZE)
        image = image.convert("RGB")

        image.save(output_path)

    return output_path


if __name__ == "__main__":
    print("RadiaSense image preprocessing module is ready!")
    print("Target image size:", IMAGE_SIZE)
