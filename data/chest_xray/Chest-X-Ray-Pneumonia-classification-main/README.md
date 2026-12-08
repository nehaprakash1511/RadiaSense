# Chest X-ray Pneumonia Classification Dataset

This dataset contains chest X-ray images for **normal** and **pneumonia** cases. It is prepared for machine learning and deep learning projects in medical imaging and healthcare AI.

---

## Dataset Summary

- **Total images:** 200  
- **Classes:** 2 (`normal`, `pneumonia`)  
- **Image format:** JPEG/PNG  

| Class Name | Total Count | Training | Validation | Test |
|------------|------------|----------|------------|------|
| normal     | 100        | 71       | 19         | 10   |
| pneumonia  | 100        | 69       | 21         | 10   |

> The dataset is balanced for proper evaluation and model training.

---

## Usage

- Ideal for **image classification projects**.  
- Can be used with deep learning models such as **CNNs** or **transfer learning models**.  

The dataset includes 200 images.
Objects are annotated in folder format.

The following pre-processing was applied to each image:
* Auto-orientation of pixel data (with EXIF-orientation stripping)
* Resize to 640x640 (Stretch)

No image augmentation techniques were applied.

---

## License

[License: CC BY 4.0]

---

## Acknowledgements

Created for educational and portfolio purposes. Dataset managed with Roboflow and sourced from publicly available X-ray datasets.
