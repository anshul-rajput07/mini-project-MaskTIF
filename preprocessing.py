
import cv2
import numpy as np
from PIL import Image


def load_thermal_image(uploaded_file):
    """Load an uploaded image and convert it to RGB."""
    image = Image.open(uploaded_file).convert("RGB")
    return np.array(image)


def enhance_thermal_image(image):
    """Improve thermal image contrast using CLAHE."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)
    return enhanced


def prepare_for_display(image):
    """Convert a processed grayscale image to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
