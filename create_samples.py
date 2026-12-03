
from pathlib import Path
import cv2
import numpy as np

# Dataset location
DATASET = (
    Path.home() / "Downloads" /
    "Female%20Subjects" / "Female Subjects"
)

OUTPUT = Path("samples")
OUTPUT.mkdir(exist_ok=True)

print("Searching for clean thermal images...")

# Find images from extracted thermal animation frames
images = sorted(
    p for p in DATASET.rglob("*.png")
    if p.parent.name == "Extracted_frames"
    and "Thermal Animations" in p.parts
)

if not images:
    raise FileNotFoundError(
        "No thermal animation frames found. Check dataset path."
    )

image_path = images[0]
print("Selected:", image_path)

# Load image
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Could not load selected image.")

height, width = image.shape[:2]

# Save original
cv2.imwrite(str(OUTPUT / "original.png"), image)

# Create synthetic mask
masked = image.copy()

# Mask geometry relative to image size
polygon = np.array([
    [int(0.30 * width), int(0.56 * height)],
    [int(0.70 * width), int(0.56 * height)],
    [int(0.79 * width), int(0.82 * height)],
    [int(0.68 * width), int(0.91 * height)],
    [int(0.32 * width), int(0.91 * height)],
    [int(0.21 * width), int(0.82 * height)]
], dtype=np.int32)

# Create mask with slight thermal-like variation
rng = np.random.default_rng(42)
noise = rng.normal(0, 3, (height, width, 3))
mask_color = np.clip(
    np.array([95, 95, 95]) + noise,
    0, 255
).astype(np.uint8)

mask_area = np.zeros((height, width), dtype=np.uint8)
cv2.fillPoly(mask_area, [polygon], 255)

masked[mask_area == 255] = mask_color[mask_area == 255]

# Save synthetic masked image
cv2.imwrite(str(OUTPUT / "synthetic_masked.png"), masked)

# Create side-by-side comparison
comparison = np.hstack((image, masked))
cv2.imwrite(str(OUTPUT / "comparison.png"), comparison)

print("\nSUCCESS!")
print("Original:", OUTPUT / "original.png")
print("Masked:", OUTPUT / "synthetic_masked.png")
print("Comparison:", OUTPUT / "comparison.png")
print("\nThese are synthetic examples, not real masked captures.")
