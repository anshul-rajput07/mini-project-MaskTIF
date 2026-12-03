import csv
from pathlib import Path
from PIL import Image
from tqdm import tqdm

CSV_FILE = Path("dataset_inventory_split.csv")
OUTPUT = Path("processed_dataset")
IMAGE_SIZE = 256
CROP_RATIO = 0.60

for split in ["train", "validation", "test"]:
    (OUTPUT / split / "input").mkdir(parents=True, exist_ok=True)
    (OUTPUT / split / "target").mkdir(parents=True, exist_ok=True)

with CSV_FILE.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

counts = {"train": 0, "validation": 0, "test": 0}

for i, row in enumerate(tqdm(rows, desc="Preparing images")):
    source = Path(row["image_path"])
    split = row["split"]

    try:
        with Image.open(source) as im:
            target = im.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
            )

        w, h = target.size
        input_image = target.crop((0, 0, w, int(h * CROP_RATIO)))

        # Resize cropped input back to model dimensions
        input_image = input_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
        )

        filename = f"{i:06d}.png"
        input_image.save(OUTPUT / split / "input" / filename)
        target.save(OUTPUT / split / "target" / filename)

        counts[split] += 1

    except Exception as e:
        print(f"\nSkipped {source}: {e}")

print("\nDataset preparation complete!")
for split, count in counts.items():
    print(f"{split}: {count} pairs")
print(f"Output: {OUTPUT.resolve()}")
