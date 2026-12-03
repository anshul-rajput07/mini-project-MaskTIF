
from pathlib import Path
from collections import Counter
from PIL import Image

roots = [
    Path.home() / "Downloads/Female%20Subjects/Female Subjects",
    Path.home() / "Downloads/Male%20Subjects/Male Subjects",
]

for root in roots:
    print(f"\n=== {root.name} ===")
    if not root.exists():
        print("NOT FOUND:", root)
        continue

    counts = Counter()
    sizes = Counter()
    examples = {}

    for folder in root.rglob("Extracted_frames"):
        category = "Face Animations" if "Face Animations" in str(folder) else "Thermal Animations"
        files = list(folder.glob("*.png"))
        counts[category] += len(files)

        for path in files[:3]:
            try:
                with Image.open(path) as im:
                    sizes[category, im.size] += 1
                    examples.setdefault(category, str(path))
            except Exception:
                counts[f"{category} unreadable"] += 1

    print("Frame counts:", dict(counts))
    print("Sample dimensions:", dict(sizes))
    print("Example paths:")
    for category, path in examples.items():
        print(f"  {category}: {path}")
