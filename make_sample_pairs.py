
import csv
import random
from pathlib import Path
from PIL import Image, ImageDraw

random.seed(42)

INPUT_CSV = Path("dataset_inventory_split.csv")
OUTPUT = Path("sample_pairs")
OUTPUT.mkdir(exist_ok=True)

with INPUT_CSV.open(newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

random.shuffle(rows)
rows = rows[:24]

cards = []
for i, row in enumerate(rows, 1):
    source = Path(row["image_path"])

    try:
        with Image.open(source) as im:
            original = im.convert("RGB")
            w, h = original.size
            upper = original.crop((0, 0, w, int(h * 0.60)))

        original.save(OUTPUT / f"{i:02d}_target.png")
        upper.save(OUTPUT / f"{i:02d}_input.png")

        # Side-by-side preview, scaled for convenient inspection
        thumb_w, thumb_h = 220, 220
        original.thumbnail((thumb_w, thumb_h))
        upper.thumbnail((thumb_w, thumb_h))

        card = Image.new("RGB", (460, 255), "white")
        card.paste(original, (5, 28))
        card.paste(upper, (235, 28))

        draw = ImageDraw.Draw(card)
        draw.text((5, 7), f"{i:02d} Target", fill="black")
        draw.text((235, 7), "Upper crop input", fill="black")
        draw.text((5, 238), f"{row['gender']} / {row['subject']}", fill="black")
        cards.append(card)

    except Exception as e:
        print(f"Skipped {source}: {e}")

if cards:
    cols = 2
    rows_count = (len(cards) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 460, rows_count * 255), "#dddddd")

    for i, card in enumerate(cards):
        sheet.paste(card, ((i % cols) * 460, (i // cols) * 255))

    sheet.save(OUTPUT / "sample_pairs_contact_sheet.jpg")
    print(f"Created {len(cards)} sample pairs in: {OUTPUT.resolve()}")
    print(f"Preview: {(OUTPUT / 'sample_pairs_contact_sheet.jpg').resolve()}")

