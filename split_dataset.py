
import csv
import random
from collections import defaultdict, Counter
from pathlib import Path

INPUT = Path("dataset_inventory.csv")
OUTPUT = Path("dataset_inventory_split.csv")
random.seed(42)

with INPUT.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Group the same named subject across dataset sets
groups = defaultdict(list)
for row in rows:
    person_key = f"{row['gender']}::{row['subject']}"
    groups[person_key].append(row)

# Split people within each gender: 70% train, 15% validation, 15% test
by_gender = defaultdict(list)
for person_key in groups:
    gender = person_key.split("::", 1)[0]
    by_gender[gender].append(person_key)

assignment = {}
for gender, people in by_gender.items():
    random.shuffle(people)
    n = len(people)
    n_train = max(1, round(n * 0.70))
    n_val = max(1, round(n * 0.15))

    for person in people[:n_train]:
        assignment[person] = "train"
    for person in people[n_train:n_train + n_val]:
        assignment[person] = "validation"
    for person in people[n_train + n_val:]:
        assignment[person] = "test"

for row in rows:
    person_key = f"{row['gender']}::{row['subject']}"
    row["split"] = assignment[person_key]

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved: {OUTPUT.resolve()}")
print(f"Unique people: {len(groups)}")
print("Frames by split:", dict(Counter(row["split"] for row in rows)))
print("People by split:", dict(Counter(assignment.values())))
print("\nPeople assigned to each split:")
for split in ("train", "validation", "test"):
    people = sorted(person for person, value in assignment.items() if value == split)
    print(f"\n{split} ({len(people)}):")
    print(", ".join(people))
