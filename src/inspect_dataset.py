
from pathlib import Path
from PIL import Image

DATASET_PATH = Path("data/raw/asl_alphabet_train")

CLASSES = [
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y",
    "del", "nothing", "space"
]

total = 0

print("SIGN AI - DATASET INSPECTION")
print("-" * 40)

for letter in CLASSES:
    folder = DATASET_PATH / letter

    if not folder.exists():
        print(f"{letter}: Folder not found!")
        continue

    images = list(folder.glob("*.jpg"))
    valid = 0

    for path in images:
        try:
            with Image.open(path) as img:
                img.verify()
            valid += 1
        except Exception:
            pass

    total += valid
    print(f"Letter {letter}: {valid} valid images")

print("-" * 40)
print(f"Total valid images: {total}")
