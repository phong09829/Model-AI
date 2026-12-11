
import csv
from pathlib import Path
from collections import Counter

# Duong dan
BASE = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE / "data/dataset"
CSV_PATH = BASE / "data/labels.csv"

TARGET = 100

# Danh sach 15 lop
labels = [
    "trong",
    "do_tuong",
    "do_si",
    "do_tuong_voi",
    "do_ma",
    "do_xe",
    "do_phao",
    "do_tot",
    "den_tuong",
    "den_si",
    "den_tuong_voi",
    "den_ma",
    "den_xe",
    "den_phao",
    "den_tot"
]

if not CSV_PATH.exists():
    raise SystemExit("Khong tim thay data/labels.csv!")

# Doc CSV
with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

required = {"source_id", "crop", "label", "file"}

if rows and not required.issubset(rows[0]):
    raise SystemExit("labels.csv thieu cot!")

print("\n=== SO LUONG ANH TUNG LOP ===")

total = 0

for label in labels:
    folder = DATASET_DIR / label
    count = len(list(folder.glob("*.png")))
    missing = max(0, TARGET - count)
    total += count

    print(f"{label:<18} {count:>5} | Thieu: {missing}")

print("-" * 43)
print("Tong anh dataset:", total)
print("Tong dong CSV:", len(rows))

# Thong ke theo bo anh ban co
sources = Counter(row["source_id"] for row in rows)

print("\n=== BO ANH BAN CO ===")
print("So SOURCE_ID:", len(sources))

for source, count in sorted(sources.items()):
    print(f"{source}: {count} anh")

# Tim ban ghi trung
keys = [
    (row["source_id"], row["crop"])
    for row in rows
]

duplicates = [
    key for key, count in Counter(keys).items()
    if count > 1
]

# Tim file thieu va nhan khong hop le
missing_files = []
invalid_labels = []

for row in rows:
    if row["label"] not in labels:
        invalid_labels.append(row)
        continue

    path = DATASET_DIR / row["label"] / row["file"]

    if not path.exists():
        missing_files.append(row)

# Tim anh chua duoc ghi trong CSV
listed = {
    (row["label"], row["file"])
    for row in rows
}

unlisted = []

for label in labels:
    folder = DATASET_DIR / label

    for path in folder.glob("*.png"):
        if (label, path.name) not in listed:
            unlisted.append(path)

print("\n=== KIEM TRA LOI ===")
print("Ban ghi trung:", len(duplicates))
print("File thieu:", len(missing_files))
print("Nhan khong hop le:", len(invalid_labels))
print("Anh khong co trong CSV:", len(unlisted))

# Hien thi mot vai loi de kiem tra
for key in duplicates[:10]:
    print("TRUNG:", key)

for row in missing_files[:10]:
    print("THIEU:", row["label"], row["file"])

for row in invalid_labels[:10]:
    print("NHAN SAI:", row["label"], row["file"])

for path in unlisted[:10]:
    print("CHUA CO CSV:", path)

print("\nHoan thanh kiem tra dataset!")
