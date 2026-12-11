import csv
import os
import re
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE / "data" / "dataset"
CSV_PATH = BASE / "data" / "labels" / "labels_dataset.csv"

labels = {
    "0": "trong",
    "1": "tuong_do",
    "2": "si_do",
    "3": "tuong_voi_do",
    "4": "ma_do",
    "5": "xe_do",
    "6": "phao_do",
    "7": "tot_do",
    "8": "tuong_den",
    "9": "si_den",
    "a": "tuong_voi_den",
    "b": "ma_den",
    "c": "xe_den",
    "d": "phao_den",
    "e": "tot_den"
}

FIELDS = ["source_id", "crop", "label", "file"]

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay file CSV: {CSV_PATH}")

# Doc CSV
with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise RuntimeError("CSV rong!")

# Kiem tra cot
for field in FIELDS:
    if field not in rows[0]:
        raise RuntimeError(f"CSV thieu cot: {field}")

print("Nhap ten board va vi tri anh.")
print("Vi du: board_v111_r06_c07")
print("Nhap q de thoat.")

while True:
    user_input = input("Board va vi tri: ").strip()

    if user_input.lower() == "q":
        print("Da thoat.")
        break

    # Chap nhan:
    # board_v111_r06_c07
    # board_v111_r06_c07.png
    match = re.fullmatch(r"(board_v\d+)_(r\d+_c\d+)(?:\.png)?", user_input)

    if match is None:
        print("Sai dinh dang. Vi du: board_v28_r03_c02")
        print()
        continue

    source_id = match.group(1)
    crop_name = match.group(2) + ".png"

    row = next(
        (
            r for r in rows
            if r["source_id"] == source_id and r["crop"] == crop_name
        ),
        None
    )

    if row is None:
        print("Khong tim thay anh trong labels_dataset.csv!")
        print("Source:", source_id)
        print("Crop  :", crop_name)
        print()
        continue

    print("Anh tim thay:", source_id, crop_name)
    print("Nhan cu:", row["label"])
    print("Danh sach phim nhan:")
    print(labels)

    key = input("Nhap phim nhan moi: ").strip().lower()

    if key == "q":
        print("Bo qua anh nay.")
        print()
        continue

    if key not in labels:
        print("Nhan khong hop le!")
        print()
        continue

    new_label = labels[key]
    old_label = row["label"]

    if new_label == old_label:
        print("Nhan moi giong nhan cu, khong can sua.")
        print()
        continue

    old_path = DATASET_DIR / old_label / row["file"]
    new_path = DATASET_DIR / new_label / row["file"]

    if not old_path.exists():
        print("Khong tim thay file anh cu:")
        print(old_path)
        print()
        continue

    if new_path.exists() and new_path != old_path:
        print("File dich da ton tai, khong ghi de:")
        print(new_path)
        print()
        continue

    new_path.parent.mkdir(parents=True, exist_ok=True)

    # Chuyen file sang thu muc nhan moi
    if old_path != new_path:
        shutil.move(str(old_path), str(new_path))

    # Cap nhat CSV
    row["label"] = new_label

    temp_path = CSV_PATH.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp_path, CSV_PATH)

    print("Da sua:", f"{source_id}_{crop_name}", "->", new_label)
    print()