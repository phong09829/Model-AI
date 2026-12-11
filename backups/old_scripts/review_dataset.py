
import cv2
import csv
import json
import os
import shutil
from pathlib import Path

# Duong dan
BASE = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE / "data/dataset"
REJECTED_DIR = BASE / "data/rejected"
CSV_PATH = BASE / "data/labels.csv"
PROGRESS_PATH = BASE / "data/review_progress.json"

FIELDS = ["source_id", "crop", "label", "file"]

labels = {
    "0": "trong",
    "1": "do_tuong",
    "2": "do_si",
    "3": "do_tuong_voi",
    "4": "do_ma",
    "5": "do_xe",
    "6": "do_phao",
    "7": "do_tot",
    "8": "den_tuong",
    "9": "den_si",
    "a": "den_tuong_voi",
    "b": "den_ma",
    "c": "den_xe",
    "d": "den_phao",
    "e": "den_tot"
}

# True: xem ca anh trong
# False: chi xem anh co quan
CHECK_EMPTY = False


def save_csv(rows):
    temp = CSV_PATH.with_suffix(".tmp")

    with open(temp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp, CSV_PATH)


def save_progress(checked):
    temp = PROGRESS_PATH.with_suffix(".tmp")

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(sorted(checked), f, ensure_ascii=False, indent=2)

    os.replace(temp, PROGRESS_PATH)


if not CSV_PATH.exists():
    raise SystemExit("Khong tim thay labels.csv!")

with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

checked = set()

if PROGRESS_PATH.exists():
    with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
        checked = set(json.load(f))

print("Enter: giu | X: loai | 0-e: sua nhan")
print("Space: de sau | Q: thoat")

# Duyet anh
for row in rows[:]:
    filename = row["file"]
    label = row["label"]

    if label == "trong" and not CHECK_EMPTY:
        continue

    if filename in checked:
        continue

    path = DATASET_DIR / label / filename

    if not path.exists():
        print("Thieu file:", path)
        continue

    image = cv2.imread(str(path))

    if image is None:
        print("Khong doc duoc:", path)
        continue

    preview = cv2.resize(
        image, (384, 384),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = cv2.copyMakeBorder(
        preview, 65, 100, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(35, 35, 35)
    )

    cv2.putText(
        canvas, filename, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1
    )

    cv2.putText(
        canvas, "Nhan: " + label, (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 255), 1
    )

    cv2.putText(
        canvas, "Enter: giu | X: loai | 0-e: sua",
        (10, 430),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (255, 255, 255), 1
    )

    cv2.putText(
        canvas, "Space: de sau | Q: thoat",
        (10, 465),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (255, 255, 255), 1
    )

    print("Kiem tra:", filename, "|", label)

    while True:
        cv2.imshow("Kiem tra dataset", canvas)
        key = cv2.waitKey(0) & 0xFF
        char = chr(key).lower()

        # Thoat
        if char == "q":
            cv2.destroyAllWindows()
            raise SystemExit("Da luu tien do va thoat.")

        # De kiem tra sau
        if key == 32:
            break

        # Giu anh
        if key in (10, 13):
            checked.add(filename)
            save_progress(checked)
            print("Giu:", filename)
            break

        # Loai anh loi
        if char == "x":
            target = REJECTED_DIR / label / filename
            target.parent.mkdir(parents=True, exist_ok=True)

            if target.exists():
                print("File rejected da ton tai!")
                continue

            shutil.move(str(path), str(target))
            rows.remove(row)
            save_csv(rows)

            checked.add(filename)
            save_progress(checked)

            print("Da loai:", filename)
            break

        # Sua nhan
        if char in labels:
            new_label = labels[char]
            target = DATASET_DIR / new_label / filename

            if target != path:
                if target.exists():
                    print("File dich da ton tai!")
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(target))

                row["label"] = new_label
                save_csv(rows)

            checked.add(filename)
            save_progress(checked)

            print("Da sua:", filename, "->", new_label)
            break

cv2.destroyAllWindows()
print("Hoan thanh kiem tra!")
