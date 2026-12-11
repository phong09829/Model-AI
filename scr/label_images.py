
import argparse
import csv
import os
import re
import shutil
from pathlib import Path

import cv2

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent

CROP_DIR = BASE / "data" / "crops_final"
DATASET_DIR = BASE / "data" / "dataset"
CSV_PATH = BASE / "data" / "labels" / "labels_dataset.csv"


BOARD_ID = 120

IMAGE_SIZE = 192
HEADER_HEIGHT = 45

SHOW_ENHANCED = False

WINDOW = "Gan nhan quan co"

# 3. DANH SACH 15 NHAN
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

FIELDS = [
    "source_id",
    "crop",
    "label",
    "file"
]

# 4. THAM SO CHAY
parser = argparse.ArgumentParser()

parser.add_argument(
    "--board",
    type=int,
    default=BOARD_ID
)

parser.add_argument(
    "--all",
    action="store_true"
)

parser.add_argument(
    "--reset-board",
    action="store_true",
    help="Xoa nhan cu cua board dang chon"
)

args = parser.parse_args()

selected_board = (
    None if args.all else args.board
)

if args.reset_board and selected_board is None:
    raise RuntimeError(
        "Khong duoc --reset-board khi --all"
    )

# 5. DOC DANH SACH ANH CROP
if not CROP_DIR.is_dir():
    raise FileNotFoundError(CROP_DIR)

folders = []

if selected_board is None:
    folders = [
        p
        for p in CROP_DIR.iterdir()
        if p.is_dir()
        and re.fullmatch(r"board_v\d+", p.name)
    ]
else:
    folder = CROP_DIR / f"board_v{selected_board}"

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    folders = [folder]

images = []

for folder in folders:
    board_id = int(folder.name[7:])

    for path in folder.glob("*.png"):
        match = re.fullmatch(
            r"r(\d+)_c(\d+)",
            path.stem
        )

        if match:
            images.append({
                "board_id": board_id,
                "source_id": folder.name,
                "row": int(match.group(1)),
                "col": int(match.group(2)),
                "path": path
            })

images.sort(
    key=lambda item: (
        item["board_id"],
        item["row"],
        item["col"]
    )
)

if not images:
    raise RuntimeError(
        "Khong co anh crop de gan nhan"
    )

# 6. DOC CSV CU
DATASET_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

for label in labels.values():
    (DATASET_DIR / label).mkdir(
        parents=True,
        exist_ok=True
    )

records = {}

if CSV_PATH.is_file():
    with CSV_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)

        if not set(FIELDS).issubset(
            reader.fieldnames or []
        ):
            raise RuntimeError(
                f"CSV sai dinh dang: {CSV_PATH}"
            )

        for row in reader:
            key = (
                row["source_id"],
                row["crop"]
            )

            if row["label"] not in labels.values():
                raise RuntimeError(
                    f"Nhan khong hop le: {row['label']}"
                )

            if key in records:
                raise RuntimeError(
                    f"Nhan trung: {key}"
                )

            records[key] = {
                field: row[field]
                for field in FIELDS
            }

# 7. LUU CSV
def save_csv():
    temp = CSV_PATH.with_suffix(".tmp")

    with temp.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()

        for key in sorted(records):
            writer.writerow(
                records[key]
            )

    os.replace(
        temp,
        CSV_PATH
    )

# 8. XOA NHAN CU CHI CUA BOARD CHUP LAI
if args.reset_board:
    source_id = f"board_v{selected_board}"

    old_keys = [
        key
        for key in records
        if key[0] == source_id
    ]

    old_rows = [
        records.pop(key)
        for key in old_keys
    ]

    save_csv()

    for row in old_rows:
        old_image = (
            DATASET_DIR
            / row["label"]
            / row["file"]
        )

        if old_image.is_file():
            old_image.unlink()

    print(
        f"Da xoa {len(old_rows)} "
        f"nhan cu cua {source_id}"
    )

# 9. LAY KHOA ANH
def image_key(item):
    return (
        item["source_id"],
        item["path"].name
    )

# 10. GAN NHAN
def save_label(item, label):
    key = image_key(item)

    filename = (
        f"{item['source_id']}_{item['path'].name}"
    )

    target = DATASET_DIR / label / filename

    old = records.get(key)

    old_path = (
        DATASET_DIR / old["label"] / old["file"]
        if old else None
    )

    if target.exists() and old_path != target:
        print(
            "File dich da ton tai:",
            target
        )
        return False

    copied = False

    if not target.exists():
        shutil.copy2(
            item["path"],
            target
        )
        copied = True

    records[key] = {
        "source_id": item["source_id"],
        "crop": item["path"].name,
        "label": label,
        "file": filename
    }

    try:
        save_csv()

    except Exception:
        if old is None:
            records.pop(key, None)
        else:
            records[key] = old

        if copied and target.is_file():
            target.unlink()

        raise

    if (
        old_path is not None
        and old_path != target
        and old_path.is_file()
    ):
        old_path.unlink()

    print(
        "Da luu:",
        item["source_id"],
        item["path"].name,
        "->",
        label
    )

    return True

# 11. TAO ANH HIEN THI
def preview_image(item):
    image = cv2.imread(
        str(item["path"])
    )

    if image is None:
        raise RuntimeError(
            f"Khong doc duoc: {item['path']}"
        )

    # 12. TANG TUONG PHAN NEU CAN
    if SHOW_ENHANCED:
        lab = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2LAB
        )

        l, a, b = cv2.split(lab)

        l = cv2.createCLAHE(
            clipLimit=1.5,
            tileGridSize=(4, 4)
        ).apply(l)

        image = cv2.cvtColor(
            cv2.merge((l, a, b)),
            cv2.COLOR_LAB2BGR
        )

    # 13. PHONG TO 192 X 192
    preview = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = cv2.copyMakeBorder(
        preview,
        HEADER_HEIGHT,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(35, 35, 35)
    )

    # 14. CHI HIEN THI BOARD VA VI TRI
    title = (
        f"{item['source_id']} "
        f"r{item['row']:02d} "
        f"c{item['col']:02d}"
    )

    cv2.putText(
        canvas,
        title,
        (7, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return canvas

# 15. TIM ANH CHUA GAN NHAN
def next_unlabeled(start):
    for i in range(
        start,
        len(images)
    ):
        if image_key(images[i]) not in records:
            return i

    return None

i = next_unlabeled(0)

if i is None:
    print(
        "Tat ca anh da gan nhan. "
        "Mo anh cuoi de sua nhan."
    )

    i = len(images) - 1

print(
    f"Board: {selected_board}, "
    f"anh: {len(images)}, "
    f"CSV: {CSV_PATH}"
)

print(
    "0-9, a-e: gan nhan | "
    "Z: lui | Space: bo qua | Q: thoat"
)

cv2.namedWindow(
    WINDOW,
    cv2.WINDOW_AUTOSIZE
)

# 16. GAN NHAN TUNG ANH
while 0 <= i < len(images):
    item = images[i]

    cv2.imshow(
        WINDOW,
        preview_image(item)
    )

    key = cv2.waitKey(0)

    if key < 0:
        continue

    key &= 0xFF
    char = chr(key).lower()

    if char == "q" or key == 27:
        break

    if char == "z":
        i = max(
            0,
            i - 1
        )
        continue

    if key == 32:
        if i < len(images) - 1:
            i += 1
        continue

    if char in labels:
        if save_label(
            item,
            labels[char]
        ):
            next_index = next_unlabeled(
                i + 1
            )

            if next_index is None:
                print(
                    "Khong con anh chua "
                    "gan nhan o phia sau"
                )
                break

            i = next_index

cv2.destroyAllWindows()

done = sum(
    image_key(item) in records
    for item in images
)

print(
    f"Da gan {done}/{len(images)} anh, "
    f"chua gan {len(images) - done}"
)
