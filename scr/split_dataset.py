
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent

CSV_PATH = BASE / "data" / "labels" / "labels_dataset.csv"
DATASET_DIR = BASE / "data" / "dataset"
SPLIT_DIR = BASE / "data" / "splits"

# 2. CAU HINH CHIA DU LIEU
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

FIELDS = ["source_id", "crop", "label", "file"]

LABELS = [
    "trong",
    "tuong_do",
    "si_do",
    "tuong_voi_do",
    "ma_do",
    "xe_do",
    "phao_do",
    "tot_do",
    "tuong_den",
    "si_den",
    "tuong_voi_den",
    "ma_den",
    "xe_den",
    "phao_den",
    "tot_den"
]

# 3. DOC FILE CSV
if not CSV_PATH.is_file():
    raise FileNotFoundError(CSV_PATH)

with CSV_PATH.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:
    reader = csv.DictReader(f)

    if not set(FIELDS).issubset(reader.fieldnames or []):
        raise RuntimeError("CSV thieu cot bat buoc")

    rows = [
        {field: row[field] for field in FIELDS}
        for row in reader
    ]

if not rows:
    raise RuntimeError("CSV khong co du lieu")

# 4. KIEM TRA NHAN VA ANH
seen = set()
board_data = defaultdict(list)

for row in rows:
    if row["label"] not in LABELS:
        raise RuntimeError(
            f"Nhan khong hop le: {row['label']}"
        )

    key = (row["source_id"], row["crop"])

    if key in seen:
        raise RuntimeError(f"Anh bi trung: {key}")

    seen.add(key)

    image_path = (
        DATASET_DIR / row["label"] / row["file"]
    )

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    board_data[row["source_id"]].append(row)

# 5. CHIA THEO BOARD
boards = sorted(board_data.keys())
n_boards = len(boards)

if n_boards < 3:
    raise RuntimeError(
        "Can it nhat 3 board de chia Train/Val/Test"
    )

n_train = round(n_boards * TRAIN_RATIO)
n_val = round(n_boards * VAL_RATIO)
n_test = n_boards - n_train - n_val

if min(n_train, n_val, n_test) < 1:
    raise RuntimeError("So board khong du de chia")

# 6. THU CHIA DE MOI TAP CO DU 15 LOP
def split_has_all_labels(selected_boards):
    present = set()

    for board in selected_boards:
        present.update(
            row["label"]
            for row in board_data[board]
        )

    return set(LABELS).issubset(present)

result = None

for attempt in range(10000):
    shuffled = boards.copy()
    random.Random(SEED + attempt).shuffle(shuffled)

    train_boards = shuffled[:n_train]

    val_boards = shuffled[
        n_train:n_train + n_val
    ]

    test_boards = shuffled[
        n_train + n_val:
    ]

    if (
        split_has_all_labels(train_boards)
        and split_has_all_labels(val_boards)
        and split_has_all_labels(test_boards)
    ):
        result = {
            "train": train_boards,
            "val": val_boards,
            "test": test_boards
        }
        break

if result is None:
    raise RuntimeError(
        "Khong tim duoc cach chia de ca 3 tap "
        "deu co du 15 lop. Can kiem tra nhan "
        "theo tung board."
    )

# 7. TAO THU MUC SPLITS
SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# 8. LUU CSV CHO TUNG TAP
all_assigned = set()

for split_name, split_boards in result.items():
    split_rows = []

    for board in split_boards:
        if board in all_assigned:
            raise RuntimeError(
                f"Board bi trung giua cac tap: {board}"
            )

        all_assigned.add(board)
        split_rows.extend(board_data[board])

    split_rows.sort(
        key=lambda row: (
            row["source_id"],
            row["crop"]
        )
    )

    output_path = (
        SPLIT_DIR / f"{split_name}.csv"
    )

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(split_rows)

    counts = Counter(
        row["label"]
        for row in split_rows
    )

    print()
    print(f"TAP {split_name.upper()}")
    print(f"So board: {len(split_boards)}")
    print(f"So anh: {len(split_rows)}")
    print(f"So lop: {len(counts)}/15")

    for label in LABELS:
        print(
            f"  {label:16s}: {counts[label]}"
        )

    print(f"Da luu: {output_path}")

# 9. KIEM TRA KHONG TRUNG BOARD
assert len(all_assigned) == n_boards

print()
print("HOAN THANH CHIA DU LIEU")
print(f"Tong anh: {len(rows)}")
print(f"Tong board: {n_boards}")
print("Khong co board trung giua cac tap.")
print("Anh goc trong data/dataset duoc giu nguyen.")
