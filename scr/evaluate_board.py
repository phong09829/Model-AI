
from pathlib import Path
import csv
import cv2
import json

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent
BOARD_ID = 135

WARP_PATH = BASE / "runs" / "geometry_check" / f"board_v{BOARD_ID}" / "warped.png"
PRED_PATH = BASE / "runs" / "predictions" / f"board_v{BOARD_ID}.csv"
CONFIG_PATH = BASE / "configs" / "board_calibrated.json"

OUTPUT_DIR = BASE / "runs" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRUTH_PATH = OUTPUT_DIR / f"board_v{BOARD_ID}_truth.csv"

# 2. PHIM GAN NHAN
LABELS = {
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

# 3. DOC ANH VA CAU HINH
image = cv2.imread(str(WARP_PATH))

if image is None:
    raise FileNotFoundError(WARP_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

dx = config["spacing_x_mm"]
dy = config["spacing_y_mm"]

scale = 2.0
margin = 80

# 4. DOC NHAN THUC TE DA LUU
truth = {}

if TRUTH_PATH.exists():
    with open(TRUTH_PATH, "r", encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            position = (int(item["row"]), int(item["col"]))
            truth[position] = item["label"]

# 5. HAM LUU NHAN THUC TE
def save_truth():
    with open(TRUTH_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "label"])

        for row, col in sorted(truth):
            writer.writerow([row, col, truth[(row, col)]])

# 6. HIEN THI HUONG DAN
print("BOARD:", BOARD_ID)
print("Nhan 0-9, a-e de gan nhan")
print("Nhan Z de quay lai, Q de thoat")
print()

for key, label in LABELS.items():
    print(key, "=", label)

# 7. GAN NHAN CHO 90 GIAO DIEM
i = 0

while i < 90 and (i // 9, i % 9) in truth:
    i += 1

cv2.namedWindow("Kiem tra ban co", cv2.WINDOW_NORMAL)

while i < 90:
    row = i // 9
    col = i % 9

    x = round(margin + col * dx * scale)
    y = round(margin + row * dy * scale)

    # Ve vong tron chi vi tri dang kiem tra
    preview = image.copy()

    cv2.circle(preview, (x, y), 24, (0, 255, 255), 3)

    name = f"r{row:02d}_c{col:02d}"
    old_label = truth.get((row, col), "chua gan")

    cv2.putText(
        preview,
        f"{name} - {old_label}",
        (30, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    cv2.imshow("Kiem tra ban co", preview)

    key = cv2.waitKey(0) & 0xFF
    char = chr(key).lower()

    if char == "q" or key == 27:
        break

    if char == "z":
        i = max(0, i - 1)
        continue

    if char in LABELS:
        truth[(row, col)] = LABELS[char]
        save_truth()
        print(name, "->", LABELS[char])
        i += 1

cv2.destroyAllWindows()

# 8. KIEM TRA DU 90 NHAN
if len(truth) != 90:
    print(f"Da kiem tra {len(truth)}/90 vi tri")
    print("Chay lai de tiep tuc.")
    raise SystemExit()

# 9. DOC KET QUA AI
if not PRED_PATH.exists():
    raise FileNotFoundError(PRED_PATH)

with open(PRED_PATH, "r", encoding="utf-8-sig", newline="") as f:
    predictions = list(csv.DictReader(f))

if len(predictions) != 90:
    raise RuntimeError("CSV du doan phai co du 90 vi tri")

# 10. SO SANH AI VOI NHAN THUC TE
correct = 0
correct_piece = 0
correct_empty = 0
total_piece = 0
total_empty = 0
correct_presence = 0
errors = []

for item in predictions:
    row = int(item["row"])
    col = int(item["col"])

    actual = truth[(row, col)]
    predicted = item["label"]

    if actual == predicted:
        correct += 1
    else:
        errors.append((row, col, actual, predicted))

    if actual == "trong":
        total_empty += 1
        if predicted == "trong":
            correct_empty += 1
    else:
        total_piece += 1
        if actual == predicted:
            correct_piece += 1

    if (actual == "trong") == (predicted == "trong"):
        correct_presence += 1

# 11. IN KET QUA
print()
print("DANH GIA BOARD", BOARD_ID)

print(f"Accuracy: {correct}/90 = {correct / 90 * 100:.2f}%")
print(f"Nhan dung co/trong: {correct_presence}/90 = {correct_presence / 90 * 100:.2f}%")
print(f"Quan dung loai va mau: {correct_piece}/{total_piece}")
print(f"O trong nhan dung: {correct_empty}/{total_empty}")

print()
print("CAC VI TRI NHAN DIEN SAI")

for row, col, actual, predicted in errors:
    print(
        f"r{row:02d}_c{col:02d}",
        "Thuc te:", actual,
        "| AI:", predicted
    )

print()
print("Da luu nhan thuc te:", TRUTH_PATH)
print("HOAN THANH DANH GIA")
