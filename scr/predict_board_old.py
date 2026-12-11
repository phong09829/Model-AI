
import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import models, transforms


# 1. DUONG DAN DU AN
BASE = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--board", type=int, default=76)
args = parser.parse_args()

BOARD_ID = args.board
THRESHOLD = 0.90

CROP_DIR = BASE / "data" / "crops_final" / f"board_v{BOARD_ID}"
MODEL_PATH = BASE / "runs" / "resnet18" / "best_model.pt"
CONFIG_PATH = BASE / "configs" / "board_calibrated.json"

WARP_PATH = (
    BASE / "runs" / "geometry_check"
    / f"board_v{BOARD_ID}" / "warped.png"
)

OUTPUT_DIR = BASE / "runs" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. KY HIEU QUAN CO
SYMBOLS = {
    "trong": ".",
    "tuong_do": "TD",
    "si_do": "SD",
    "tuong_voi_do": "TVD",
    "ma_do": "MD",
    "xe_do": "XD",
    "phao_do": "PD",
    "tot_do": "TTD",
    "tuong_den": "TB",
    "si_den": "SB",
    "tuong_voi_den": "TVB",
    "ma_den": "MB",
    "xe_den": "XB",
    "phao_den": "PB",
    "tot_den": "TTB"
}


# 3. NAP MO HINH RESNET18
device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]
image_size = checkpoint["image_size"]

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()


# 4. CHUAN HOA ANH
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 5. DOC KHOANG CACH THUC TE TU CONFIG
with CONFIG_PATH.open("r", encoding="utf-8") as f:
    config = json.load(f)

dx = float(config["spacing_x_mm"])
dy = float(config["spacing_y_mm"])

if dx <= 0 or dy <= 0:
    raise ValueError("Khoang cach giao diem phai lon hon 0")

print("\nHE TOA DO BAN CO")
print("Goc toa do: TOP LEFT")
print("Truc X: sang phai")
print("Truc Y: xuong duoi")
print(f"Khoang cach X: {dx:.3f} mm")
print(f"Khoang cach Y: {dy:.3f} mm")


# 6. DOC DU 90 ANH CROP
images = []

for row in range(10):
    for col in range(9):
        name = f"r{row:02d}_c{col:02d}.png"
        path = CROP_DIR / name

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as img:
            image = transform(img.convert("RGB"))

        images.append(image)


# 7. DU DOAN BANG RESNET18
batch = torch.stack(images).to(device)

with torch.no_grad():
    output = model(batch)

    probabilities = torch.softmax(output, dim=1)

    confidence, predicted_ids = torch.max(
        probabilities,
        dim=1
    )


# 8. TAO MA TRAN BAN CO VA TOA DO MM
board = []
results = []

for row in range(10):
    board_row = []

    for col in range(9):
        index = row * 9 + col

        label = classes[predicted_ids[index].item()]
        score = confidence[index].item()

        # Toa do giao diem theo mm
        x_mm = col * dx
        y_mm = row * dy

        if score < THRESHOLD:
            status = "UNSURE"
            symbol = "?"
        else:
            status = "OK"
            symbol = SYMBOLS[label]

        board_row.append(symbol)

        results.append({
            "row": row,
            "col": col,
            "x_mm": round(x_mm, 3),
            "y_mm": round(y_mm, 3),
            "label": label,
            "confidence": round(score, 4),
            "status": status
        })

    board.append(board_row)


# 9. IN MA TRAN 10 X 9
print(f"\nBOARD: {BOARD_ID}")
print("MA TRAN BAN CO 10 X 9")

print("    ", end="")

for col in range(9):
    print(f"{col:^5}", end="")

print()

for row in range(10):
    print(f"{row:2d}  ", end="")

    for col in range(9):
        print(f"{board[row][col]:^5}", end="")

    print()


# 10. LUU CSV CO TOA DO MM
csv_path = OUTPUT_DIR / f"board_v{BOARD_ID}.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "row",
            "col",
            "x_mm",
            "y_mm",
            "label",
            "confidence",
            "status"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nDA LUU:", csv_path)


# 11. DOC ANH HOMOGRAPHY
image = cv2.imread(str(WARP_PATH))

if image is None:
    raise FileNotFoundError(WARP_PATH)

scale = 2.0
margin = 80


# 12. VE KET QUA LEN BAN CO
for item in results:

    row = item["row"]
    col = item["col"]

    label = item["label"]
    score = item["confidence"]
    status = item["status"]

    # Toa do pixel tren anh warped
    x = round(margin + col * dx * scale)
    y = round(margin + row * dy * scale)

    # Vi tri khong chac chan
    if status == "UNSURE":

        cv2.circle(
            image, (x, y), 25,
            (0, 165, 255), 2
        )

        cv2.putText(
            image,
            "?",
            (x - 10, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 165, 255),
            2
        )
        continue

    # Vi tri trong
    if label == "trong":

        cv2.circle(
            image,
            (x, y),
            3,
            (150, 150, 150),
            -1
        )
        continue

    # Quan do hoac den
    if label.endswith("_do"):
        color = (0, 0, 255)
    else:
        color = (0, 0, 0)

    cv2.circle(
        image,
        (x, y),
        23,
        color,
        2
    )

    cv2.putText(
        image,
        SYMBOLS[label],
        (x - 17, y - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"{score * 100:.0f}%",
        (x - 17, y + 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        color,
        1,
        cv2.LINE_AA
    )


# 13. LUU ANH ANNOTATED
image_path = (
    OUTPUT_DIR
    / f"board_v{BOARD_ID}_annotated.png"
)

if not cv2.imwrite(str(image_path), image):
    raise RuntimeError("Khong luu duoc anh ket qua")

print("Anh ket qua:", image_path)


# 14. KIEM TRA DO TIN CAY
unsure = [
    item for item in results
    if item["status"] == "UNSURE"
]

print("\nKIEM TRA DO TIN CAY")
print("Tong vi tri:", len(results))
print("Vi tri OK:", len(results) - len(unsure))
print("Vi tri UNSURE:", len(unsure))

for item in unsure:
    print(
        f"r{item['row']:02d}_c{item['col']:02d}",
        item["label"],
        f"{item['confidence'] * 100:.1f}%"
    )


# 15. KIEM TRA TOA DO 4 GOC
print("\nKIEM TRA TOA DO MM")

for row, col in [(0, 0), (0, 8), (9, 0), (9, 8)]:
    x_mm = col * dx
    y_mm = row * dy

    print(
        f"r{row:02d}_c{col:02d}: "
        f"X={x_mm:.2f} mm, "
        f"Y={y_mm:.2f} mm"
    )

print("\nHOAN THANH NHAN DIEN VA XUAT TOA DO")
