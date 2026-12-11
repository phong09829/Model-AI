
import csv
import json
import re
import sys
import subprocess
import argparse
from pathlib import Path

# 1. CAU HINH
BASE = Path(__file__).resolve().parent.parent

RAW_DIR = BASE / "data/raw"
CROP_SCRIPT = BASE / "scr/crop_pieces.py"
OUTPUT_ROOT = BASE / "runs/boards_standardized"
OVERRIDE_PATH = BASE / "configs/board_orientation.csv"

SAMPLE_IDS = [1, 29, 50, 99, 100, 101, 102, 118]
ROWS = 10
COLS = 9

parser = argparse.ArgumentParser(
    description="Xu ly va chuan hoa tat ca anh ban co"
)

selection = parser.add_mutually_exclusive_group()

selection.add_argument(
    "--all",
    action="store_true"
)

selection.add_argument(
    "--ids",
    nargs="+",
    type=int
)

parser.add_argument(
    "--crop-center",
    choices=["grid", "circle"],
    default="grid"
)

args = parser.parse_args()

# 2. KIEM TRA DUONG DAN
if not RAW_DIR.is_dir():
    raise FileNotFoundError(
        f"Khong tim thay thu muc: {RAW_DIR}"
    )

if not CROP_SCRIPT.is_file():
    raise FileNotFoundError(
        f"Khong tim thay chuong trinh: {CROP_SCRIPT}"
    )

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

# 3. TIM TAT CA ANH NGUON
extensions = {".png", ".jpg", ".jpeg"}

images_by_id = {}

for path in RAW_DIR.iterdir():
    if not path.is_file():
        continue

    if path.suffix.lower() not in extensions:
        continue

    match = re.fullmatch(
        r"board_v(\d+)",
        path.stem.lower()
    )

    if match is None:
        continue

    image_id = int(match.group(1))

    if image_id in images_by_id:
        raise RuntimeError(
            f"Trung ma anh: board_v{image_id}"
        )

    images_by_id[image_id] = path

if not images_by_id:
    raise RuntimeError(
        "Khong tim thay anh board_v trong data/raw!"
    )

# 4. DOC CAU HINH NGOAI LE
overrides = {}

if OVERRIDE_PATH.is_file():
    with open(
        OVERRIDE_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)

        for item in reader:
            image_id = int(item["image_id"])
            value = item["rotate180"].strip()

            if value not in ("0", "1"):
                raise ValueError(
                    f"Sai rotate180 tai anh {image_id}"
                )

            overrides[image_id] = value == "1"

# 5. XAC DINH QUY TAC HUONG
def get_rotation(image_id):
    if image_id in overrides:
        return overrides[image_id]

    if 1 <= image_id <= 100:
        return True

    if 101 <= image_id <= 118:
        return False

    raise ValueError(
        f"Chua co quy tac xoay cho anh {image_id}"
    )

# 6. CHON ANH CAN XU LY
if args.all:
    selected_ids = sorted(images_by_id)

elif args.ids:
    selected_ids = sorted(set(args.ids))

else:
    selected_ids = [
        image_id
        for image_id in SAMPLE_IDS
        if image_id in images_by_id
    ]

missing_ids = [
    image_id
    for image_id in selected_ids
    if image_id not in images_by_id
]

if missing_ids:
    raise FileNotFoundError(
        f"Khong tim thay cac anh: {missing_ids}"
    )

if not selected_ids:
    raise RuntimeError("Khong co anh de xu ly!")

print("=== XU LY TOAN BO BAN CO ===")
print("Tong anh nguon:", len(images_by_id))
print("So anh duoc chon:", len(selected_ids))
print("Tam crop:", args.crop_center)
print("Thu muc ket qua:", OUTPUT_ROOT)

# 7. XU LY TUNG ANH
results = []

for index, image_id in enumerate(
    selected_ids,
    start=1
):
    image_path = images_by_id[image_id]
    output_dir = OUTPUT_ROOT / image_path.stem
    crop_dir = output_dir / "crops"

    rotate180 = get_rotation(image_id)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    crop_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"\n[{index}/{len(selected_ids)}] "
        f"{image_path.name} | "
        f"Xoay 180: {rotate180}",
        flush=True
    )

    # 8. XOA KET QUA CROP CU DE TRANH DEM NHAM
    for path in crop_dir.glob("r??_c??.png"):
        path.unlink()

    metadata_path = output_dir / "orientation.json"

    if metadata_path.exists():
        metadata_path.unlink()

    # 9. TAO LENH GOI CHUONG TRINH CROP
    command = [
        sys.executable,
        str(CROP_SCRIPT),
        "--image",
        str(image_path),
        "--output",
        str(output_dir),
        "--crop-center",
        args.crop_center
    ]

    if rotate180:
        command.append("--rotate180")

    status = "FAILED"
    crop_count = 0
    marker_count = 0
    inlier_count = 0
    error = ""

    # 10. CHAY VA DOC KET QUA
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180
        )

        log_text = (
            result.stdout
            + "\n"
            + result.stderr
        )

        (output_dir / "processing.log").write_text(
            log_text,
            encoding="utf-8"
        )

        crop_count = len(
            list(crop_dir.glob("r??_c??.png"))
        )

        if result.returncode != 0:
            error = (
                result.stderr.strip()
                or result.stdout.strip()
                or "Chuong trinh crop that bai"
            )

        elif not metadata_path.is_file():
            error = "Thieu orientation.json"

        else:
            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as f:
                metadata = json.load(f)

            marker_count = len(
                metadata.get("markers", [])
            )

            inlier_count = int(
                metadata.get("homography_inliers", 0)
            )

            required_files = [
                "board_warped.png",
                "board_points.png",
                "crop_montage.png"
            ]

            files_ok = all(
                (output_dir / name).is_file()
                for name in required_files
            )

            metadata_ok = (
                metadata.get("rotate180") == rotate180
                and metadata.get("crop_center")
                == args.crop_center
                and metadata.get("saved_crops") == 90
            )

            if (
                crop_count == ROWS * COLS
                and files_ok
                and metadata_ok
            ):
                status = "SUCCESS"
            else:
                error = "Ket qua crop khong day du"

    except Exception as exc:
        error = str(exc)

        (output_dir / "processing.log").write_text(
            error,
            encoding="utf-8"
        )

    # 11. GHI NHAN TRANG THAI
    results.append([
        image_id,
        image_path.name,
        int(rotate180),
        args.crop_center,
        marker_count,
        inlier_count,
        crop_count,
        status,
        error[-1000:]
    ])

    print("Trang thai:", status)
    print("So crop:", crop_count)

    if status == "FAILED":
        print("Loi:", error[-1000:])

# 12. LUU BAO CAO TONG HOP
summary_path = (
    OUTPUT_ROOT / "processing_summary.csv"
)

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "image_id",
        "image",
        "rotate180",
        "crop_center",
        "marker_count",
        "homography_inliers",
        "crop_count",
        "status",
        "error"
    ])

    writer.writerows(results)

# 13. TONG KET
success_count = sum(
    row[7] == "SUCCESS"
    for row in results
)

failed_count = len(results) - success_count

print("\n=== TONG KET ===")
print("Da xu ly:", len(results))
print("Thanh cong:", success_count)
print("That bai:", failed_count)
print("Bao cao:", summary_path)

if failed_count > 0:
    print("Can kiem tra cac anh FAILED!")

print("HOAN THANH!")
