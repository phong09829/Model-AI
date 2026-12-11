
import sys
import csv
import subprocess
import argparse
from pathlib import Path

# 1. CAU HINH
BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data/raw"
CROP_SCRIPT = BASE / "scr/crop_pieces.py"
OUTPUT_ROOT = BASE / "runs/boards_processed"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--rotate180",
    action="store_true"
)

parser.add_argument(
    "--crop-center",
    choices=["grid", "circle"],
    default="grid"
)

parser.add_argument(
    "--limit",
    type=int,
    default=0
)

args = parser.parse_args()

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# 2. TIM TOAN BO ANH
extensions = {".png", ".jpg", ".jpeg"}

images = sorted(
    [
        path for path in RAW_DIR.iterdir()
        if path.is_file()
        and path.stem.lower().startswith("board_v")
        and path.suffix.lower() in extensions
    ],
    key=lambda path: path.name.lower()
)

if args.limit > 0:
    images = images[:args.limit]

print("=== XU LY ANH BAN CO ===")
print("So anh tim thay:", len(images))

# 3. XU LY TUNG ANH
results = []

for index, image_path in enumerate(images, start=1):
    output_dir = OUTPUT_ROOT / image_path.stem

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

    if args.rotate180:
        command.append("--rotate180")

    print(
        f"[{index}/{len(images)}] {image_path.name}",
        flush=True
    )

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180
        )

        crops = list(
            (output_dir / "crops").glob("r??_c??.png")
        )

        status = (
            "SUCCESS"
            if result.returncode == 0 and len(crops) == 90
            else "FAILED"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        (output_dir / "processing.log").write_text(
            result.stdout + "\n" + result.stderr,
            encoding="utf-8"
        )

        results.append([
            image_path.name,
            int(args.rotate180),
            len(crops),
            status
        ])

        print("Trang thai:", status)

    except Exception as exc:
        print("Loi:", exc)

        results.append([
            image_path.name,
            int(args.rotate180),
            0,
            "FAILED"
        ])

# 4. LUU BAO CAO
summary_path = OUTPUT_ROOT / "processing_summary.csv"

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "image",
        "rotate180",
        "crop_count",
        "status"
    ])

    writer.writerows(results)

# 5. HOAN THANH
success_count = sum(
    row[3] == "SUCCESS"
    for row in results
)

print("\n=== TONG KET ===")
print("Tong anh:", len(results))
print("Thanh cong:", success_count)
print("That bai:", len(results) - success_count)
print("Bao cao:", summary_path)
