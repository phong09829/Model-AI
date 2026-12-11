
import subprocess
import sys
from pathlib import Path

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent
SCR = BASE / "scr"

# 2. CHON BOARD TAI DAY
BOARD_ID = 139

# 3. KIEM TRA FILE
image_path = BASE / "data" / "raw" / f"board_v{BOARD_ID}.png"
model_path = BASE / "runs" / "resnet18" / "best_model.pt"
config_path = BASE / "configs" / "board_calibrated.json"

for path in [image_path, model_path, config_path]:
    if not path.is_file():
        raise FileNotFoundError(path)

# 4. CHAY HOMOGRAPHY
print("\nBUOC 1: HOMOGRAPHY", flush=True)

subprocess.run([
    sys.executable,
    "-u",
    str(SCR / "check_board_geometry.py"),
    "--ids",
    str(BOARD_ID)
], cwd=BASE, check=True)

# 5. CROP 90 ANH
print("\nBUOC 2: CROP QUAN CO", flush=True)

subprocess.run([
    sys.executable,
    "-u",
    str(SCR / "crop_pieces.py"),
    "--ids",
    str(BOARD_ID)
], cwd=BASE, check=True)

crop_dir = BASE / "data" / "crops_final" / f"board_v{BOARD_ID}"

if len(list(crop_dir.glob("r??_c??.png"))) != 90:
    raise RuntimeError("Khong du 90 anh crop")

# 6. NHAN DIEN BANG CNN
print("\nBUOC 3: NHAN DIEN CNN", flush=True)

subprocess.run([
    sys.executable,
    "-u",
    str(SCR / "predict_board.py"),
    "--board",
    str(BOARD_ID)
], cwd=BASE, check=True)

# 7. KIEM TRA KET QUA
csv_path = BASE / "runs" / "predictions" / f"board_v{BOARD_ID}.csv"
image_result = BASE / "runs" / "predictions" / f"board_v{BOARD_ID}_annotated.png"

if not csv_path.is_file() or not image_result.is_file():
    raise RuntimeError("Thieu file ket qua")

print("\nHOAN THANH PIPELINE")
print("Board:", BOARD_ID)
print("CSV:", csv_path)
print("Anh:", image_result)
