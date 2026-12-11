
import cv2
import csv
import json
import argparse
import numpy as np
from pathlib import Path

# 1. CAU HINH
BASE = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(
    description="Tao 90 anh crop ban co tuong"
)

parser.add_argument(
    "--image",
    default="data/raw/board_v29.png"
)

parser.add_argument(
    "--output",
    default="runs/board_v29_check"
)

parser.add_argument(
    "--rotate180",
    action="store_true"
)

parser.add_argument(
    "--crop-center",
    choices=["grid", "circle"],
    default="grid"
)

args = parser.parse_args()

IMAGE_PATH = Path(args.image)
OUTPUT_DIR = Path(args.output)

if not IMAGE_PATH.is_absolute():
    IMAGE_PATH = BASE / IMAGE_PATH

if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = BASE / OUTPUT_DIR

CONFIG_PATH = BASE / "configs/board.json"
CROP_DIR = OUTPUT_DIR / "crops"

SCALE = 2
CROP_SIZE = 84
SAVE_SIZE = 96
MARGIN = 56
MAX_DISTANCE = 20

ROWS = 10
COLS = 9

# 2. DOC ANH VA CAU HINH
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Khong tim thay anh: {IMAGE_PATH}"
    )

if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Khong tim thay: {CONFIG_PATH}"
    )

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as f:
    config = json.load(f)

marker_mm = config["marker_corners_mm"]
dx = float(config["spacing_x_mm"])
dy = float(config["spacing_y_mm"])

if dx <= 0 or dy <= 0:
    raise ValueError(
        "Khoang cach giao diem khong hop le!"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

print("=== THONG TIN ===")
print("Anh dau vao:", IMAGE_PATH)
print("Thu muc ket qua:", OUTPUT_DIR)
print("Xoay 180 do:", args.rotate180)
print("Tam crop:", args.crop_center)

# 3. NHAN DIEN ARUCO
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

params = cv2.aruco.DetectorParameters()

params.cornerRefinementMethod = (
    cv2.aruco.CORNER_REFINE_SUBPIX
)

detector = cv2.aruco.ArucoDetector(
    dictionary,
    params
)

corners, ids, _ = detector.detectMarkers(image)

if ids is None:
    raise RuntimeError(
        "Khong tim thay ArUco!"
    )

world_points = []
image_points = []
used_ids = []

for corner, marker_id in zip(
    corners,
    ids.flatten()
):
    key = str(int(marker_id))

    if key not in marker_mm:
        continue

    world_corner = np.asarray(
        marker_mm[key],
        dtype=np.float32
    )

    image_corner = corner.reshape(4, 2)

    if world_corner.shape != (4, 2):
        raise ValueError(
            f"Marker {key} khong du 4 goc!"
        )

    world_points.extend(
        world_corner.tolist()
    )

    image_points.extend(
        image_corner.tolist()
    )

    used_ids.append(key)

if len(used_ids) < 3:
    raise RuntimeError(
        "Can it nhat 3 marker hop le!"
    )

print("Marker su dung:", used_ids)

# 4. TINH HOMOGRAPHY
world = np.asarray(
    world_points,
    dtype=np.float32
)

pixels = np.asarray(
    image_points,
    dtype=np.float32
)

H, mask = cv2.findHomography(
    world,
    pixels,
    cv2.RANSAC,
    3.0
)

if H is None or mask is None:
    raise RuntimeError(
        "Khong tinh duoc Homography!"
    )

inliers = int(mask.sum())

if inliers < 9:
    raise RuntimeError(
        "Homography khong du diem tin cay!"
    )

print("So diem inlier:", inliers)

# 5. HIEU CHINH PHOI CANH
width_mm = (COLS - 1) * dx
height_mm = (ROWS - 1) * dy

width = round(
    width_mm * SCALE
) + 2 * MARGIN

height = round(
    height_mm * SCALE
) + 2 * MARGIN

world_to_warp = np.array([
    [SCALE, 0, MARGIN],
    [0, -SCALE, MARGIN + height_mm * SCALE],
    [0, 0, 1]
], dtype=np.float64)

H_warp = world_to_warp @ np.linalg.inv(H)

warped_before = cv2.warpPerspective(
    image,
    H_warp,
    (width, height),
    borderValue=(255, 255, 255)
)

before_path = (
    OUTPUT_DIR / "board_warped_before_rotation.png"
)

if not cv2.imwrite(
    str(before_path),
    warped_before
):
    raise RuntimeError(
        "Khong luu duoc anh truoc xoay!"
    )

# 6. CHUAN HOA HUONG
if args.rotate180:
    warped = cv2.rotate(
        warped_before,
        cv2.ROTATE_180
    )
else:
    warped = warped_before.copy()

warped_path = OUTPUT_DIR / "board_warped.png"

if not cv2.imwrite(
    str(warped_path),
    warped
):
    raise RuntimeError(
        "Khong luu duoc board_warped.png!"
    )

# 7. TAO 90 GIAO DIEM
points = []

for row in range(ROWS):
    for col in range(COLS):
        if args.rotate180:
            world_col = COLS - 1 - col
            world_row = row
        else:
            world_col = col
            world_row = ROWS - 1 - row

        old_x = (
            MARGIN + world_col * dx * SCALE
        )

        old_y = (
            MARGIN
            + (height_mm - world_row * dy) * SCALE
        )

        if args.rotate180:
            x = round(width - 1 - old_x)
            y = round(height - 1 - old_y)
        else:
            x = round(old_x)
            y = round(old_y)

        if not (
            0 <= x < width
            and 0 <= y < height
        ):
            raise RuntimeError(
                f"Giao diem ({row},{col}) ngoai anh!"
            )

        points.append(
            (row, col, x, y)
        )

if len(points) != ROWS * COLS:
    raise RuntimeError(
        "Khong du 90 giao diem!"
    )

print("So giao diem:", len(points))

# 8. TIM HINH TRON QUAN CO
gray = cv2.cvtColor(
    warped,
    cv2.COLOR_BGR2GRAY
)

gray = cv2.medianBlur(
    gray,
    5
)

circles = cv2.HoughCircles(
    gray,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=45,
    param1=100,
    param2=25,
    minRadius=18,
    maxRadius=38
)

pieces = []

if circles is not None:
    pieces = np.rint(
        circles[0]
    ).astype(int).tolist()

print("So hinh tron phat hien:", len(pieces))

# 9. GHEP HINH TRON VOI GIAO DIEM
candidates = []
matches = {}
used_pieces = set()

for i, (px, py, radius) in enumerate(pieces):
    for j, (row, col, x, y) in enumerate(points):
        distance = float(
            np.hypot(
                px - x,
                py - y
            )
        )

        if distance <= MAX_DISTANCE:
            candidates.append(
                (distance, i, j)
            )

for distance, i, j in sorted(candidates):
    if i in used_pieces:
        continue

    if j in matches:
        continue

    matches[j] = (
        i,
        distance
    )

    used_pieces.add(i)

print("So quan ghep duoc:", len(matches))

# 10. THEM VIEN CHO ANH
pad = CROP_SIZE

padded = cv2.copyMakeBorder(
    warped,
    pad,
    pad,
    pad,
    pad,
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255)
)

# 11. CAT 90 ANH
preview = warped.copy()
saved_count = 0
coordinate_rows = []

for j, (row, col, x, y) in enumerate(points):
    cx = x
    cy = y

    matched = j in matches
    distance = None

    if matched:
        piece_id, distance = matches[j]
        px, py, radius = pieces[piece_id]

        if args.crop_center == "circle":
            cx = int(px)
            cy = int(py)

        cv2.circle(
            preview,
            (int(px), int(py)),
            int(radius),
            (0, 0, 255),
            1
        )

    crop = cv2.getRectSubPix(
        padded,
        (CROP_SIZE, CROP_SIZE),
        (
            float(cx + pad),
            float(cy + pad)
        )
    )

    crop = cv2.resize(
        crop,
        (SAVE_SIZE, SAVE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    filename = (
        f"r{row:02d}_c{col:02d}.png"
    )

    crop_path = CROP_DIR / filename

    if not cv2.imwrite(
        str(crop_path),
        crop
    ):
        raise RuntimeError(
            f"Khong luu duoc: {crop_path}"
        )

    saved_count += 1

    coordinate_rows.append([
        row,
        col,
        filename,
        x,
        y,
        cx,
        cy,
        int(matched),
        (
            ""
            if distance is None
            else round(distance, 2)
        )
    ])

    cv2.circle(
        preview,
        (x, y),
        3,
        (0, 255, 0),
        -1
    )

    cv2.putText(
        preview,
        f"{row},{col}",
        (x + 4, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.3,
        (255, 0, 0),
        1,
        cv2.LINE_AA
    )

# 12. LUU ANH GIAO DIEM
points_path = OUTPUT_DIR / "board_points.png"

if not cv2.imwrite(
    str(points_path),
    preview
):
    raise RuntimeError(
        "Khong luu duoc board_points.png!"
    )

# 13. TAO ANH GHEP 90 CROP
CELL_SIZE = 110
LABEL_HEIGHT = 24

montage = np.full(
    (
        ROWS * (CELL_SIZE + LABEL_HEIGHT),
        COLS * CELL_SIZE,
        3
    ),
    255,
    dtype=np.uint8
)

for row in range(ROWS):
    for col in range(COLS):
        filename = (
            f"r{row:02d}_c{col:02d}.png"
        )

        path = CROP_DIR / filename
        crop = cv2.imread(str(path))

        if crop is None:
            raise RuntimeError(
                f"Khong doc duoc: {path}"
            )

        crop = cv2.resize(
            crop,
            (CELL_SIZE, CELL_SIZE)
        )

        x = col * CELL_SIZE
        y = row * (CELL_SIZE + LABEL_HEIGHT)

        montage[
            y:y + CELL_SIZE,
            x:x + CELL_SIZE
        ] = crop

        cv2.putText(
            montage,
            filename.replace(".png", ""),
            (x + 3, y + CELL_SIZE + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

montage_path = OUTPUT_DIR / "crop_montage.png"

if not cv2.imwrite(
    str(montage_path),
    montage
):
    raise RuntimeError(
        "Khong luu duoc crop_montage.png!"
    )

# 14. LUU TOA DO CSV
with open(
    OUTPUT_DIR / "crop_coordinates.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "row",
        "col",
        "filename",
        "grid_x",
        "grid_y",
        "crop_x",
        "crop_y",
        "hough_matched",
        "hough_distance_px"
    ])

    writer.writerows(coordinate_rows)

# 15. LUU THONG TIN XU LY
metadata = {
    "source_image": str(IMAGE_PATH),
    "rotate180": args.rotate180,
    "crop_center": args.crop_center,
    "rows": ROWS,
    "cols": COLS,
    "origin": "top_left",
    "row_direction": "top_to_bottom",
    "col_direction": "left_to_right",
    "detected_circles": len(pieces),
    "matched_circles": len(matches),
    "saved_crops": saved_count
}

with open(
    OUTPUT_DIR / "orientation.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metadata,
        f,
        ensure_ascii=False,
        indent=2
    )

# 16. HOAN THANH
print("\n=== KET QUA ===")
print("Marker:", used_ids)
print("So diem inlier:", inliers)
print("So giao diem:", len(points))
print("So anh crop:", saved_count)
print("Hinh tron phat hien:", len(pieces))
print("Hinh tron ghep duoc:", len(matches))
print("Tam crop:", args.crop_center)
print("Xoay 180:", args.rotate180)
print("Anh truoc xoay:", before_path)
print("Anh chuan hoa:", warped_path)
print("Anh giao diem:", points_path)
print("Anh ghep crop:", montage_path)
print("Thu muc crop:", CROP_DIR)

print("\nHOAN THANH TAO 90 ANH CROP!")
