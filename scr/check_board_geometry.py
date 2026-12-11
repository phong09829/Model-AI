
import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

# 1. CAU HINH DUONG DAN
BASE = Path(__file__).resolve().parent.parent

RAW_DIR = BASE / "data" / "raw"
CONFIG_PATH = BASE / "configs" / "board_calibrated.json"
OUTPUT_DIR = BASE / "runs" / "geometry_check"

# 2. CAU HINH BAN CO
ROWS = 10
COLS = 9

SCALE = 2.0
MARGIN = 80

MIN_MARKERS = 3
MAX_RMS_PX = 3.0
MAX_GRID_OUTSIDE = 0

SAMPLE_IDS = [1, 13, 63, 115, 118]

# 3. DOC THAM SO CHAY
parser = argparse.ArgumentParser(
    description="Kiem tra Homography tren anh ban co"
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

args = parser.parse_args()

# 4. KIEM TRA FILE
if not RAW_DIR.is_dir():
    raise FileNotFoundError(
        f"Khong tim thay: {RAW_DIR}"
    )

if not CONFIG_PATH.is_file():
    raise FileNotFoundError(
        f"Khong tim thay: {CONFIG_PATH}"
    )

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# 5. DOC CAU HINH MOI
with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as f:
    config = json.load(f)

coordinate_system = config.get(
    "coordinate_system"
)

if not isinstance(coordinate_system, dict):
    raise RuntimeError(
        "Cau hinh chua co coordinate_system. "
        "Khong duoc su dung file hieu chuan cu."
    )

if (
    coordinate_system.get("origin") != "top_left"
    or coordinate_system.get("x_direction") != "right"
    or coordinate_system.get("y_direction") != "down"
):
    raise RuntimeError(
        "He toa do khong dung: "
        "can top_left, right, down"
    )

if (
    int(coordinate_system.get("rows", 0)) != ROWS
    or int(coordinate_system.get("cols", 0)) != COLS
):
    raise RuntimeError(
        "So hang hoac cot khong khop"
    )

dx = float(config["spacing_x_mm"])
dy = float(config["spacing_y_mm"])

board_w = (COLS - 1) * dx
board_h = (ROWS - 1) * dy

warp_width = int(
    round(board_w * SCALE + 2 * MARGIN)
)

warp_height = int(
    round(board_h * SCALE + 2 * MARGIN)
)

# 6. DOC TOA DO MARKER TU CAU HINH
marker_world = {}

for marker_id_text, points in config[
    "marker_corners_mm"
].items():
    marker_id = int(marker_id_text)

    points = np.asarray(
        points,
        dtype=np.float32
    )

    if points.shape != (4, 2):
        raise RuntimeError(
            f"Marker {marker_id} sai dinh dang"
        )

    if not np.isfinite(points).all():
        raise RuntimeError(
            f"Marker {marker_id} co toa do khong hop le"
        )

    marker_world[marker_id] = points

if len(marker_world) < MIN_MARKERS:
    raise RuntimeError(
        "Cau hinh can it nhat 3 marker"
    )

# 7. KHOI TAO ARUCO
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

def detect_markers(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    variants = [
        ("original", image, 1.0),
        ("clahe", clahe.apply(gray), 1.0),
        ("equalized", cv2.equalizeHist(gray), 1.0),
        (
            "upscaled",
            cv2.resize(
                image,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            ),
            2.0
        )
    ]

    best_found = {}
    best_method = ""

    for method, processed, factor in variants:
        params = cv2.aruco.DetectorParameters()

        params.cornerRefinementMethod = (
            cv2.aruco.CORNER_REFINE_SUBPIX
        )

        detector = cv2.aruco.ArucoDetector(
            dictionary,
            params
        )

        corners, ids, _ = detector.detectMarkers(
            processed
        )

        found = {}

        if ids is not None:
            for marker_id, corner in zip(
                ids.flatten(),
                corners
            ):
                marker_id = int(marker_id)

                if marker_id not in marker_world:
                    continue

                found[marker_id] = (
                    corner.reshape(4, 2).astype(
                        np.float32
                    ) / factor
                )

        if len(found) > len(best_found):
            best_found = found
            best_method = method

        if len(best_found) == len(marker_world):
            break

    return best_found, best_method

# 8. TIM CAC ANH BOARD_V
image_map = {}

for path in RAW_DIR.iterdir():
    if not path.is_file():
        continue

    if path.suffix.lower() not in {
        ".png", ".jpg", ".jpeg"
    }:
        continue

    match = re.fullmatch(
        r"board_v(\d+)",
        path.stem.lower()
    )

    if match is None:
        continue

    image_id = int(match.group(1))

    if image_id in image_map:
        raise RuntimeError(
            f"Trung ma anh: {image_id}"
        )

    image_map[image_id] = path

if args.all:
    selected_ids = sorted(image_map)

elif args.ids:
    selected_ids = sorted(set(args.ids))

else:
    selected_ids = [
        image_id
        for image_id in SAMPLE_IDS
        if image_id in image_map
    ]

if not selected_ids:
    raise RuntimeError(
        "Khong tim thay anh can kiem tra"
    )

missing_ids = [
    image_id
    for image_id in selected_ids
    if image_id not in image_map
]

if missing_ids:
    raise FileNotFoundError(
        f"Thieu anh: {missing_ids}"
    )

# 9. HE TOA DO WORLD SANG WARP
# X TANG SANG PHAI, Y TANG XUONG DUOI
world_to_warp = np.array([
    [SCALE, 0, MARGIN],
    [0, SCALE, MARGIN],
    [0, 0, 1]
], dtype=np.float64)

# 10. TAO 90 GIAO DIEM
grid_world = np.array(
    [
        [col * dx, row * dy]
        for row in range(ROWS)
        for col in range(COLS)
    ],
    dtype=np.float32
).reshape(-1, 1, 2)

# 11. HAM VE LUOI
def draw_grid(image, points):
    preview = image.copy()

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(ROWS, COLS, 2)

    for row in range(ROWS):
        for col in range(COLS):
            x, y = np.rint(
                points[row, col]
            ).astype(int)

            cv2.circle(
                preview,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

            if col < COLS - 1:
                x2, y2 = np.rint(
                    points[row, col + 1]
                ).astype(int)

                cv2.line(
                    preview,
                    (x, y),
                    (x2, y2),
                    (255, 0, 0),
                    1
                )

            if row < ROWS - 1:
                x2, y2 = np.rint(
                    points[row + 1, col]
                ).astype(int)

                cv2.line(
                    preview,
                    (x, y),
                    (x2, y2),
                    (255, 0, 0),
                    1
                )

        x0, y0 = np.rint(
            points[row, 0]
        ).astype(int)

        cv2.putText(
            preview,
            f"r{row:02d}",
            (max(2, x0 - 42), y0 + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 255),
            1
        )

    for col in range(COLS):
        x0, y0 = np.rint(
            points[0, col]
        ).astype(int)

        cv2.putText(
            preview,
            f"c{col:02d}",
            (max(2, x0 - 14), max(14, y0 - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 0, 0),
            1
        )

    return preview

# 12. HAM LUU ANH
def save_image(path, image):
    success = cv2.imwrite(
        str(path),
        image
    )

    if not success:
        raise RuntimeError(
            f"Khong luu duoc anh: {path}"
        )

# 13. BAT DAU KIEM TRA
results = []

print("KIEM TRA HOMOGRAPHY MOI")
print("Tong anh:", len(selected_ids))
print("Marker trong cau hinh:", sorted(marker_world))
print("He toa do: TOP LEFT, X RIGHT, Y DOWN")
print("Xoay hoac lat bo sung: KHONG")

for index, image_id in enumerate(
    selected_ids,
    start=1
):
    image_path = image_map[image_id]
    image_output = OUTPUT_DIR / image_path.stem

    image_output.mkdir(
        parents=True,
        exist_ok=True
    )

    status = "FAILED"
    note = ""
    method = ""
    found_ids = []
    rms_px = None
    grid_inside = 0
    inliers = 0

    try:
        # 14. DOC ANH
        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            raise RuntimeError(
                "Khong doc duoc anh"
            )

        # 15. PHAT HIEN MARKER
        found, method = detect_markers(
            image
        )

        found_ids = sorted(found)

        if len(found_ids) < MIN_MARKERS:
            raise RuntimeError(
                f"Chi tim thay {len(found_ids)} "
                "marker trong cau hinh"
            )

        # 16. TAO DIEM TUONG UNG
        world_points = []
        camera_points = []

        for marker_id in found_ids:
            world_points.extend(
                marker_world[marker_id]
            )

            camera_points.extend(
                found[marker_id]
            )

        world_points = np.asarray(
            world_points,
            dtype=np.float32
        )

        camera_points = np.asarray(
            camera_points,
            dtype=np.float32
        )

        # 17. TINH HOMOGRAPHY
        H, mask = cv2.findHomography(
            world_points,
            camera_points,
            cv2.RANSAC,
            3.0
        )

        if H is None or mask is None:
            raise RuntimeError(
                "Khong tinh duoc Homography"
            )

        inliers = int(mask.sum())

        if inliers < 8:
            raise RuntimeError(
                "Homography khong du inlier"
            )

        # 18. TINH SAI SO MARKER
        projected = cv2.perspectiveTransform(
            world_points.reshape(-1, 1, 2),
            H
        ).reshape(-1, 2)

        errors = np.linalg.norm(
            projected - camera_points,
            axis=1
        )

        valid_mask = (
            mask.reshape(-1).astype(bool)
        )

        rms_px = float(
            np.sqrt(
                np.mean(
                    errors[valid_mask] ** 2
                )
            )
        )

        # 19. CHIEU 90 DIEM LEN ANH GOC
        raw_grid = cv2.perspectiveTransform(
            grid_world,
            H
        )

        height, width = image.shape[:2]

        grid_inside = int(sum(
            bool(
                0 <= float(x) < width
                and 0 <= float(y) < height
            )
            for x, y in raw_grid.reshape(-1, 2)
        ))

        raw_preview = draw_grid(
            image,
            raw_grid
        )

        # 20. TAO ANH WARP
        image_to_warp = (
            world_to_warp @ np.linalg.inv(H)
        )

        warped = cv2.warpPerspective(
            image,
            image_to_warp,
            (warp_width, warp_height),
            flags=cv2.INTER_LINEAR
        )

        # 21. VE LUOI TREN ANH WARP
        warp_grid = cv2.perspectiveTransform(
            grid_world,
            world_to_warp
        )

        warped_preview = draw_grid(
            warped,
            warp_grid
        )

        # 22. LUU KET QUA HINH ANH
        save_image(
            image_output / "raw_grid.png",
            raw_preview
        )

        save_image(
            image_output / "warped.png",
            warped
        )

        save_image(
            image_output / "warped_grid.png",
            warped_preview
        )

        # 23. DANH GIA HINH HOC
        outside = (
            ROWS * COLS - grid_inside
        )

        if (
            rms_px <= MAX_RMS_PX
            and outside <= MAX_GRID_OUTSIDE
        ):
            status = "OK"
        else:
            status = "REVIEW"
            note = "Can xem lai RMS hoac giao diem"

        # 24. LUU JSON CUA ANH
        image_info = {
            "image": image_path.name,
            "image_id": int(image_id),
            "marker_ids": [
                int(value)
                for value in found_ids
            ],
            "marker_method": str(method),
            "marker_count": int(len(found_ids)),
            "inliers": int(inliers),
            "rms_px": float(rms_px),
            "grid_inside": int(grid_inside),
            "warp_width": int(warp_width),
            "warp_height": int(warp_height),
            "coordinate_system": {
                "origin": "top_left",
                "x_direction": "right",
                "y_direction": "down"
            },
            "status": status
        }

        with open(
            image_output / "geometry.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                image_info,
                f,
                indent=2,
                ensure_ascii=False
            )

    except Exception as exc:
        status = "FAILED"
        note = str(exc)

    # 25. LUU KET QUA BAO CAO
    results.append({
        "image_id": int(image_id),
        "image": image_path.name,
        "markers": len(found_ids),
        "marker_ids": ",".join(
            str(value) for value in found_ids
        ),
        "method": method,
        "inliers": int(inliers),
        "rms_px": (
            round(float(rms_px), 3)
            if rms_px is not None else ""
        ),
        "grid_inside": int(grid_inside),
        "status": status,
        "note": note
    })

    print(
        f"[{index}/{len(selected_ids)}] "
        f"{image_path.name} | "
        f"markers={found_ids} | "
        f"rms={round(rms_px, 3) if rms_px is not None else 'N/A'} | "
        f"grid={grid_inside}/90 | "
        f"{status}",
        flush=True
    )

    if note:
        print("Ghi chu:", note)

# 26. LUU BAO CAO CSV
report_path = (
    OUTPUT_DIR / "geometry_report.csv"
)

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_id",
            "image",
            "markers",
            "marker_ids",
            "method",
            "inliers",
            "rms_px",
            "grid_inside",
            "status",
            "note"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# 27. TONG KET
ok_count = sum(
    row["status"] == "OK"
    for row in results
)

review_count = sum(
    row["status"] == "REVIEW"
    for row in results
)

failed_count = sum(
    row["status"] == "FAILED"
    for row in results
)

print("\nTONG KET HOMOGRAPHY")
print("Tong anh:", len(results))
print("OK:", ok_count)
print("REVIEW:", review_count)
print("FAILED:", failed_count)
print("Bao cao:", report_path)
print("HOAN THANH")
