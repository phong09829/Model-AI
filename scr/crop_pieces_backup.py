
import argparse
import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent

CONFIG_PATH = BASE / "configs" / "board_calibrated.json"
GEOMETRY_DIR = BASE / "runs" / "geometry_check"
CROP_DIR = BASE / "data" / "crops_final"
CHECK_DIR = BASE / "runs" / "crop_final_check"
MANIFEST_PATH = CHECK_DIR / "crop_manifest.csv"

# 2. CAU HINH CROP DUY NHAT
ROWS, COLS = 10, 9
SCALE, MARGIN = 2.0, 80

CROP_SIZE, SAVE_SIZE = 84, 96

MAX_SHIFT = 32.0
MIN_RING_SUPPORT = 0.25
MIN_COLOR_DISTANCE = 8.0

# 3. CHON BOARD CAN CROP
parser = argparse.ArgumentParser()

group = parser.add_mutually_exclusive_group()

group.add_argument(
    "--all",
    action="store_true"
)

group.add_argument(
    "--ids",
    nargs="+",
    type=int
)

args = parser.parse_args()

with CONFIG_PATH.open(
    "r",
    encoding="utf-8"
) as f:
    config = json.load(f)

coord = config["coordinate_system"]

if (
    coord.get("origin"),
    coord.get("x_direction"),
    coord.get("y_direction")
) != (
    "top_left",
    "right",
    "down"
):
    raise RuntimeError(
        "Sai huong ban co"
    )

if coord.get("extra_rotation", False):
    raise RuntimeError(
        "Khong cho phep xoay them"
    )

DX = float(config["spacing_x_mm"])
DY = float(config["spacing_y_mm"])

WIDTH = round(
    8 * DX * SCALE + 2 * MARGIN
)

HEIGHT = round(
    9 * DY * SCALE + 2 * MARGIN
)

POINTS = [
    (
        r,
        c,
        float(MARGIN + c * DX * SCALE),
        float(MARGIN + r * DY * SCALE)
    )
    for r in range(ROWS)
    for c in range(COLS)
]

if args.all:
    folders = sorted(
        (
            p
            for p in GEOMETRY_DIR.glob("board_v*")
            if p.is_dir()
            and re.fullmatch(r"board_v\d+", p.name)
        ),
        key=lambda p: int(p.name[7:])
    )

    board_ids = [
        int(p.name[7:])
        for p in folders
    ]
else:
    board_ids = sorted(
        set(args.ids or [1])
    )

if not board_ids:
    raise RuntimeError(
        "Khong co board de crop"
    )

CROP_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECK_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# 4. PHAT HIEN HINH TRON
def find_circles(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.medianBlur(
        gray,
        5
    )

    found = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=45,
        param1=100,
        param2=25,
        minRadius=18,
        maxRadius=38
    )

    if found is None:
        return []

    return [
        tuple(float(v) for v in circle)
        for circle in found[0]
    ]

# 5. LOC DUONG TRON
def assess_circle(magnitude, lab, circle):
    x, y, radius = circle
    h, w = magnitude.shape

    ring = []

    for a in np.linspace(
        0,
        2 * np.pi,
        72,
        endpoint=False
    ):
        px = round(
            x + radius * np.cos(a)
        )
        py = round(
            y + radius * np.sin(a)
        )

        if 0 <= px < w and 0 <= py < h:
            ring.append(
                magnitude[py, px]
            )

    if len(ring) < 54:
        return 0.0, 0.0

    support = float(
        np.mean(
            np.asarray(ring) >= 35
        )
    )

    inner = []
    outer = []

    for dy in (-0.35, 0.0, 0.35):
        for dx in (-0.35, 0.0, 0.35):
            px = round(
                x + dx * radius
            )
            py = round(
                y + dy * radius
            )

            if 0 <= px < w and 0 <= py < h:
                inner.append(
                    lab[py, px].astype(np.float32)
                )

    for a in np.linspace(
        0,
        2 * np.pi,
        16,
        endpoint=False
    ):
        px = round(
            x + 1.35 * radius * np.cos(a)
        )
        py = round(
            y + 1.35 * radius * np.sin(a)
        )

        if 0 <= px < w and 0 <= py < h:
            outer.append(
                lab[py, px].astype(np.float32)
            )

    if not inner or not outer:
        return support, 0.0

    distance = float(
        np.linalg.norm(
            np.median(
                np.asarray(inner),
                axis=0
            )
            -
            np.median(
                np.asarray(outer),
                axis=0
            )
        )
    )

    return support, distance

# 6. GHEP HINH TRON VOI GIAO DIEM
def assign_circles(image, circles):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    gx = cv2.Sobel(
        blurred,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        blurred,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(
        gx,
        gy
    )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    candidates = []

    for circle_id, circle in enumerate(circles):
        support, color = assess_circle(
            magnitude,
            lab,
            circle
        )

        if (
            support < MIN_RING_SUPPORT
            or color < MIN_COLOR_DISTANCE
        ):
            continue

        px, py, _ = circle

        for grid_id, (_, _, x, y) in enumerate(
            POINTS
        ):
            shift = math.hypot(
                px - x,
                py - y
            )

            if shift <= MAX_SHIFT:
                candidates.append(
                    (
                        shift,
                        -support,
                        -color,
                        grid_id,
                        circle_id
                    )
                )

    candidates.sort()

    assigned = {}
    used_circles = set()

    for (
        shift,
        neg_support,
        neg_color,
        grid_id,
        circle_id
    ) in candidates:
        if (
            grid_id in assigned
            or circle_id in used_circles
        ):
            continue

        assigned[grid_id] = {
            "circle": circles[circle_id],
            "shift": shift,
            "ring_support": -neg_support,
            "color_distance": -neg_color
        }

        used_circles.add(
            circle_id
        )

    return assigned

# 7. TAO ANH TONG HOP 90 VI TRI
def make_sheet(items):
    cell = 110
    text_height = 24

    sheet = np.full(
        (
            ROWS * (cell + text_height),
            COLS * cell,
            3
        ),
        255,
        dtype=np.uint8
    )

    for item in items:
        r = item["row"]
        c = item["col"]

        x = c * cell
        y = r * (cell + text_height)

        sheet[
            y:y + cell,
            x:x + cell
        ] = cv2.resize(
            item["crop"],
            (cell, cell),
            interpolation=cv2.INTER_NEAREST
        )

        cv2.putText(
            sheet,
            f"r{r:02d}_c{c:02d}",
            (x + 3, y + cell + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 0, 0),
            1
        )

    return sheet

def make_centers(warped, items):
    result = warped.copy()

    for item in items:
        x = round(
            item["center_x"]
        )
        y = round(
            item["center_y"]
        )

        color = (
            (0, 200, 0)
            if item["matched"]
            else (0, 165, 255)
        )

        cv2.rectangle(
            result,
            (
                x - CROP_SIZE // 2,
                y - CROP_SIZE // 2
            ),
            (
                x + CROP_SIZE // 2,
                y + CROP_SIZE // 2
            ),
            color,
            1
        )

        cv2.circle(
            result,
            (x, y),
            3,
            color,
            -1
        )

    return result

# 8. DOC MANIFEST CU
FIELDS = [
    "board_id",
    "board_name",
    "row",
    "col",
    "grid_x",
    "grid_y",
    "center_x",
    "center_y",
    "shift_px",
    "radius_px",
    "ring_support",
    "color_distance",
    "status",
    "review_reason",
    "crop_path",
    "label"
]

manifest = {}

if MANIFEST_PATH.is_file():
    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)

        if not {
            "board_id",
            "row",
            "col"
        }.issubset(reader.fieldnames or []):
            raise RuntimeError(
                "Manifest cu sai dinh dang"
            )

        for row in reader:
            key = (
                int(row["board_id"]),
                int(row["row"]),
                int(row["col"])
            )

            manifest[key] = row

# 9. CROP TUNG BOARD
ok = 0
failed = 0

for board_id in board_ids:
    name = f"board_v{board_id}"

    try:
        geometry_dir = (
            GEOMETRY_DIR / name
        )

        geometry_path = (
            geometry_dir / "geometry.json"
        )

        warped_path = (
            geometry_dir / "warped.png"
        )

        with geometry_path.open(
            "r",
            encoding="utf-8"
        ) as f:
            geometry = json.load(f)

        if geometry.get("status") != "OK":
            raise RuntimeError(
                "Homography khong OK"
            )

        warped = cv2.imread(
            str(warped_path)
        )

        if (
            warped is None
            or warped.shape[:2] != (HEIGHT, WIDTH)
        ):
            raise RuntimeError(
                "Khong co warped.png dung kich thuoc"
            )

        circles = find_circles(
            warped
        )

        matches = assign_circles(
            warped,
            circles
        )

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

        items = []
        entries = []

        for grid_id, (r, c, gx, gy) in enumerate(
            POINTS
        ):
            match = matches.get(
                grid_id
            )

            if match:
                cx, cy, radius = match["circle"]
            else:
                cx, cy, radius = gx, gy, None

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
                f"r{r:02d}_c{c:02d}.png"
            )

            path = (
                CROP_DIR / name / filename
            )

            items.append({
                "row": r,
                "col": c,
                "center_x": cx,
                "center_y": cy,
                "matched": bool(match),
                "crop": crop,
                "path": path
            })

            entries.append({
                "board_id": board_id,
                "board_name": name,
                "row": r,
                "col": c,
                "grid_x": round(gx, 3),
                "grid_y": round(gy, 3),
                "center_x": round(cx, 3),
                "center_y": round(cy, 3),
                "shift_px": (
                    round(match["shift"], 3)
                    if match else 0
                ),
                "radius_px": (
                    round(radius, 3)
                    if radius else ""
                ),
                "ring_support": (
                    round(match["ring_support"], 3)
                    if match else ""
                ),
                "color_distance": (
                    round(match["color_distance"], 3)
                    if match else ""
                ),
                "status": (
                    "CIRCLE"
                    if match
                    else "GRID_FALLBACK"
                ),
                "review_reason": "",
                "crop_path": (
                    path.relative_to(BASE).as_posix()
                ),
                "label": ""
            })

        if len(items) != 90:
            raise RuntimeError(
                "Khong du 90 crop"
            )

        board_out = (
            CROP_DIR / name
        )

        board_out.mkdir(
            parents=True,
            exist_ok=True
        )

        for item in items:
            if not cv2.imwrite(
                str(item["path"]),
                item["crop"]
            ):
                raise RuntimeError(
                    f"Khong luu duoc: {item['path']}"
                )

        if not cv2.imwrite(
            str(CHECK_DIR / f"{name}_sheet.png"),
            make_sheet(items)
        ):
            raise RuntimeError(
                "Khong luu duoc sheet"
            )

        cv2.imwrite(
            str(CHECK_DIR / f"{name}_centers.png"),
            make_centers(warped, items)
        )

        for entry in entries:
            key = (
                board_id,
                entry["row"],
                entry["col"]
            )

            manifest[key] = entry

        ok += 1

        print(
            f"{name}: OK | 90 crop | "
            f"Hough={len(matches)} | "
            f"Fallback={90 - len(matches)}",
            flush=True
        )

    except Exception as exc:
        failed += 1

        print(
            f"{name}: FAILED - {exc}",
            flush=True
        )

# 10. LUU MANIFEST
with MANIFEST_PATH.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=FIELDS
    )

    writer.writeheader()

    for key in sorted(manifest):
        writer.writerow({
            field: manifest[key].get(field, "")
            for field in FIELDS
        })

print(
    f"Hoan thanh crop: "
    f"OK={ok}, FAILED={failed}"
)

print(f"Anh crop: {CROP_DIR}")
print(f"Bao cao: {CHECK_DIR}")
