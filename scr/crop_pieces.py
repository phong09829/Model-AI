
# 1. IMPORT THU VIEN
import argparse
import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


# 2. DUONG DAN
BASE = Path(__file__).resolve().parents[1]

CONFIG_PATH = BASE / "configs" / "board_calibrated.json"
GEOMETRY_DIR = BASE / "runs" / "geometry_check"
CROP_DIR = BASE / "data" / "crops_final"
CHECK_DIR = BASE / "runs" / "crop_final_check"
MANIFEST_PATH = CHECK_DIR / "crop_manifest.csv"


# 3. CAU HINH CROP
ROWS = 10
COLS = 9

SCALE = 2.0
MARGIN = 80

CROP_SIZE = 84
SAVE_SIZE = 96

MAX_SHIFT = 36.0
MIN_RING_SUPPORT = 0.25
MIN_COLOR_DISTANCE = 8.0

# Vi tri can kiem tra chi tiet
DEBUG_ROW = 6
DEBUG_COL = 6

# So vong tron gan nhat can in ra
DEBUG_TOP_K = 5


# 4. CAC COT CUA MANIFEST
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


# 5. DOC CAU HINH BAN CO
def load_board_config():

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    coord = config["coordinate_system"]

    directions = (
        coord.get("origin"),
        coord.get("x_direction"),
        coord.get("y_direction")
    )

    if directions != (
        "top_left",
        "right",
        "down"
    ):
        raise RuntimeError("Sai huong ban co")

    if coord.get("extra_rotation", False):
        raise RuntimeError(
            "Khong cho phep xoay them"
        )

    dx = float(config["spacing_x_mm"])
    dy = float(config["spacing_y_mm"])

    if dx <= 0 or dy <= 0:
        raise RuntimeError(
            "Khoang cach luoi khong hop le"
        )

    width = round(
        8 * dx * SCALE + 2 * MARGIN
    )

    height = round(
        9 * dy * SCALE + 2 * MARGIN
    )

    points = []

    for row in range(ROWS):
        for col in range(COLS):
            x = MARGIN + col * dx * SCALE
            y = MARGIN + row * dy * SCALE

            points.append(
                (
                    row,
                    col,
                    float(x),
                    float(y)
                )
            )

    return width, height, points


# 6. PHAT HIEN VONG TRON HOUGH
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


# 7. TAO DAC TRUNG ANH
def create_features(image):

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

    return magnitude, lab


# 8. DANH GIA VONG TRON
def assess_circle(
    magnitude,
    lab,
    circle
):

    x, y, radius = circle
    h, w = magnitude.shape

    ring = []

    for angle in np.linspace(
        0,
        2 * np.pi,
        72,
        endpoint=False
    ):

        px = round(
            x + radius * np.cos(angle)
        )

        py = round(
            y + radius * np.sin(angle)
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
                    lab[py, px].astype(
                        np.float32
                    )
                )

    for angle in np.linspace(
        0,
        2 * np.pi,
        16,
        endpoint=False
    ):

        px = round(
            x
            + 1.35 * radius * np.cos(angle)
        )

        py = round(
            y
            + 1.35 * radius * np.sin(angle)
        )

        if 0 <= px < w and 0 <= py < h:
            outer.append(
                lab[py, px].astype(
                    np.float32
                )
            )

    if not inner or not outer:
        return support, 0.0

    inner_color = np.median(
        np.asarray(inner),
        axis=0
    )

    outer_color = np.median(
        np.asarray(outer),
        axis=0
    )

    distance = float(
        np.linalg.norm(
            inner_color - outer_color
        )
    )

    return support, distance


# 9. GHEP VONG TRON VOI GIAO DIEM
def assign_circles(
    circles,
    points,
    magnitude,
    lab
):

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

        for grid_id, (_, _, gx, gy) in enumerate(
            points
        ):

            shift = math.hypot(
                px - gx,
                py - gy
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

    # Giu nguyen cach uu tien khoang cach ngan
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
            "circle_id": circle_id,
            "shift": shift,
            "ring_support": -neg_support,
            "color_distance": -neg_color
        }

        used_circles.add(
            circle_id
        )

    return assigned


# 10. LUU ANH HOUGH THO
def save_hough_raw(
    warped,
    circles,
    board_name
):

    debug_image = warped.copy()

    for cx, cy, radius in circles:

        center = (
            round(cx),
            round(cy)
        )

        cv2.circle(
            debug_image,
            center,
            round(radius),
            (255, 0, 255),
            2
        )

        cv2.circle(
            debug_image,
            center,
            3,
            (0, 255, 255),
            -1
        )

    debug_path = (
        CHECK_DIR
        / f"{board_name}_hough_raw.png"
    )

    if not cv2.imwrite(
        str(debug_path),
        debug_image
    ):
        raise RuntimeError(
            "Khong luu duoc anh hough_raw"
        )

    print(
        "Da luu Hough raw:",
        debug_path,
        flush=True
    )


# 11. KIEM TRA VONG TRON GAN MOT GIAO DIEM
def debug_target(
    circles,
    points,
    matches,
    magnitude,
    lab
):

    target_grid_id = None
    target_x = None
    target_y = None

    for grid_id, (row, col, gx, gy) in enumerate(
        points
    ):

        if (
            row == DEBUG_ROW
            and col == DEBUG_COL
        ):
            target_grid_id = grid_id
            target_x = gx
            target_y = gy
            break

    if target_grid_id is None:
        return

    print("\n" + "=" * 48)
    print(
        f"KIEM TRA r{DEBUG_ROW:02d}_c{DEBUG_COL:02d}"
    )
    print("=" * 48)

    print(
        f"Tam luoi: "
        f"({target_x:.2f}, {target_y:.2f})"
    )

    print(
        f"MAX_SHIFT: {MAX_SHIFT:.2f}"
    )

    print(
        f"MIN_RING_SUPPORT: {MIN_RING_SUPPORT:.3f}"
    )

    print(
        f"MIN_COLOR_DISTANCE: {MIN_COLOR_DISTANCE:.3f}"
    )

    if not circles:
        print(
            "HoughCircles khong phat hien vong nao"
        )
        return

    # Tim cac vong tron gan giao diem nhat
    nearest_ids = sorted(
        range(len(circles)),
        key=lambda circle_id: math.hypot(
            circles[circle_id][0] - target_x,
            circles[circle_id][1] - target_y
        )
    )[:DEBUG_TOP_K]

    # Xem moi vong duoc ghep vao o nao
    owners = {}

    for grid_id, match in matches.items():
        owners[match["circle_id"]] = grid_id

    for rank, circle_id in enumerate(
        nearest_ids,
        start=1
    ):

        cx, cy, radius = circles[circle_id]

        shift = math.hypot(
            cx - target_x,
            cy - target_y
        )

        support, color = assess_circle(
            magnitude,
            lab,
            circles[circle_id]
        )

        shift_ok = shift <= MAX_SHIFT
        ring_ok = (
            support >= MIN_RING_SUPPORT
        )
        color_ok = (
            color >= MIN_COLOR_DISTANCE
        )

        reasons = []

        if not shift_ok:
            reasons.append("SHIFT_VUOT_NGUONG")

        if not ring_ok:
            reasons.append("RING_THAP")

        if not color_ok:
            reasons.append("COLOR_THAP")

        owner = owners.get(circle_id)

        if owner is not None:
            owner_row, owner_col, _, _ = (
                points[owner]
            )

            owner_name = (
                f"r{owner_row:02d}_c{owner_col:02d}"
            )

            if owner != target_grid_id:
                reasons.append(
                    "DA_GHEP_SANG_" + owner_name
                )

        else:
            owner_name = "CHUA_GHEP"

        if not reasons and owner is None:
            reasons.append(
                "DAT_NGUONG_NHUNG_CHUA_GHEP"
            )

        if not reasons:
            reasons.append("DAT_NGUONG")

        print(
            f"\nVong gan thu {rank} "
            f"(circle_id={circle_id})"
        )

        print(
            f"  Tam Hough: "
            f"({cx:.2f}, {cy:.2f})"
        )

        print(
            f"  Ban kinh: {radius:.2f} px"
        )

        print(
            f"  Shift: {shift:.2f} px"
        )

        print(
            f"  Ring support: {support:.3f}"
        )

        print(
            f"  Color distance: {color:.3f}"
        )

        print(
            f"  Shift OK: {shift_ok}"
        )

        print(
            f"  Ring OK: {ring_ok}"
        )

        print(
            f"  Color OK: {color_ok}"
        )

        print(
            f"  Da ghep vao: {owner_name}"
        )

        print(
            f"  Ket luan: {', '.join(reasons)}"
        )

    chosen = matches.get(
        target_grid_id
    )

    if chosen is None:
        print(
            "\nKET QUA CROP: GRID_FALLBACK"
        )

    else:
        print(
            "\nKET QUA CROP: CIRCLE"
        )

        print(
            "Circle ID duoc chon:",
            chosen["circle_id"]
        )

    print("=" * 48 + "\n")


# 12. TAO ANH TONG HOP 90 VI TRI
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

        row = item["row"]
        col = item["col"]

        x = col * cell
        y = row * (cell + text_height)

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
            f"r{row:02d}_c{col:02d}",
            (x + 3, y + cell + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 0, 0),
            1
        )

    return sheet


# 13. TAO ANH TAM CROP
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


# 14. DOC MANIFEST CU
def load_manifest():

    manifest = {}

    if not MANIFEST_PATH.is_file():
        return manifest

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "board_id",
            "row",
            "col"
        }

        if not required.issubset(
            reader.fieldnames or []
        ):
            raise RuntimeError(
                "Manifest cu sai dinh dang"
            )

        for entry in reader:

            key = (
                int(entry["board_id"]),
                int(entry["row"]),
                int(entry["col"])
            )

            manifest[key] = entry

    return manifest


# 15. CROP MOT BOARD
def process_board(
    board_id,
    width,
    height,
    points,
    manifest
):

    name = f"board_v{board_id}"

    geometry_dir = (
        GEOMETRY_DIR / name
    )

    geometry_path = (
        geometry_dir / "geometry.json"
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

    warped_path = (
        geometry_dir / "warped.png"
    )

    warped = cv2.imread(
        str(warped_path)
    )

    if (
        warped is None
        or warped.shape[:2] != (height, width)
    ):
        raise RuntimeError(
            "Khong co warped.png dung kich thuoc"
        )

    # 15.1. Phat hien vong tron
    circles = find_circles(
        warped
    )

    # 15.2. Luu anh Hough tho
    save_hough_raw(
        warped,
        circles,
        name
    )

    # 15.3. Tinh dac trung
    magnitude, lab = create_features(
        warped
    )

    # 15.4. Ghep voi giao diem
    matches = assign_circles(
        circles,
        points,
        magnitude,
        lab
    )

    # 15.5. In chan doan cho r06_c06
    debug_target(
        circles,
        points,
        matches,
        magnitude,
        lab
    )

    # 15.6. Them vien cho anh warped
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

    # 15.7. Tao 90 anh crop
    for grid_id, (row, col, gx, gy) in enumerate(
        points
    ):

        match = matches.get(
            grid_id
        )

        if match:
            cx, cy, radius = match["circle"]

        else:
            cx, cy, radius = (
                gx,
                gy,
                None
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

        path = (
            CROP_DIR / name / filename
        )

        items.append({
            "row": row,
            "col": col,
            "center_x": cx,
            "center_y": cy,
            "matched": bool(match),
            "crop": crop,
            "path": path
        })

        entries.append({
            "board_id": board_id,
            "board_name": name,
            "row": row,
            "col": col,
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

    # 15.8. Tao thu muc crop
    board_out = (
        CROP_DIR / name
    )

    board_out.mkdir(
        parents=True,
        exist_ok=True
    )

    # 15.9. Luu 90 anh crop
    for item in items:

        if not cv2.imwrite(
            str(item["path"]),
            item["crop"]
        ):
            raise RuntimeError(
                f"Khong luu duoc: {item['path']}"
            )

    # 15.10. Luu anh sheet
    sheet_path = (
        CHECK_DIR / f"{name}_sheet.png"
    )

    if not cv2.imwrite(
        str(sheet_path),
        make_sheet(items)
    ):
        raise RuntimeError(
            "Khong luu duoc anh sheet"
        )

    # 15.11. Luu anh centers
    centers_path = (
        CHECK_DIR / f"{name}_centers.png"
    )

    if not cv2.imwrite(
        str(centers_path),
        make_centers(warped, items)
    ):
        raise RuntimeError(
            "Khong luu duoc anh centers"
        )

    # 15.12. Cap nhat manifest
    for entry in entries:

        key = (
            board_id,
            entry["row"],
            entry["col"]
        )

        manifest[key] = entry

    print(
        f"{name}: OK | 90 crop | "
        f"Hough={len(matches)} | "
        f"Fallback={90 - len(matches)}",
        flush=True
    )


# 16. LUU MANIFEST
def save_manifest(manifest):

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
                field: manifest[key].get(
                    field,
                    ""
                )
                for field in FIELDS
            })


# 17. CHON BOARD CAN CROP
def get_board_ids():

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

    if args.all:

        folders = sorted(
            (
                p
                for p in GEOMETRY_DIR.glob(
                    "board_v*"
                )
                if p.is_dir()
                and re.fullmatch(
                    r"board_v\d+",
                    p.name
                )
            ),
            key=lambda p: int(
                p.name[7:]
            )
        )

        return [
            int(p.name[7:])
            for p in folders
        ]

    return sorted(
        set(args.ids or [1])
    )


# 18. CHUONG TRINH CHINH
def main():

    board_ids = get_board_ids()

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

    width, height, points = (
        load_board_config()
    )

    manifest = load_manifest()

    ok = 0
    failed = 0

    for board_id in board_ids:

        try:
            process_board(
                board_id,
                width,
                height,
                points,
                manifest
            )

            ok += 1

        except Exception as error:

            failed += 1

            print(
                f"board_v{board_id}: "
                f"FAILED - {error}",
                flush=True
            )

    save_manifest(
        manifest
    )

    print(
        f"\nHoan thanh crop: "
        f"OK={ok}, FAILED={failed}"
    )

    print(
        f"Anh crop: {CROP_DIR}"
    )

    print(
        f"Bao cao: {CHECK_DIR}"
    )

    if failed:
        raise SystemExit(1)


# 19. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
