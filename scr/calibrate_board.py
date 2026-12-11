
import cv2
import json
import os
import numpy as np
from pathlib import Path

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE / "data" / "raw" / "board.png"
CONFIG_PATH = BASE / "configs" / "board_calibrated.json"

# 2. KICH THUOC LUOI BAN CO (MM)
# Do tu giao diem ngoai cung den giao diem ngoai cung
BOARD_WIDTH_MM = 325.0
BOARD_HEIGHT_MM = 368.0

ROWS = 10
COLS = 9

DX = BOARD_WIDTH_MM / (COLS - 1)
DY = BOARD_HEIGHT_MM / (ROWS - 1)

MARKER_IDS = {1, 2, 3}

# 3. DOC ANH BAN CO TRONG
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# 4. PHAT HIEN ARUCO
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

detector = cv2.aruco.ArucoDetector(
    dictionary,
    params
)

def detect_markers(img):
    found = {}

    versions = [img]

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(gray)

    versions.append(enhanced)

    for version in versions:
        corners, ids, _ = detector.detectMarkers(
            version
        )

        if ids is None:
            continue

        for corner, marker_id in zip(
            corners,
            ids.flatten()
        ):
            marker_id = int(marker_id)

            if (
                marker_id in MARKER_IDS
                and marker_id not in found
            ):
                found[marker_id] = (
                    corner.reshape(4, 2).astype(np.float32)
                )

    return found

markers = detect_markers(image)

if not MARKER_IDS.issubset(markers):
    raise RuntimeError(
        f"Thieu marker. Da tim: {sorted(markers)}"
    )

# 5. CHON BON GIAO DIEM
selected = []

POINT_NAMES = [
    "Tren trai r00_c00",
    "Tren phai r00_c08",
    "Duoi phai r09_c08",
    "Duoi trai r09_c00"
]

WINDOW = "Hieu chuan 4 giao diem"

def mouse_callback(event, x, y, flags, userdata):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if len(selected) >= 4:
        return

    selected.append([float(x), float(y)])

    print(
        f"Diem {len(selected)}: "
        f"{POINT_NAMES[len(selected) - 1]} "
        f"({x}, {y})"
    )

cv2.namedWindow(
    WINDOW,
    cv2.WINDOW_AUTOSIZE
)

cv2.setMouseCallback(
    WINDOW,
    mouse_callback
)

print("Chon 4 GIAO DIEM DUONG KE, khong chon mep ban.")
print("1. Tren trai")
print("2. Tren phai")
print("3. Duoi phai")
print("4. Duoi trai")
print("U: lui 1 diem | R: chon lai")
print("Enter: kiem tra | Q: huy")

confirmed = False

while True:
    display = image.copy()

    for i, (x, y) in enumerate(selected):
        point = (round(x), round(y))

        cv2.circle(
            display,
            point,
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            display,
            str(i + 1),
            (point[0] + 7, point[1] - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    if len(selected) < 4:
        message = POINT_NAMES[len(selected)]
    else:
        message = "Nhan ENTER de kiem tra"

    cv2.rectangle(
        display,
        (0, 0),
        (display.shape[1], 32),
        (35, 35, 35),
        -1
    )

    cv2.putText(
        display,
        message,
        (7, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1
    )

    cv2.imshow(WINDOW, display)

    key = cv2.waitKey(30) & 0xFF

    if key in (ord("q"), 27):
        break

    if key == ord("u") and selected:
        selected.pop()

    if key == ord("r"):
        selected.clear()

    if key in (10, 13) and len(selected) == 4:
        confirmed = True
        break

cv2.destroyAllWindows()

if not confirmed:
    raise SystemExit("Da huy hieu chuan")

# 6. TINH HOMOGRAPHY TU BON DIEM
image_points = np.array(
    selected,
    dtype=np.float32
)

world_points = np.array(
    [
        [0.0, 0.0],
        [BOARD_WIDTH_MM, 0.0],
        [BOARD_WIDTH_MM, BOARD_HEIGHT_MM],
        [0.0, BOARD_HEIGHT_MM]
    ],
    dtype=np.float32
)

contour = image_points.reshape(-1, 1, 2)

if (
    not cv2.isContourConvex(contour)
    or cv2.contourArea(contour) < 1000
):
    raise RuntimeError(
        "4 diem khong hop le hoac sai thu tu"
    )

H_image_to_world = cv2.getPerspectiveTransform(
    image_points,
    world_points
)

H_world_to_image = np.linalg.inv(
    H_image_to_world
)

# 7. VE 90 GIAO DIEM KIEM TRA
grid_world = np.array(
    [
        [col * DX, row * DY]
        for row in range(ROWS)
        for col in range(COLS)
    ],
    dtype=np.float32
)

grid_pixels = cv2.perspectiveTransform(
    grid_world.reshape(1, -1, 2),
    H_world_to_image
)[0]

preview = image.copy()

for row in range(ROWS):
    points = grid_pixels[
        row * COLS:(row + 1) * COLS
    ]

    cv2.polylines(
        preview,
        [np.rint(points).astype(np.int32)],
        False,
        (255, 0, 0),
        1
    )

for col in range(COLS):
    points = grid_pixels[col::COLS]

    cv2.polylines(
        preview,
        [np.rint(points).astype(np.int32)],
        False,
        (255, 0, 0),
        1
    )

for x, y in grid_pixels:
    cv2.circle(
        preview,
        (round(float(x)), round(float(y))),
        2,
        (0, 255, 0),
        -1
    )

# 8. XAC NHAN LUOI TRUOC KHI LUU
CHECK_WINDOW = "Kiem tra luoi 4 diem"

cv2.namedWindow(
    CHECK_WINDOW,
    cv2.WINDOW_AUTOSIZE
)

cv2.imshow(
    CHECK_WINDOW,
    preview
)

print("Kiem tra luoi xanh tren board.png.")
print("S: luu | Q: huy")

accepted = False

while True:
    key = cv2.waitKey(0) & 0xFF

    if key == ord("s"):
        accepted = True
        break

    if key in (ord("q"), 27):
        break

cv2.destroyAllWindows()

if not accepted:
    raise SystemExit(
        "Da huy, khong thay doi cau hinh"
    )

# 9. CHUYEN TOA DO MARKER SANG MM
marker_corners_mm = {}

for marker_id, corners in sorted(markers.items()):
    transformed = cv2.perspectiveTransform(
        corners.reshape(1, 4, 2),
        H_image_to_world
    )[0]

    marker_corners_mm[str(marker_id)] = (
        transformed.astype(float).tolist()
    )

# 10. LUU CAU HINH
config = {
    "marker_corners_mm": marker_corners_mm,
    "spacing_x_mm": DX,
    "spacing_y_mm": DY,
    "coordinate_system": {
        "origin": "top_left",
        "x_direction": "right",
        "y_direction": "down",
        "rows": ROWS,
        "cols": COLS,
        "extra_rotation": False
    },
    "calibration_method": "four_grid_corners",
    "calibration_source": "data/raw/board.png",
    "board_width_mm": BOARD_WIDTH_MM,
    "board_height_mm": BOARD_HEIGHT_MM,
    "clicked_points_px": selected
}

CONFIG_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

temp_path = CONFIG_PATH.with_suffix(".tmp")

with temp_path.open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        config,
        f,
        indent=2,
        ensure_ascii=False
    )

os.replace(temp_path, CONFIG_PATH)

print("Da luu:", CONFIG_PATH)
print("DX:", round(DX, 4), "mm")
print("DY:", round(DY, 4), "mm")
print("Marker:", sorted(markers))
print("Hoan thanh")
