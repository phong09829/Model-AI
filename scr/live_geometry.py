
# 1. IMPORT THU VIEN
from pathlib import Path
import json
import cv2
import numpy as np


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]

CONFIG_PATH = BASE / "configs" / "board_calibrated.json"

# Camera DroidCam da chay thanh cong
CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF

# Giong huong camera da dung o Ngay 38
# 0 = khong xoay
# 1 = xoay 90 do theo chieu kim dong ho
# 2 = xoay 90 do nguoc chieu kim dong ho
# 3 = xoay 180 do
ROTATE_MODE = 1

ROWS = 10
COLS = 9

BOARD_WIDTH_MM = 325.0
BOARD_HEIGHT_MM = 368.0

SCALE = 2.0
MARGIN = 80

PANEL_WIDTH = 600
PANEL_HEIGHT = 720
HEADER_HEIGHT = 45

WINDOW_NAME = "NGAY 39 - HOMOGRAPHY TRUC TIEP"

FONT = cv2.FONT_HERSHEY_SIMPLEX


# 3. DOC CAU HINH MARKER
def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    marker_corners = config["marker_corners_mm"]

    print("DA DOC CAU HINH HOMOGRAPHY")
    print("Marker:", list(marker_corners.keys()))

    return marker_corners


# 4. XOAY FRAME CAMERA
def rotate_frame(frame):
    if ROTATE_MODE == 1:
        return cv2.rotate(
            frame, cv2.ROTATE_90_CLOCKWISE
        )

    if ROTATE_MODE == 2:
        return cv2.rotate(
            frame, cv2.ROTATE_90_COUNTERCLOCKWISE
        )

    if ROTATE_MODE == 3:
        return cv2.rotate(
            frame, cv2.ROTATE_180
        )

    return frame


# 5. TAO BO PHAT HIEN ARUCO
def create_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_50
    )

    parameters = cv2.aruco.DetectorParameters()

    parameters.cornerRefinementMethod = (
        cv2.aruco.CORNER_REFINE_SUBPIX
    )

    return cv2.aruco.ArucoDetector(
        dictionary,
        parameters
    )


# 6. PHAT HIEN MARKER TRONG FRAME
def detect_markers(frame, detector):
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    candidates = [
        (gray, 1.0),
        (enhanced, 1.0),
        (
            cv2.resize(
                enhanced,
                None,
                fx=2.0,
                fy=2.0,
                interpolation=cv2.INTER_CUBIC
            ),
            2.0
        ),
    ]

    best = {}

    for image, factor in candidates:
        corners, ids, _ = detector.detectMarkers(image)

        if ids is None:
            continue

        found = {}

        for marker_id, corner in zip(
            ids.flatten(),
            corners
        ):
            points = corner.reshape(4, 2).astype(
                np.float32
            )

            points /= factor

            found[int(marker_id)] = points

        if len(found) > len(best):
            best = found

        if len(best) >= 3:
            break

    return best


# 7. TINH HOMOGRAPHY TU MARKER
def calculate_homography(detected, marker_corners):
    world_points = []
    image_points = []
    valid_ids = []

    for marker_id, corners_image in detected.items():
        key = str(marker_id)

        if key not in marker_corners:
            continue

        corners_world = np.array(
            marker_corners[key],
            dtype=np.float32
        ).reshape(4, 2)

        world_points.extend(corners_world)
        image_points.extend(corners_image)

        valid_ids.append(marker_id)

    if len(valid_ids) < 3:
        return None, valid_ids, None

    world_points = np.array(
        world_points,
        dtype=np.float32
    )

    image_points = np.array(
        image_points,
        dtype=np.float32
    )

    H, mask = cv2.findHomography(
        world_points,
        image_points,
        cv2.RANSAC,
        3.0
    )

    if H is None:
        return None, valid_ids, None

    projected = cv2.perspectiveTransform(
        world_points.reshape(-1, 1, 2),
        H
    ).reshape(-1, 2)

    errors = np.linalg.norm(
        projected - image_points,
        axis=1
    )

    rms = float(np.sqrt(np.mean(errors ** 2)))

    return H, valid_ids, rms


# 8. TAO 90 TOA DO GIAO DIEM
def create_grid_points():
    points = []

    for row in range(ROWS):
        for col in range(COLS):
            x_mm = col * BOARD_WIDTH_MM / (COLS - 1)
            y_mm = row * BOARD_HEIGHT_MM / (ROWS - 1)

            points.append([x_mm, y_mm])

    return np.array(
        points,
        dtype=np.float32
    ).reshape(-1, 1, 2)


# 9. HOMOGRAPHY VE ANH WARPED
def warp_board(frame, H):
    output_width = int(
        BOARD_WIDTH_MM * SCALE + 2 * MARGIN
    )

    output_height = int(
        BOARD_HEIGHT_MM * SCALE + 2 * MARGIN
    )

    world_to_warp = np.array(
        [
            [SCALE, 0, MARGIN],
            [0, SCALE, MARGIN],
            [0, 0, 1]
        ],
        dtype=np.float64
    )

    try:
        image_to_warp = (
            world_to_warp @ np.linalg.inv(H)
        )
    except np.linalg.LinAlgError:
        return None

    warped = cv2.warpPerspective(
        frame,
        image_to_warp,
        (output_width, output_height)
    )

    # Ve luoi 10 x 9 len anh warped
    for row in range(ROWS):
        y = round(
            MARGIN
            + row * BOARD_HEIGHT_MM * SCALE / 9
        )

        x1 = MARGIN
        x2 = round(
            MARGIN + BOARD_WIDTH_MM * SCALE
        )

        cv2.line(
            warped,
            (x1, y),
            (x2, y),
            (255, 0, 0),
            1
        )

    for col in range(COLS):
        x = round(
            MARGIN
            + col * BOARD_WIDTH_MM * SCALE / 8
        )

        y1 = MARGIN
        y2 = round(
            MARGIN + BOARD_HEIGHT_MM * SCALE
        )

        cv2.line(
            warped,
            (x, y1),
            (x, y2),
            (255, 0, 0),
            1
        )

    for row in range(ROWS):
        for col in range(COLS):
            x = round(
                MARGIN
                + col * BOARD_WIDTH_MM * SCALE / 8
            )

            y = round(
                MARGIN
                + row * BOARD_HEIGHT_MM * SCALE / 9
            )

            cv2.circle(
                warped,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

    return warped


# 10. VE THONG TIN LEN ANH CAMERA
def annotate_camera(frame, detected, H):
    result = frame.copy()

    for marker_id, points in detected.items():
        contour = points.astype(
            np.int32
        ).reshape(-1, 1, 2)

        cv2.polylines(
            result,
            [contour],
            True,
            (0, 255, 0),
            2
        )

        x, y = points[0].astype(int)

        cv2.putText(
            result,
            f"ID {marker_id}",
            (x, max(25, y - 8)),
            FONT,
            0.65,
            (0, 255, 0),
            2
        )

    # Ve cac giao diem du doan len camera
    if H is not None:
        grid = create_grid_points()

        projected = cv2.perspectiveTransform(
            grid,
            H
        ).reshape(-1, 2)

        for x, y in projected:
            cv2.circle(
                result,
                (round(float(x)), round(float(y))),
                3,
                (0, 255, 255),
                -1
            )

    return result


# 11. CO ANH VAO KHUNG
def fit_image(image, width, height):
    result = np.full(
        (height, width, 3),
        40,
        dtype=np.uint8
    )

    if image is None:
        return result

    h, w = image.shape[:2]

    scale = min(
        width / w,
        height / h
    )

    new_width = max(1, int(w * scale))
    new_height = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    x = (width - new_width) // 2
    y = (height - new_height) // 2

    result[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return result


# 12. TAO KHUNG GIAO DIEN
def make_panel(image, title):
    panel = np.full(
        (
            PANEL_HEIGHT + HEADER_HEIGHT,
            PANEL_WIDTH,
            3
        ),
        35,
        dtype=np.uint8
    )

    cv2.putText(
        panel,
        title,
        (15, 30),
        FONT,
        0.55,
        (255, 255, 255),
        2
    )

    panel[HEADER_HEIGHT:, :] = fit_image(
        image,
        PANEL_WIDTH,
        PANEL_HEIGHT
    )

    return panel


# 13. CHUONG TRINH CHINH
def main():
    marker_corners = load_config()
    detector = create_detector()

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        BACKEND
    )

    if not camera.isOpened():
        print("KHONG MO DUOC CAMERA DROIDCAM!")
        return

    print("NGAY 39 - HOMOGRAPHY TRUC TIEP")
    print("Nhan Q hoac ESC de thoat.")

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        PANEL_WIDTH * 2,
        PANEL_HEIGHT + HEADER_HEIGHT
    )

    last_status = None

    try:
        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                print("KHONG DOC DUOC FRAME!")
                break

            frame = rotate_frame(frame)

            detected = detect_markers(
                frame,
                detector
            )

            H, ids, rms = calculate_homography(
                detected,
                marker_corners
            )

            status = (
                "OK" if H is not None
                else "THIEU MARKER"
            )

            if H is not None:
                warped = warp_board(frame, H)

                if warped is None:
                    status = "HOMOGRAPHY FAILED"

            else:
                warped = None

            camera_view = annotate_camera(
                frame,
                detected,
                H
            )

            rms_text = (
                f"{rms:.3f}px"
                if rms is not None
                else "N/A"
            )

            left = make_panel(
                camera_view,
                f"CAMERA - IDS {sorted(ids)}"
            )

            right = make_panel(
                warped,
                f"HOMOGRAPHY - {status} - RMS {rms_text}"
            )

            combined = np.hstack(
                (left, right)
            )

            cv2.imshow(
                WINDOW_NAME,
                combined
            )

            if status != last_status:
                print(
                    f"Markers={sorted(ids)} | "
                    f"RMS={rms_text} | {status}"
                )

                last_status = status

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            try:
                if cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("DA DONG CAMERA.")


# 14. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
