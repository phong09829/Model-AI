
# 1. IMPORT THU VIEN
from pathlib import Path
import json
import queue
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

import live_geometry as geo
import virtual_board as vb
from predict_board import BoardPredictor


# 2. CAU HINH CHUONG TRINH
BASE = Path(__file__).resolve().parents[1]

CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF

# 0: Khong xoay
# 1: Xoay 90 do theo chieu kim dong ho
# 2: Xoay 90 do nguoc chieu kim dong ho
# 3: Xoay 180 do
ROTATE_MODE = 1

# Board tam de nhan dien truc tiep
LIVE_BOARD_ID = 9000

# Thoi gian nghi sau khi ket thuc mot luot
SCAN_INTERVAL = 5.0

# Kiem tra marker sau moi 10 frame
DETECT_EVERY = 10

# Nguong sai so Homography
MAX_RMS_PX = 3.0

# Qua nhieu vi tri khong chac chan thi giu ban co cu
MAX_UNSURE = 10

# Gioi han thoi gian chay script Homography va Crop
SCRIPT_TIMEOUT = 180

# Kich thuoc giao dien
PANEL_WIDTH = 600
PANEL_HEIGHT = 720
HEADER_HEIGHT = 45

WINDOW_NAME = "CAMERA VA NHAN DIEN AI TRUC TIEP"

FONT = cv2.FONT_HERSHEY_SIMPLEX


# 3. DUONG DAN DU LIEU
RAW_PATH = (
    BASE
    / "data"
    / "raw"
    / f"board_v{LIVE_BOARD_ID}.png"
)

GEOMETRY_DIR = (
    BASE
    / "runs"
    / "geometry_check"
    / f"board_v{LIVE_BOARD_ID}"
)

CROP_DIR = (
    BASE
    / "data"
    / "crops_final"
    / f"board_v{LIVE_BOARD_ID}"
)

CSV_PATH = (
    BASE
    / "runs"
    / "predictions"
    / f"board_v{LIVE_BOARD_ID}.csv"
)

ANNOTATED_PATH = (
    BASE
    / "runs"
    / "predictions"
    / f"board_v{LIVE_BOARD_ID}_annotated.png"
)

RESULT_QUEUE = queue.Queue()


# 4. XOAY ANH CAMERA
def rotate_frame(frame):

    if ROTATE_MODE == 1:
        return cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE
        )

    if ROTATE_MODE == 2:
        return cv2.rotate(
            frame,
            cv2.ROTATE_90_COUNTERCLOCKWISE
        )

    if ROTATE_MODE == 3:
        return cv2.rotate(
            frame,
            cv2.ROTATE_180
        )

    return frame


# 5. CO ANH VAO KHUNG HIEN THI
def fit_image(image, width, height):

    canvas = np.full(
        (height, width, 3),
        40,
        dtype=np.uint8
    )

    if image is None:
        return canvas

    h, w = image.shape[:2]

    if h <= 0 or w <= 0:
        return canvas

    scale = min(
        width / w,
        height / h
    )

    new_w = max(
        1,
        round(w * scale)
    )

    new_h = max(
        1,
        round(h * scale)
    )

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=interpolation
    )

    x = (width - new_w) // 2
    y = (height - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


# 6. TAO KHUNG GIAO DIEN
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
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    panel[HEADER_HEIGHT:, :] = fit_image(
        image,
        PANEL_WIDTH,
        PANEL_HEIGHT
    )

    return panel


# 7. TAO ANH CHO KET QUA AI
def create_waiting_frame():

    frame = np.full(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        50,
        dtype=np.uint8
    )

    cv2.putText(
        frame,
        "DANG CHO KET QUA AI...",
        (85, PANEL_HEIGHT // 2),
        FONT,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return frame


# 8. GUI TRANG THAI XU LY
def send_progress(message):

    print(
        message,
        flush=True
    )

    RESULT_QUEUE.put(
        ("PROGRESS", message)
    )


# 9. CHAY SCRIPT HOMOGRAPHY VA CROP
def run_script(script_name, arguments):

    command = [
        sys.executable,
        "-u",
        str(BASE / "scr" / script_name),
        *arguments
    ]

    started = time.perf_counter()

    try:
        process = subprocess.run(
            command,
            cwd=str(BASE),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SCRIPT_TIMEOUT
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"{script_name} xu ly qua lau "
            f"({SCRIPT_TIMEOUT} giay)"
        )

    elapsed = (
        time.perf_counter() - started
    )

    output = (
        process.stdout
        + "\n"
        + process.stderr
    ).strip()

    if process.returncode != 0:
        raise RuntimeError(
            f"{script_name} that bai:\n"
            + output[-2500:]
        )

    print(
        f"  {script_name}: {elapsed:.2f} giay",
        flush=True
    )

    return output


# 10. XOA KET QUA TAM CUA LUOT TRUOC
def clear_old_results():

    if GEOMETRY_DIR.exists():
        shutil.rmtree(
            GEOMETRY_DIR
        )

    if CROP_DIR.exists():
        shutil.rmtree(
            CROP_DIR
        )

    if CSV_PATH.exists():
        CSV_PATH.unlink()

    if ANNOTATED_PATH.exists():
        ANNOTATED_PATH.unlink()


# 11. NHAN DIEN MOT FRAME
def recognize_frame(
    frame,
    scan_number,
    predictor
):

    started = time.perf_counter()

    try:

        send_progress(
            f"\n===== LUOT NHAN DIEN {scan_number} ====="
        )

        # 11.1. Xoa ket qua cu
        clear_old_results()

        # 11.2. Luu frame camera
        RAW_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        saved = cv2.imwrite(
            str(RAW_PATH),
            frame
        )

        if not saved:
            raise RuntimeError(
                "Khong luu duoc anh camera"
            )

        print(
            f"Frame: {frame.shape[1]} x {frame.shape[0]}",
            flush=True
        )

        board_id = str(LIVE_BOARD_ID)

        # 11.3. XU LY HOMOGRAPHY
        send_progress(
            "BUOC 1/3: DANG XU LY HOMOGRAPHY"
        )

        geometry_output = run_script(
            "check_board_geometry.py",
            ["--ids", board_id]
        )

        geometry_path = (
            GEOMETRY_DIR
            / "geometry.json"
        )

        if not geometry_path.exists():
            raise RuntimeError(
                "Khong tim thay geometry.json\n"
                + geometry_output[-1200:]
            )

        with geometry_path.open(
            "r",
            encoding="utf-8"
        ) as f:
            geometry = json.load(f)

        geometry_status = geometry.get(
            "status"
        )

        if geometry_status != "OK":
            raise RuntimeError(
                "Homography khong dat OK: "
                + str(geometry_status)
            )

        print(
            "  Homography: OK",
            flush=True
        )

        # 11.4. CROP 90 VI TRI
        send_progress(
            "BUOC 2/3: DANG CROP 90 VI TRI"
        )

        crop_output = run_script(
            "crop_pieces.py",
            ["--ids", board_id]
        )

        crops = list(
            CROP_DIR.glob(
                "r??_c??.png"
            )
        )

        if len(crops) != 90:
            raise RuntimeError(
                f"Chi co {len(crops)}/90 anh crop\n"
                + crop_output[-1200:]
            )

        print(
            "  Crop: 90/90",
            flush=True
        )

        # 11.5. RESNET18 DA NAM TRONG RAM
        send_progress(
            "BUOC 3/3: DANG NHAN DIEN RESNET18"
        )

        cnn_started = time.perf_counter()

        # Khong goi subprocess predict_board.py nua
        # Su dung model da nap trong RAM
        prediction = predictor.predict_board(
            LIVE_BOARD_ID
        )

        cnn_elapsed = (
            time.perf_counter()
            - cnn_started
        )

        print(
            f"  ResNet18: {cnn_elapsed:.2f} giay",
            flush=True
        )

        if not CSV_PATH.exists():
            raise RuntimeError(
                "ResNet18 khong tao file CSV"
            )

        # 11.6. DOC BAN CO TU CSV
        board, unsure = vb.read_board_csv(
            CSV_PATH
        )

        piece_count = sum(
            label != "trong"
            for row in board
            for label in row
        )

        unsure_count = len(unsure)

        elapsed = (
            time.perf_counter()
            - started
        )

        # 11.7. KIEM TRA DO TIN CAY
        if unsure_count > MAX_UNSURE:

            RESULT_QUEUE.put(
                (
                    "REVIEW",
                    scan_number,
                    piece_count,
                    unsure_count,
                    elapsed
                )
            )

            return

        # 11.8. TAO BAN CO AO
        image = vb.create_virtual_board(
            board,
            unsure
        )

        virtual_frame = cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2BGR
        )

        # 11.9. GUI KET QUA VE GIAO DIEN
        RESULT_QUEUE.put(
            (
                "OK",
                scan_number,
                virtual_frame,
                piece_count,
                unsure_count,
                elapsed
            )
        )

    except Exception as error:

        elapsed = (
            time.perf_counter()
            - started
        )

        RESULT_QUEUE.put(
            (
                "FAILED",
                scan_number,
                str(error),
                elapsed
            )
        )


# 12. XU LY THONG BAO TU LUONG AI
def handle_results(
    virtual_frame,
    ai_status
):

    try:

        while True:

            result = RESULT_QUEUE.get_nowait()

            kind = result[0]

            # 12.1. Thong bao dang xu ly
            if kind == "PROGRESS":

                ai_status = result[1]

            # 12.2. Nhan dien thanh cong
            elif kind == "OK":

                (
                    _,
                    number,
                    new_frame,
                    pieces,
                    unsure,
                    seconds
                ) = result

                virtual_frame = new_frame

                ai_status = (
                    f"AI DA CAP NHAT - LUOT {number}"
                )

                print(
                    "\nNHAN DIEN THANH CONG",
                    flush=True
                )

                print(
                    f"Luot: {number}",
                    flush=True
                )

                print(
                    f"So quan: {pieces}",
                    flush=True
                )

                print(
                    f"UNSURE: {unsure}",
                    flush=True
                )

                print(
                    f"Thoi gian: {seconds:.2f} giay",
                    flush=True
                )

            # 12.3. Ket qua chua du tin cay
            elif kind == "REVIEW":

                (
                    _,
                    number,
                    pieces,
                    unsure,
                    seconds
                ) = result

                ai_status = "CAN KIEM TRA AI"

                print(
                    "\nKET QUA CAN KIEM TRA",
                    flush=True
                )

                print(
                    f"Luot: {number}",
                    flush=True
                )

                print(
                    f"So quan du doan: {pieces}",
                    flush=True
                )

                print(
                    f"UNSURE: {unsure}",
                    flush=True
                )

                print(
                    "Giu nguyen ban co ao cu",
                    flush=True
                )

                print(
                    f"Thoi gian: {seconds:.2f} giay",
                    flush=True
                )

            # 12.4. Xu ly loi
            elif kind == "FAILED":

                (
                    _,
                    number,
                    error,
                    seconds
                ) = result

                ai_status = "AI FAILED"

                print(
                    "\nLOI NHAN DIEN",
                    flush=True
                )

                print(
                    f"Luot: {number}",
                    flush=True
                )

                print(
                    error,
                    flush=True
                )

                print(
                    f"Thoi gian: {seconds:.2f} giay",
                    flush=True
                )

    except queue.Empty:
        pass

    return virtual_frame, ai_status


# 13. CHUONG TRINH CHINH
def main():

    print("=" * 50)
    print(
        "CAMERA VA NHAN DIEN AI TRUC TIEP"
    )
    print("=" * 50)

    print(
        "Camera DroidCam:",
        CAMERA_INDEX
    )

    print(
        "Tu dong nhan dien theo chu ky"
    )

    print(
        "Nhan Q hoac ESC de thoat"
    )

    print(flush=True)

    # 13.1. MO CAMERA
    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        BACKEND
    )

    if not camera.isOpened():

        print(
            "KHONG MO DUOC CAMERA DROIDCAM!",
            flush=True
        )

        return

    worker = None

    try:

        # 13.2. NAP ARUCO
        marker_corners = geo.load_config()

        detector = geo.create_detector()

        # 13.3. NAP RESNET18 MOT LAN
        print(
            "\nDANG NAP RESNET18 VAO RAM...",
            flush=True
        )

        predictor = BoardPredictor()

        print(
            "RESNET18 SAN SANG!",
            flush=True
        )

        # 13.4. TAO CUA SO
        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            PANEL_WIDTH * 2,
            PANEL_HEIGHT + HEADER_HEIGHT
        )

        # 13.5. KHOI TAO GIAO DIEN
        virtual_frame = (
            create_waiting_frame()
        )

        detected = {}
        H = None

        marker_status = (
            "DANG TIM MARKER"
        )

        ai_status = (
            "CHUA NHAN DIEN"
        )

        last_scan_end = 0.0

        scan_number = 0
        frame_count = 0

        # 13.6. VONG LAP VIDEO
        while True:

            ok, raw_frame = camera.read()

            if not ok or raw_frame is None:

                print(
                    "KHONG DOC DUOC FRAME CAMERA!",
                    flush=True
                )

                break

            frame = rotate_frame(
                raw_frame
            )

            frame_count += 1

            # 13.7. PHAT HIEN MARKER
            if (
                frame_count % DETECT_EVERY
                == 0
            ):

                detected = geo.detect_markers(
                    frame,
                    detector
                )

                H, ids, rms = (
                    geo.calculate_homography(
                        detected,
                        marker_corners
                    )
                )

                if H is None:

                    marker_status = (
                        "THIEU MARKER"
                    )

                elif (
                    rms is None
                    or rms > MAX_RMS_PX
                ):

                    marker_status = (
                        "RMS CAO"
                    )

                else:

                    marker_status = (
                        "ARUCO OK"
                    )

            # 13.8. LAY KET QUA AI
            virtual_frame, ai_status = (
                handle_results(
                    virtual_frame,
                    ai_status
                )
            )

            # 13.9. KIEM TRA LUONG AI
            if (
                worker is not None
                and not worker.is_alive()
            ):

                worker.join()

                worker = None

                last_scan_end = (
                    time.monotonic()
                )

            # 13.10. BAT DAU NHAN DIEN MOI
            can_scan = (
                worker is None
                and marker_status == "ARUCO OK"
                and H is not None
                and (
                    time.monotonic()
                    - last_scan_end
                ) >= SCAN_INTERVAL
            )

            if can_scan:

                scan_number += 1

                snapshot = frame.copy()

                worker = threading.Thread(
                    target=recognize_frame,
                    args=(
                        snapshot,
                        scan_number,
                        predictor
                    ),
                    daemon=True
                )

                worker.start()

                ai_status = (
                    "AI DANG XU LY"
                )

            # 13.11. VE LUOI LEN CAMERA
            camera_view = (
                geo.annotate_camera(
                    frame,
                    detected,
                    H
                )
            )

            # 13.12. TRANG THAI GIAO DIEN
            if ai_status.startswith(
                "BUOC"
            ):

                display_status = (
                    ai_status
                    .replace(
                        "DANG XU LY ",
                        ""
                    )
                    .replace(
                        "DANG NHAN DIEN ",
                        ""
                    )
                )

            else:

                display_status = ai_status

            # 13.13. TAO KHUNG CAMERA
            left = make_panel(
                camera_view,
                (
                    "CAMERA DROIDCAM - "
                    + marker_status
                )
            )

            # 13.14. TAO KHUNG BAN CO
            right = make_panel(
                virtual_frame,
                (
                    "BAN CO AO - "
                    + display_status
                )
            )

            # 13.15. GHEP HAI KHUNG
            combined = np.hstack(
                (left, right)
            )

            cv2.imshow(
                WINDOW_NAME,
                combined
            )

            # 13.16. PHIM THOAT
            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            if key in (
                ord("q"),
                ord("Q"),
                27
            ):
                break

            try:

                visible = (
                    cv2.getWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_VISIBLE
                    )
                )

                if visible < 1:
                    break

            except cv2.error:
                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        if (
            worker is not None
            and worker.is_alive()
        ):

            # De luot AI hien tai hoan thanh viec ghi file
            print(
                "DANG HOAN TAT LUOT AI CUOI...",
                flush=True
            )

            worker.join()

        print(
            "DA DONG GIAO DIEN.",
            flush=True
        )


# 14. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
