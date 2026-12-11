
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


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]

CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF
ROTATE_MODE = 1

LIVE_BOARD_ID = 9000
SCAN_INTERVAL = 5.0
DETECT_EVERY = 10
MAX_RMS_PX = 3.0
MAX_UNSURE = 10
SCRIPT_TIMEOUT = 180

# True: chan ket qua 0 quan khi ban co thuc dang co quan
# False: cho phep nhan dien ban co rong hoan toan
REJECT_EMPTY_BOARD = True

PANEL_WIDTH = 600
PANEL_HEIGHT = 720
HEADER_HEIGHT = 45

WINDOW_NAME = "CAMERA VA NHAN DIEN AI TRUC TIEP"
FONT = cv2.FONT_HERSHEY_SIMPLEX


# 3. DUONG DAN DU LIEU
RAW_PATH = (
    BASE / "data" / "raw"
    / f"board_v{LIVE_BOARD_ID}.png"
)

GEOMETRY_DIR = (
    BASE / "runs" / "geometry_check"
    / f"board_v{LIVE_BOARD_ID}"
)

CROP_DIR = (
    BASE / "data" / "crops_final"
    / f"board_v{LIVE_BOARD_ID}"
)

CSV_PATH = (
    BASE / "runs" / "predictions"
    / f"board_v{LIVE_BOARD_ID}.csv"
)

ANNOTATED_PATH = (
    BASE / "runs" / "predictions"
    / f"board_v{LIVE_BOARD_ID}_annotated.png"
)

DEBUG_DIR = BASE / "runs" / "live_debug"

RESULT_QUEUE = queue.Queue()


# 4. XOAY FRAME CAMERA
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


# 5. CO ANH VAO KHUNG
def fit_image(image, width, height):

    canvas = np.full(
        (height, width, 3),
        40,
        dtype=np.uint8
    )

    if image is None:
        return canvas

    h, w = image.shape[:2]

    if h == 0 or w == 0:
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


# 6. TAO KHUNG HIEN THI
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

    panel[HEADER_HEIGHT:] = fit_image(
        image,
        PANEL_WIDTH,
        PANEL_HEIGHT
    )

    return panel


def create_waiting_frame():

    frame = np.full(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        50,
        dtype=np.uint8
    )

    cv2.putText(
        frame,
        "DANG CHO KET QUA AI...",
        (80, PANEL_HEIGHT // 2),
        FONT,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return frame


# 7. THONG BAO TIEN DO
def send_progress(message):

    print(
        message,
        flush=True
    )

    RESULT_QUEUE.put(
        ("PROGRESS", message)
    )


# 8. CHAY SCRIPT HOMOGRAPHY VA CROP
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

    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"{script_name} qua thoi gian "
            f"{SCRIPT_TIMEOUT} giay"
        ) from error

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


# 9. XOA KET QUA TAM
def clear_old_results():

    if GEOMETRY_DIR.exists():
        shutil.rmtree(GEOMETRY_DIR)

    if CROP_DIR.exists():
        shutil.rmtree(CROP_DIR)

    for path in (
        CSV_PATH,
        ANNOTATED_PATH
    ):
        if path.exists():
            path.unlink()


# 10. LUU ANH KIEM TRA KHI NHAN 0 QUAN
def save_empty_debug(scan_number):

    folder = (
        DEBUG_DIR
        / f"scan_{scan_number:04d}"
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    files = [
        (RAW_PATH, "camera.png"),
        (
            GEOMETRY_DIR / "warped.png",
            "warped.png"
        ),
        (
            GEOMETRY_DIR / "warped_grid.png",
            "warped_grid.png"
        ),
        (
            ANNOTATED_PATH,
            "annotated.png"
        ),
        (
            CSV_PATH,
            "prediction.csv"
        )
    ]

    for source, filename in files:
        if source.is_file():
            shutil.copy2(
                source,
                folder / filename
            )

    if CROP_DIR.is_dir():
        shutil.copytree(
            CROP_DIR,
            folder / "crops",
            dirs_exist_ok=True
        )

    print(
        f"DA LUU ANH KIEM TRA: {folder}",
        flush=True
    )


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

        # 11.2. Luu anh camera
        RAW_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not cv2.imwrite(
            str(RAW_PATH),
            frame
        ):
            raise RuntimeError(
                "Khong luu duoc anh camera"
            )

        print(
            f"Frame: {frame.shape[1]} x {frame.shape[0]}",
            flush=True
        )

        # 11.3. HOMOGRAPHY
        send_progress(
            "BUOC 1/3: DANG XU LY HOMOGRAPHY"
        )

        geometry_output = run_script(
            "check_board_geometry.py",
            ["--ids", str(LIVE_BOARD_ID)]
        )

        geometry_path = (
            GEOMETRY_DIR / "geometry.json"
        )

        if not geometry_path.is_file():
            raise RuntimeError(
                "Khong co geometry.json\n"
                + geometry_output[-1200:]
            )

        with geometry_path.open(
            "r",
            encoding="utf-8"
        ) as f:
            geometry = json.load(f)

        if geometry.get("status") != "OK":
            raise RuntimeError(
                "Homography khong dat OK: "
                + str(geometry.get("status"))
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
            ["--ids", str(LIVE_BOARD_ID)]
        )

        crop_count = len(
            list(
                CROP_DIR.glob(
                    "r??_c??.png"
                )
            )
        )

        if crop_count != 90:
            raise RuntimeError(
                f"Chi co {crop_count}/90 anh crop\n"
                + crop_output[-1200:]
            )

        print(
            "  Crop: 90/90",
            flush=True
        )

        # 11.5. RESNET18 DA NAP TRONG RAM
        send_progress(
            "BUOC 3/3: DANG NHAN DIEN RESNET18"
        )

        cnn_started = time.perf_counter()

        predictor.predict_board(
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

        if not CSV_PATH.is_file():
            raise RuntimeError(
                "ResNet18 khong tao file CSV"
            )

        # 11.6. DOC KET QUA CNN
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

        # 11.7. CHAN KET QUA 0 QUAN BAT THUONG
        if (
            REJECT_EMPTY_BOARD
            and piece_count == 0
        ):
            print(
                "CANH BAO: AI NHAN DIEN 0 QUAN!",
                flush=True
            )

            try:
                save_empty_debug(
                    scan_number
                )

            except Exception as debug_error:
                print(
                    "Khong luu duoc anh debug: "
                    + str(debug_error),
                    flush=True
                )

            RESULT_QUEUE.put(
                (
                    "REVIEW",
                    scan_number,
                    piece_count,
                    unsure_count,
                    elapsed,
                    "Nhan 0 quan bat thuong"
                )
            )

            return

        # 11.8. CHAN QUA NHIEU O UNSURE
        if unsure_count > MAX_UNSURE:

            RESULT_QUEUE.put(
                (
                    "REVIEW",
                    scan_number,
                    piece_count,
                    unsure_count,
                    elapsed,
                    "Qua nhieu vi tri UNSURE"
                )
            )

            return

        # 11.9. TAO BAN CO AO
        image = vb.create_virtual_board(
            board,
            unsure
        )

        virtual_frame = cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2BGR
        )

        # 11.10. GUI KET QUA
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


# 12. NHAN KET QUA TU WORKER
def handle_results(
    virtual_frame,
    ai_status
):

    while True:

        try:
            result = RESULT_QUEUE.get_nowait()

        except queue.Empty:
            break

        kind = result[0]

        # 12.1. Dang xu ly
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

        # 12.3. Ket qua bat thuong
        elif kind == "REVIEW":

            (
                _,
                number,
                pieces,
                unsure,
                seconds,
                reason
            ) = result

            ai_status = (
                "CAN KIEM TRA AI - GIU BAN CO CU"
            )

            print(
                "\nKET QUA CAN KIEM TRA",
                flush=True
            )

            print(
                f"Luot: {number}",
                flush=True
            )

            print(
                f"Ly do: {reason}",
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
                "Khong cap nhat ban co ao",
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
        "Nhan Q hoac ESC de thoat\n",
        flush=True
    )

    # 13.1. Mo camera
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

        # 13.2. Nap ArUco
        marker_corners = geo.load_config()
        detector = geo.create_detector()

        # 13.3. Nap ResNet18 mot lan
        print(
            "DANG NAP RESNET18 VAO RAM...",
            flush=True
        )

        predictor = BoardPredictor()

        print(
            "RESNET18 SAN SANG!",
            flush=True
        )

        # 13.4. Tao cua so
        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            PANEL_WIDTH * 2,
            PANEL_HEIGHT + HEADER_HEIGHT
        )

        # 13.5. Khoi tao
        virtual_frame = create_waiting_frame()

        detected = {}
        H = None

        marker_status = "DANG TIM MARKER"
        ai_status = "CHUA NHAN DIEN"

        last_scan_end = 0.0
        scan_number = 0
        frame_count = 0

        # 13.6. Vong lap camera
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

            # 13.7. Phat hien ArUco
            if frame_count % DETECT_EVERY == 0:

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
                    marker_status = "THIEU MARKER"

                elif (
                    rms is None
                    or rms > MAX_RMS_PX
                ):
                    marker_status = "RMS CAO"

                else:
                    marker_status = "ARUCO OK"

            # 13.8. Lay ket qua AI
            virtual_frame, ai_status = (
                handle_results(
                    virtual_frame,
                    ai_status
                )
            )

            # 13.9. Kiem tra worker
            if (
                worker is not None
                and not worker.is_alive()
            ):

                worker.join()
                worker = None

                last_scan_end = (
                    time.monotonic()
                )

            # 13.10. Bat dau nhan dien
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

                ai_status = "AI DANG XU LY"

            # 13.11. Ve luoi camera
            camera_view = geo.annotate_camera(
                frame,
                detected,
                H
            )

            # 13.12. Tao khung giao dien
            display_status = ai_status.replace(
                "DANG XU LY ",
                ""
            )

            display_status = display_status.replace(
                "DANG NHAN DIEN ",
                ""
            )

            left = make_panel(
                camera_view,
                (
                    "CAMERA DROIDCAM - "
                    + marker_status
                )
            )

            right = make_panel(
                virtual_frame,
                (
                    "BAN CO AO - "
                    + display_status
                )
            )

            # 13.13. Ghep hai khung
            combined = np.hstack(
                (left, right)
            )

            cv2.imshow(
                WINDOW_NAME,
                combined
            )

            # 13.14. Phim thoat
            key = cv2.waitKey(1) & 0xFF

            if key in (
                ord("q"),
                ord("Q"),
                27
            ):
                break

            try:
                visible = cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE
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
