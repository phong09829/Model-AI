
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


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]

CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF

# Giong huong camera da kiem tra thanh cong
ROTATE_MODE = 1

# ID tam, khong dung cho dataset
LIVE_BOARD_ID = 9000

# Nghi giua hai luot nhan dien
SCAN_INTERVAL = 5.0

# Kiem tra marker moi 10 frame
DETECT_EVERY = 10

# Chi nhan dien khi hinh hoc dat yeu cau
MAX_RMS_PX = 3.0

# Neu qua nhieu o khong chac chan, giu ban co cu
MAX_UNSURE = 10

# Gioi han thoi gian cho moi script AI
SCRIPT_TIMEOUT = 180

PANEL_WIDTH = 600
PANEL_HEIGHT = 720
HEADER_HEIGHT = 45

WINDOW_NAME = "CAMERA VA NHAN DIEN AI TRUC TIEP"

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

RESULT_QUEUE = queue.Queue()

FONT = cv2.FONT_HERSHEY_SIMPLEX


# 3. XOAY FRAME CAMERA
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


# 4. CO ANH VAO KHUNG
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

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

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


# 5. TAO KHUNG HIEN THI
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


# 6. TAO KHUNG BAN CO AO BAN DAU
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


# 7. GUI THONG BAO TU AI SANG GIAO DIEN
def send_progress(message):
    print(message, flush=True)

    RESULT_QUEUE.put(
        ("PROGRESS", message)
    )


# 8. CHAY SCRIPT AI VA KIEM TRA LOI
def run_script(script_name, arguments):
    command = [
        sys.executable,
        "-u",
        str(BASE / "scr" / script_name),
        *arguments
    ]

    start = time.monotonic()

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

    elapsed = time.monotonic() - start

    output = (
        process.stdout + "\n" + process.stderr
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


# 9. XOA KET QUA TAM CUA LUOT TRUOC
def clear_old_results():
    if GEOMETRY_DIR.exists():
        shutil.rmtree(GEOMETRY_DIR)

    if CROP_DIR.exists():
        shutil.rmtree(CROP_DIR)

    if CSV_PATH.exists():
        CSV_PATH.unlink()

    if ANNOTATED_PATH.exists():
        ANNOTATED_PATH.unlink()


# 10. XU LY MOT ANH CAMERA
def recognize_frame(frame, scan_number):
    started = time.monotonic()

    try:
        send_progress(
            f"\n===== LUOT NHAN DIEN {scan_number} ====="
        )

        # 10.1. Xoa ket qua cu
        clear_old_results()

        # 10.2. Luu frame dang xu ly
        RAW_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not cv2.imwrite(str(RAW_PATH), frame):
            raise RuntimeError(
                "Khong luu duoc frame camera"
            )

        print(
            f"Frame: {frame.shape[1]} x {frame.shape[0]}",
            flush=True
        )

        board_id = str(LIVE_BOARD_ID)

        # 10.3. Homography
        send_progress(
            "BUOC 1/3: DANG XU LY HOMOGRAPHY"
        )

        geometry_output = run_script(
            "check_board_geometry.py",
            ["--ids", board_id]
        )

        geometry_path = (
            GEOMETRY_DIR / "geometry.json"
        )

        if not geometry_path.exists():
            raise RuntimeError(
                "Homography khong tao geometry.json\n"
                + geometry_output[-1200:]
            )

        with open(
            geometry_path,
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

        # 10.4. Crop quan co
        send_progress(
            "BUOC 2/3: DANG CROP 90 VI TRI"
        )

        crop_output = run_script(
            "crop_pieces.py",
            ["--ids", board_id]
        )

        crops = list(
            CROP_DIR.glob("r??_c??.png")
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

        # 10.5. Nhan dien CNN
        send_progress(
            "BUOC 3/3: DANG NHAN DIEN RESNET18"
        )

        cnn_output = run_script(
            "predict_board.py",
            ["--board", board_id]
        )

        if not CSV_PATH.exists():
            raise RuntimeError(
                "CNN khong tao CSV\n"
                + cnn_output[-1200:]
            )

        # 10.6. Doc ma tran ban co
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
            time.monotonic() - started
        )

        # 10.7. Kiem tra do tin cay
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

        # 10.8. Ve ban co ao
        image = vb.create_virtual_board(
            board,
            unsure
        )

        virtual_frame = cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2BGR
        )

        # 10.9. Gui ket qua thanh cong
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

    except Exception as e:
        elapsed = (
            time.monotonic() - started
        )

        RESULT_QUEUE.put(
            (
                "FAILED",
                scan_number,
                str(e),
                elapsed
            )
        )


# 11. CHUONG TRINH CHINH
def main():
    print("=" * 50)
    print("CAMERA VA NHAN DIEN AI TRUC TIEP")
    print("=" * 50)

    print("Camera DroidCam:", CAMERA_INDEX)
    print("Tu dong nhan dien theo chu ky")
    print("Nhan Q hoac ESC de thoat")
    print(flush=True)

    # 11.1. Ket noi camera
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

    # 11.2. Khoi tao ArUco
    marker_corners = geo.load_config()
    detector = geo.create_detector()

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        PANEL_WIDTH * 2,
        PANEL_HEIGHT + HEADER_HEIGHT
    )

    virtual_frame = create_waiting_frame()

    detected = {}
    H = None

    marker_status = "DANG TIM MARKER"
    ai_status = "CHUA NHAN DIEN"

    worker = None
    last_scan_end = 0.0

    scan_number = 0
    frame_count = 0

    try:
        while True:
            # 11.3. Doc video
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

            # 11.4. Phat hien ArUco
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

            # 11.5. Lay thong bao tu worker
            try:
                while True:
                    result = RESULT_QUEUE.get_nowait()
                    kind = result[0]

                    if kind == "PROGRESS":
                        ai_status = result[1]

                    elif kind == "OK":
                        _, number, new_frame, pieces, unsure, seconds = result

                        virtual_frame = new_frame
                        ai_status = "AI DA CAP NHAT"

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

                    elif kind == "REVIEW":
                        _, number, pieces, unsure, seconds = result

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

                    elif kind == "FAILED":
                        _, number, error, seconds = result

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

            # 11.6. Kiem tra worker hoan thanh
            if (
                worker is not None
                and not worker.is_alive()
            ):
                worker.join()
                worker = None
                last_scan_end = time.monotonic()

            # 11.7. Tu dong bat dau luot moi
            can_scan = (
                worker is None
                and marker_status == "ARUCO OK"
                and H is not None
                and (
                    time.monotonic() - last_scan_end
                ) >= SCAN_INTERVAL
            )

            if can_scan:
                scan_number += 1

                snapshot = frame.copy()

                worker = threading.Thread(
                    target=recognize_frame,
                    args=(snapshot, scan_number),
                    daemon=True
                )

                worker.start()

                ai_status = "AI DANG XU LY"

            # 11.8. Ve marker tren camera
            camera_view = geo.annotate_camera(
                frame,
                detected,
                H
            )

            # 11.9. Tao hai khung
            left = make_panel(
                camera_view,
                f"CAMERA DROIDCAM - {marker_status}"
            )

            # Rut gon thong bao de vua khung
            if ai_status.startswith("BUOC"):
                display_status = ai_status.replace(
                    "DANG XU LY ", ""
                ).replace(
                    "DANG NHAN DIEN ", ""
                )
            else:
                display_status = ai_status

            right = make_panel(
                virtual_frame,
                f"BAN CO AO - {display_status}"
            )

            combined = np.hstack(
                (left, right)
            )

            cv2.imshow(
                WINDOW_NAME,
                combined
            )

            # 11.10. Phim thoat
            key = cv2.waitKey(1) & 0xFF

            if key in (
                ord("q"),
                ord("Q"),
                27
            ):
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

        if worker is not None and worker.is_alive():
            print(
                "Luu y: luot AI dang xu ly co the "
                "chua ghi xong file tam.",
                flush=True
            )

        print(
            "DA DONG GIAO DIEN.",
            flush=True
        )


# 12. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
