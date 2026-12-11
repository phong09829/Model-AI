
# 1. IMPORT THU VIEN

import csv
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import live_geometry as geo
import virtual_board as vb

from predict_board import BoardPredictor
from board_optimizer import (
    read_top3_csv,
    optimize_board,
    verify_results,
    save_results,
)


# 2. CAU HINH

BASE = Path(__file__).resolve().parents[1]

CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF
ROTATE_MODE = 1

LIVE_BOARD_ID = 9000
ROWS = 10
COLS = 9
SCAN_INTERVAL = 5.0
DETECT_EVERY = 10
MAX_RMS_PX = 3.0
MAX_UNSURE = 10
SCRIPT_TIMEOUT = 180

REJECT_EMPTY_BOARD = True
REQUIRE_BOTH_GENERALS = True

MIN_AUTO_CORRECTION_PROB = 0.70

PANEL_WIDTH = 600
PANEL_HEIGHT = 720
HEADER_HEIGHT = 45

WINDOW_NAME = "CAMERA VA NHAN DIEN AI TRUC TIEP"
FONT = cv2.FONT_HERSHEY_SIMPLEX

RESULT_QUEUE = queue.Queue()

CSV_FIELDS = [
    "row",
    "col",
    "x_mm",
    "y_mm",
    "label",
    "confidence",
    "status",
]


# 3. DUONG DAN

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

PRED_DIR = BASE / "runs" / "predictions"

CSV_PATH = (
    PRED_DIR / f"board_v{LIVE_BOARD_ID}.csv"
)

TOP3_PATH = (
    PRED_DIR / f"board_v{LIVE_BOARD_ID}_top3.csv"
)

OPTIMIZED_PATH = (
    PRED_DIR / f"board_v{LIVE_BOARD_ID}_optimized.csv"
)

CHECKED_PATH = (
    PRED_DIR / f"board_v{LIVE_BOARD_ID}_checked.csv"
)

ANNOTATED_PATH = (
    PRED_DIR / f"board_v{LIVE_BOARD_ID}_annotated.png"
)

DEBUG_DIR = BASE / "runs" / "live_debug"


# 4. XOAY ANH CAMERA

def rotate_frame(frame):

    rotations = {
        1: cv2.ROTATE_90_CLOCKWISE,
        2: cv2.ROTATE_90_COUNTERCLOCKWISE,
        3: cv2.ROTATE_180,
    }

    if ROTATE_MODE in rotations:
        return cv2.rotate(
            frame,
            rotations[ROTATE_MODE]
        )

    return frame


# 5. CO ANH VAO KHUNG

def fit_image(image, width, height):

    canvas = np.full(
        (height, width, 3),
        40,
        dtype=np.uint8
    )

    if image is None or image.size == 0:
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


# 6. TAO GIAO DIEN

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
        title[:65],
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


def render_virtual_board(csv_path):

    board, unsure = vb.read_board_csv(
        csv_path
    )

    image = vb.create_virtual_board(
        board,
        unsure
    )

    frame = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

    piece_count = sum(
        label != "trong"
        for line in board
        for label in line
    )

    return frame, piece_count, len(unsure)


# 7. GUI THONG BAO

def send_progress(message):

    print(
        message,
        flush=True
    )

    RESULT_QUEUE.put(
        ("PROGRESS", message)
    )


# 8. CHAY HOMOGRAPHY VA CROP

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
            f"{script_name} qua "
            f"{SCRIPT_TIMEOUT} giay"
        ) from error

    elapsed = (
        time.perf_counter() - started
    )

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


# 9. XOA FILE TAM CU

def clear_old_results():

    for folder in (
        GEOMETRY_DIR,
        CROP_DIR
    ):
        if folder.exists():
            shutil.rmtree(folder)

    for path in (
        CSV_PATH,
        TOP3_PATH,
        OPTIMIZED_PATH,
        CHECKED_PATH,
        ANNOTATED_PATH
    ):
        if path.exists():
            path.unlink()


# 10. LUU THONG TIN KIEM TRA

def save_debug(scan_number, reason):

    folder = (
        DEBUG_DIR / f"scan_{scan_number:04d}"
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
        ),
        (
            TOP3_PATH,
            "top3.csv"
        ),
        (
            OPTIMIZED_PATH,
            "optimized.csv"
        ),
        (
            CHECKED_PATH,
            "checked.csv"
        ),
    ]

    for source, filename in files:
        if source.is_file():
            shutil.copy2(
                source,
                folder / filename
            )

    (
        folder / "reason.txt"
    ).write_text(
        str(reason),
        encoding="utf-8"
    )

    print(
        f"DA LUU DEBUG: {folder}",
        flush=True
    )


# 11. TOI UU THEO LUAT CO

def create_checked_csv():

    if not CSV_PATH.is_file():
        raise RuntimeError(
            "Khong tim thay CSV cua ResNet18"
        )

    if not TOP3_PATH.is_file():
        raise RuntimeError(
            "Khong tim thay Top 3 cua ResNet18"
        )

    # 11.1. Doc du lieu Top 3
    records = read_top3_csv(
        TOP3_PATH
    )

    # 11.2. Tim to hop nhan hop ly
    optimized = optimize_board(
        records,
        strict_pawns=False
    )

    # 11.3. Kiem tra rang buoc
    violations, counts = verify_results(
        optimized,
        strict_pawns=False
    )

    # Luon luu de xem lai de xuat
    save_results(
        OPTIMIZED_PATH,
        optimized
    )

    if violations:
        raise ValueError(
            "Vi pham rang buoc: "
            + "; ".join(violations[:5])
        )

    # 11.4. In so luong quan
    print(
        "\nKIEM TRA LUAT CO TUONG",
        flush=True
    )

    print(
        f"  Tuong do: {counts['tuong_do']}"
        f" | Tuong den: {counts['tuong_den']}",
        flush=True
    )

    print(
        f"  Xe do: {counts['xe_do']}"
        f" | Xe den: {counts['xe_den']}",
        flush=True
    )

    print(
        f"  Tong so quan: {sum(counts.values())}",
        flush=True
    )

    # 11.5. Kiem tra Tuong
    # Khong chap nhan thieu Tuong khi dang choi
    if REQUIRE_BOTH_GENERALS:
        if (
            counts["tuong_do"] != 1
            or counts["tuong_den"] != 1
        ):
            raise ValueError(
                "THIEU TUONG: "
                f"do={counts['tuong_do']}, "
                f"den={counts['tuong_den']}"
            )

    # 11.6. Lay nhung o thay doi
    changed = [
        item
        for item in optimized
        if int(item["changed"]) == 1
    ]

    print(
        "  So o de xuat sua:",
        len(changed),
        flush=True
    )

    for item in changed:

        position = (
            f"r{int(item['row']):02d}"
            f"_c{int(item['col']):02d}"
        )

        print(
            f"  {position}: "
            f"{item['original_label']}"
            f" -> {item['optimized_label']} "
            f"({float(item['optimized_probability']) * 100:.1f}%)",
            flush=True
        )

    # 11.7. Doc CSV CNN goc
    with CSV_PATH.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        original_rows = list(
            csv.DictReader(file)
        )

    if len(original_rows) != ROWS * COLS:
        raise RuntimeError(
            "CSV goc khong du 90 vi tri"
        )

    # 11.8. Tra cuu nhan toi uu theo toa do
    by_position = {
        (
            int(item["row"]),
            int(item["col"])
        ): item
        for item in optimized
    }

    checked_rows = []
    seen = set()

    for row in original_rows:

        position = (
            int(row["row"]),
            int(row["col"])
        )

        if (
            position in seen
            or position not in by_position
        ):
            raise RuntimeError(
                "CSV bi trung hoac sai toa do"
            )

        seen.add(position)

        suggestion = by_position[position]

        item = {
            name: row[name]
            for name in CSV_FIELDS
        }

        item["label"] = (
            suggestion["optimized_label"]
        )

        item["confidence"] = (
            suggestion["optimized_probability"]
        )

        # O da sua van phai hien canh bao
        if int(suggestion["changed"]) == 1:
            item["status"] = "UNSURE"

        checked_rows.append(item)

    # 11.9. Luu file da kiem tra
    with CHECKED_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()
        writer.writerows(checked_rows)

    # 11.10. Danh dau cac truong hop chua du tin cay
    reasons = []

    fallback = [
        item
        for item in optimized
        if item["reason"]
        == "DUNG_PHUONG_AN_TRONG_DU_PHONG"
    ]

    if fallback:
        reasons.append(
            f"{len(fallback)} o dung nhan trong du phong"
        )

    low_confidence = [
        item
        for item in changed
        if float(
            item["optimized_probability"]
        ) < MIN_AUTO_CORRECTION_PROB
    ]

    if low_confidence:
        reasons.append(
            f"{len(low_confidence)} o sua nhan "
            f"duoi {MIN_AUTO_CORRECTION_PROB * 100:.0f}%"
        )

    return (
        CHECKED_PATH,
        len(changed),
        reasons
    )


# 12. NHAN DIEN MOT FRAME

def recognize_frame(
    frame,
    scan_number,
    predictor
):

    started = time.perf_counter()

    # 12.1. Tu choi nhung van cho phep xem tam
    def reject(
        reason,
        preferred_csv=None,
        pieces=0,
        unsure=0
    ):

        elapsed = (
            time.perf_counter() - started
        )

        preview_frame = None

        # Tao anh ban co tam neu co du lieu
        for path in (
            preferred_csv,
            CSV_PATH
        ):
            if path is None:
                continue

            if not path.is_file():
                continue

            try:
                preview_frame, _, _ = (
                    render_virtual_board(path)
                )
                break

            except Exception as error:
                print(
                    "Khong tao duoc ban co tam:",
                    error,
                    flush=True
                )

        print(
            "CAN KIEM TRA: " + str(reason),
            flush=True
        )

        try:
            save_debug(
                scan_number,
                reason
            )

        except Exception as error:
            print(
                "Khong luu duoc debug:",
                error,
                flush=True
            )

        RESULT_QUEUE.put(
            (
                "REVIEW",
                scan_number,
                preview_frame,
                pieces,
                unsure,
                elapsed,
                str(reason)
            )
        )

    try:

        send_progress(
            f"\n===== LUOT NHAN DIEN {scan_number} ====="
        )

        # 12.2. Xoa du lieu tam
        clear_old_results()

        # 12.3. Luu anh camera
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

        # 12.4. Homography
        send_progress(
            "BUOC 1/4: DANG XU LY HOMOGRAPHY"
        )

        geometry_output = run_script(
            "check_board_geometry.py",
            [
                "--ids",
                str(LIVE_BOARD_ID)
            ]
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
        ) as file:
            geometry = json.load(file)

        if geometry.get("status") != "OK":
            raise RuntimeError(
                "Homography khong dat OK: "
                + str(geometry.get("status"))
            )

        print(
            "  Homography: OK",
            flush=True
        )

        # 12.5. Crop
        send_progress(
            "BUOC 2/4: DANG CROP 90 VI TRI"
        )

        crop_output = run_script(
            "crop_pieces.py",
            [
                "--ids",
                str(LIVE_BOARD_ID)
            ]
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

        # 12.6. ResNet18
        send_progress(
            "BUOC 3/4: DANG NHAN DIEN RESNET18"
        )

        cnn_started = time.perf_counter()

        predictor.predict_board(
            LIVE_BOARD_ID
        )

        print(
            f"  ResNet18: "
            f"{time.perf_counter() - cnn_started:.2f} giay",
            flush=True
        )

        if not CSV_PATH.is_file():
            raise RuntimeError(
                "ResNet18 khong tao CSV"
            )

        # 12.7. Doc ket qua CNN goc
        _, raw_pieces, raw_unsure = (
            render_virtual_board(
                CSV_PATH
            )
        )

        # 12.8. Chan ket qua 0 quan bat thuong
        if (
            REJECT_EMPTY_BOARD
            and raw_pieces == 0
        ):

            reject(
                "Nhan 0 quan bat thuong",
                preferred_csv=CSV_PATH,
                pieces=raw_pieces,
                unsure=raw_unsure
            )

            return

        # 12.9. Kiem tra luat co
        send_progress(
            "BUOC 4/4: DANG KIEM TRA LUAT CO"
        )

        try:
            checked_path, changed_count, reasons = (
                create_checked_csv()
            )

        except (
            ValueError,
            RuntimeError,
            KeyError,
            FileNotFoundError
        ) as error:

            reject(
                f"Luat co: {error}",
                preferred_csv=CSV_PATH,
                pieces=raw_pieces,
                unsure=raw_unsure
            )

            return

        # 12.10. Tao anh tu ket qua da toi uu
        (
            virtual_frame,
            piece_count,
            unsure_count
        ) = render_virtual_board(
            checked_path
        )

        # 12.11. Danh gia ket qua
        if (
            REJECT_EMPTY_BOARD
            and piece_count == 0
        ):

            reasons.append(
                "Ket qua sau toi uu co 0 quan"
            )

        if unsure_count > MAX_UNSURE:
            reasons.append(
                f"Qua nhieu UNSURE: {unsure_count}"
            )

        # 12.12. Neu chua du tin cay
        if reasons:

            reject(
                "; ".join(reasons),
                preferred_csv=checked_path,
                pieces=piece_count,
                unsure=unsure_count
            )

            return

        # 12.13. Ket qua duoc xac nhan
        elapsed = (
            time.perf_counter() - started
        )

        RESULT_QUEUE.put(
            (
                "OK",
                scan_number,
                virtual_frame,
                piece_count,
                unsure_count,
                elapsed,
                changed_count
            )
        )

    except Exception as error:

        RESULT_QUEUE.put(
            (
                "FAILED",
                scan_number,
                str(error),
                time.perf_counter() - started
            )
        )


# 13. NHAN KET QUA AI

def handle_results(
    virtual_frame,
    ai_status,
    has_confirmed_board
):

    while True:

        try:
            result = RESULT_QUEUE.get_nowait()

        except queue.Empty:
            break

        kind = result[0]

        # 13.1. Tien do
        if kind == "PROGRESS":
            ai_status = result[1]

        # 13.2. Ban co duoc xac nhan
        elif kind == "OK":

            (
                _,
                number,
                new_frame,
                pieces,
                unsure,
                seconds,
                changed
            ) = result

            virtual_frame = new_frame
            has_confirmed_board = True

            ai_status = (
                f"DA XAC NHAN - LUOT {number}"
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
                f"So o duoc sua: {changed}",
                flush=True
            )

            print(
                f"Thoi gian: {seconds:.2f} giay",
                flush=True
            )

        # 13.3. Ban co chua duoc xac nhan
        elif kind == "REVIEW":

            (
                _,
                number,
                preview_frame,
                pieces,
                unsure,
                seconds,
                reason
            ) = result

            # Neu chua tung co ban co hop le:
            # hien ban co tam de nguoi dung kiem tra.
            #
            # Neu da co ban co xac nhan:
            # giu nguyen ban co do.
            if (
                not has_confirmed_board
                and preview_frame is not None
            ):

                virtual_frame = preview_frame

                ai_status = (
                    f"CHUA XAC NHAN - LUOT {number}"
                )

            elif has_confirmed_board:

                ai_status = (
                    "GIU BAN CO DA XAC NHAN"
                )

            else:

                ai_status = (
                    "CHUA CO BAN CO TAM"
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
                f"So quan: {pieces}",
                flush=True
            )

            print(
                f"UNSURE: {unsure}",
                flush=True
            )

            if has_confirmed_board:
                print(
                    "Giu ban co da xac nhan",
                    flush=True
                )

            elif preview_frame is not None:
                print(
                    "Dang hien ban co TAM, "
                    "CHUA XAC NHAN",
                    flush=True
                )

            else:
                print(
                    "Khong co du lieu de hien ban co tam",
                    flush=True
                )

            print(
                f"Thoi gian: {seconds:.2f} giay",
                flush=True
            )

        # 13.4. Loi chuong trinh
        elif kind == "FAILED":

            (
                _,
                number,
                error,
                seconds
            ) = result

            ai_status = (
                "AI FAILED - GIU BAN CO HIEN TAI"
            )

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

    return (
        virtual_frame,
        ai_status,
        has_confirmed_board
    )


# 14. CHUONG TRINH CHINH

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
        "Nhan Q hoac ESC de thoat\n",
        flush=True
    )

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

        # 14.1. Nap ArUco
        marker_corners = geo.load_config()
        detector = geo.create_detector()

        # 14.2. Nap CNN mot lan
        print(
            "DANG NAP RESNET18 VAO RAM...",
            flush=True
        )

        predictor = BoardPredictor()

        print(
            "RESNET18 SAN SANG!",
            flush=True
        )

        # 14.3. Mo giao dien
        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            PANEL_WIDTH * 2,
            PANEL_HEIGHT + HEADER_HEIGHT
        )

        # 14.4. Trang thai ban dau
        virtual_frame = create_waiting_frame()

        has_confirmed_board = False

        detected = {}
        H = None

        marker_status = "DANG TIM MARKER"
        ai_status = "CHUA NHAN DIEN"

        last_scan_end = 0.0
        scan_number = 0
        frame_count = 0

        # 14.5. Vong lap camera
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

            # 14.6. Phat hien marker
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

            # 14.7. Nhan ket qua tu worker
            (
                virtual_frame,
                ai_status,
                has_confirmed_board
            ) = handle_results(
                virtual_frame,
                ai_status,
                has_confirmed_board
            )

            # 14.8. Kiem tra worker
            if (
                worker is not None
                and not worker.is_alive()
            ):

                worker.join()
                worker = None

                last_scan_end = (
                    time.monotonic()
                )

            # 14.9. Bat dau nhan dien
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

            # 14.10. Ve luoi camera
            camera_view = geo.annotate_camera(
                frame,
                detected,
                H
            )

            # 14.11. Tao hai khung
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

            # 14.12. Ghep giao dien
            combined = np.hstack(
                (left, right)
            )

            cv2.imshow(
                WINDOW_NAME,
                combined
            )

            # 14.13. Phim thoat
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


# 15. CHAY CHUONG TRINH

if __name__ == "__main__":
    main()
