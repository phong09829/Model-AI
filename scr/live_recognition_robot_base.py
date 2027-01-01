
# 1. IMPORT THU VIEN

import csv
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from uuid import uuid4
from pathlib import Path
from move_display import (
    SIDEBAR_WIDTH,
    create_move_sidebar
)


import cv2
import numpy as np

import live_geometry as geo
import virtual_board as vb
from move_detector import detect_move, read_board_csv as read_move_csv, print_result
from move_rules import check_piece_move 
from game_end import evaluate_game_end
from check_tuong import validate_move_with_check
from context_validator import recover_board
from context_one_scan import analyze_move, count_pieces
from predict_board_optimized import BoardPredictor
from board_coordinates import load_board_geometry, convert_move
from robot_simulator import build_robot_plan, print_robot_plan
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
SCAN_INTERVAL = 1.0
DETECT_EVERY = 10
MAX_RMS_PX = 3.0
MAX_UNSURE = 10
SCRIPT_TIMEOUT = 180

REJECT_EMPTY_BOARD = True
REQUIRE_BOTH_GENERALS = True
# Quan Do di truoc theo luat co tuong
FIRST_TURN = "do"

# Ten hien thi cua hai ben
TURN_NAMES = {
    "do": "DO",
    "den": "DEN"
}

# TOA DO DE ROBOT SO VOI GOC TREN TRAI BAN CO (MM)
# Robot ben trai, ngang giua ban; cac truc XY cung huong voi ban co.
ROBOT_BASE_X_BOARD_MM = -180.0
ROBOT_BASE_Y_BOARD_MM = 184.0
ROBOT_BASE_ANGLE_DEG = 0.0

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
MOVE_DIR = BASE / "runs" / "moves"
STABLE_SCANS = 1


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
        strict_pawns=True
    )

    # 11.3. Kiem tra rang buoc
    violations, counts = verify_results(
        optimized,
        strict_pawns=True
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

    piece_names = [
        ("tuong", "Tuong"),
        ("si", "Si"),
        ("tuong_voi", "Tuong voi"),
        ("xe", "Xe"),
        ("ma", "Ma"),
        ("phao", "Phao"),
        ("tot", "Tot"),
    ]

    for key, name in piece_names:
        red = counts.get(f"{key}_do", 0)
        black = counts.get(f"{key}_den", 0)

        print(
            f"  {name:<12}: "
            f"Do = {red} | Den = {black}",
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
        move_board = None
        move_unsure = set()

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
                # Doc ca hinh anh va ma tran quan co
                candidate_frame, _, _ = render_virtual_board(path)
                candidate_board, candidate_unsure = read_move_csv(path)

                preview_frame = candidate_frame
                move_board = candidate_board
                move_unsure = set(candidate_unsure)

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
                str(reason),
                move_board,
                move_unsure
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
        move_board, move_unsure = read_move_csv(checked_path)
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
                changed_count,
                move_board,
                move_unsure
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


# 13. THEO DOI NUOC DI

class MoveTracker: 
    # Kiem tra bat buoc co dung hai Tuong
    def has_both_generals(self, board):

        if board is None:
            return False

        # Kiem tra ma tran 10 x 9
        if len(board) != 10:
            return False

        if any(len(row) != 9 for row in board):
            return False

        # Dem Tuong do va Tuong den
        tuong_den = sum(
            piece == "tuong_den"
            for row in board
            for piece in row
        )

        tuong_do = sum(
            piece == "tuong_do"
            for row in board
            for piece in row
        )

        # Bat buoc moi ben co dung 1 Tuong
        return tuong_den == 1 and tuong_do == 1
    def __init__(self):
        self.base = None
        self.base_unsure = set()
        self.pending = None
        self.pending_unsure = set()
        self.streak = 0
        self.capture_candidate = None
        self.capture_candidate_scan = None
        self.capture_streak = 0

        self.latest = None
        self.preview = None
        self.checked_color = None
        self.next_color = FIRST_TURN
        # Trang thai ket thuc van co
        self.game_over = False
        self.winner = None
        self.game_over_reason = None

        self.status = "CHO BAN CO MOC"
        self.last_move = "Chua co nuoc di"
        self.count = 0
        self.last_event = None
        self.last_event_at = None
        # Thong bao toa do tren man hinh ban co ao
        self.robot_notice_lines = []
        self.recent_moves = []
        self.history = MOVE_DIR / (
            datetime.now().strftime("moves_%Y%m%d_%H%M%S_")
            + uuid4().hex[:8] + ".jsonl"
        )
    def load_recent_moves(self):
        events = []

        if not MOVE_DIR.exists():
            return events

        files = sorted(
            MOVE_DIR.glob("moves_*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        for path in files:
            try:
                with path.open("r", encoding="utf-8") as f:
                    lines = f.readlines()

                for line in reversed(lines):
                    if not line.strip():
                        continue

                    item = json.loads(line)

                    if item.get("status") in ("MOVE", "CAPTURE"):
                        events.append(item)

                    if len(events) >= 5:
                        return list(reversed(events))

            except (OSError, ValueError) as error:
                print("LOI DOC LICH SU:", error, flush=True)

        return list(reversed(events))
    # Xoa ung vien an quan dang cho
    def clear_capture_candidate(self):
        self.capture_candidate = None
        self.capture_candidate_scan = None
        self.capture_streak = 0

    # Xoa trang thai dang cho
    def clear_pending(self):
        self.pending = None
        self.pending_unsure = set()
        self.streak = 0
        self.clear_capture_candidate()

    # Xac minh nuoc an quan khi co UNSURE
    def try_confirm_uncertain_capture(
        self,
        number,
        board,
        unsure
    ):
        # 1. Phai co ban co moc va ban co moi
        if self.base is None or board is None:
            self.clear_capture_candidate()
            return False

        board = tuple(tuple(row) for row in board)
        unsure = set(unsure)

        # 2. Kiem tra ket qua ban dau
        initial = detect_move(
            self.base,
            board,
            self.base_unsure,
            unsure
        )

        if (
            initial["status"] != "REVIEW"
            or initial.get("reason")
            != "O nguon hoac o dich chua du tin cay"
        ):
            self.clear_capture_candidate()
            return False

        # 3. Tim ung vien nuoc an quan
        # Bo qua UNSURE chi de phan tich ung vien
        candidate = detect_move(
            self.base,
            board,
            (),
            ()
        )

        if candidate["status"] != "CAPTURE":
            self.clear_capture_candidate()
            return False

        source = candidate["from"]
        destination = candidate["to"]
        moving_piece = candidate["piece"]
        captured_piece = candidate["captured"]

        # 4. Kiem tra quan di va quan bi an
        if (
            moving_piece is None
            or captured_piece is None
            or moving_piece.rsplit("_", 1)[-1]
            == captured_piece.rsplit("_", 1)[-1]
        ):
            self.clear_capture_candidate()
            return False

        # 5. Kiem tra luat di chuyen
        move_check = check_piece_move(
            self.base,
            source,
            destination
        )

        # 6. Kiem tra chieu Tuong
        check_result = validate_move_with_check(
            self.base,
            board,
            source,
            destination
        )

        if (
            not move_check["valid"]
            or not check_result["valid"]
        ):
            self.clear_capture_candidate()
            return False

        # 7. Tao dau hieu nuoc an quan
        signature = (
            source,
            destination,
            moving_piece,
            captured_piece,
            board
        )

        # 8. Dem hai luot quet doc lap
        if self.capture_candidate == signature:
            if self.capture_candidate_scan != number:
                self.capture_streak += 1
                self.capture_candidate_scan = number
        else:
            self.capture_candidate = signature
            self.capture_candidate_scan = number
            self.capture_streak = 1

        print(
            "XAC MINH AN QUAN CO UNSURE:",
            f"{self.capture_streak}/2",
            moving_piece,
            source,
            "->",
            destination,
            "AN",
            captured_piece,
            flush=True
        )

        # 9. Chua du hai luot thi khong ghi
        if self.capture_streak < 2:
            self.status = "CHO XAC MINH AN QUAN 1/2"
            return False

        # 10. Chi mien UNSURE o nguon va dich
        trusted = {
            source,
            destination
        }

        self.clear_capture_candidate()

        # 11. Quay lai ham accept de ghi lich su
        return self.accept(
            number,
            board,
            unsure - trusted,
            "AUTO_CAPTURE_CONTEXT",
            trusted_capture_positions=trusted
        )

    def reset(self):
        self.base = None
        self.base_unsure = set()
        self.preview = None
        self.latest = None
        self.last_event = None
        self.last_event_at = None
        self.checked_color = None
        self.robot_notice_lines = []

        # Reset ket qua thang thua
        self.game_over = False
        self.winner = None
        self.game_over_reason = None
        self.next_color = FIRST_TURN
        self.clear_pending()
        self.status = "DA RESET - CHO BAN CO MOC MOI"
        self.last_move = "Chua co nuoc di tu moc moi"
        print("DA RESET MOC; GIU NGUYEN LICH SU", flush=True)

    def observe(self, number, frame, board, unsure, accepted):
        print(
            f"\nMOVE DEBUG | Luot {number} "
            f"| accepted={accepted}",
            flush=True
        )

        if board is None or frame is None:
            self.clear_capture_candidate()
            self.latest = None
            self.status = "KHONG CO DU LIEU BAN CO"
            print("MOVE DEBUG: KHONG CO MA TRAN BAN CO", flush=True)
            return

        board = tuple(tuple(row) for row in board)
        unsure = set(unsure)

        self.latest = (number, frame, board, unsure)

        if self.preview is not None:
            print("MOVE DEBUG: DANG O CHE DO XEM TAM", flush=True)
            return

        if self.base is None:

            self.status = "CHUA CO MOC - NHAN P ROI C"

            print(
                "MOVE DEBUG: CHUA CO BAN CO MOC",
                flush=True
            )

            print(
                "NHAN P DE XEM TAM, C DE XAC NHAN",
                flush=True
            )

            return False

        # So sanh ban co moi voi ban co moc
        differences = []

        for r in range(10):
            for c in range(9):
                old_piece = self.base[r][c]
                new_piece = board[r][c]

                if old_piece != new_piece:
                    differences.append((r, c))

                    print(
                        f"THAY DOI r{r:02d}_c{c:02d}: "
                        f"{old_piece} -> {new_piece}",
                        flush=True
                    )

        print(
            f"MOVE DEBUG: {len(differences)} o thay doi",
            flush=True
        )

        # Kiem tra luot REVIEW
        if not accepted:

            # Thu xac minh nuoc an quan co UNSURE
            if self.try_confirm_uncertain_capture(
                number,
                board,
                unsure
            ):
                return True

            # Giu ban co moc neu CNN chua xac minh duoc nuoc di
            if self.capture_streak == 0:
                self.status = (
                    "DA CO MOC - CNN CHUA XAC MINH NUOC DI"
                )
            print(
                "MOVE DEBUG: LUOT BI REVIEW - CHUA GHI LICH SU",
                flush=True
            )

            return False

        # Xu ly nuoc di du tin cay
        return self.accept(
            number,
            board,
            unsure,
            "AUTO"
        )

    def accept(
        self,
        number,
        board,
        unsure,
        mode,
        trusted_capture_positions=()
    ):

        # 1. Kiem tra du hai Tuong truoc khi xac nhan
        if self.game_over:
            print(
                "VAN CO DA KET THUC - NHAN R DE RESET",
                flush=True
            )
            return False
        if not self.has_both_generals(board):

            self.status = "THIEU TUONG - GIU BAN CO MOC"

            print(
                "CANH BAO: BAN CO MOI THIEU "
                "TUONG DEN HOAC TUONG DO",
                flush=True
            )

            print(
                "KHONG CAP NHAT BAN CO MOC",
                flush=True
            )

            print(
                "KHONG GHI LICH SU NUOC DI",
                flush=True
            )

            self.clear_capture_candidate()

            return False

        # 2. Kiem tra ban co moc hien tai
        if (
            self.base is not None
            and not self.has_both_generals(self.base)
        ):

            self.status = "BAN CO MOC THIEU TUONG"

            print(
                "CANH BAO: BAN CO MOC KHONG HOP LE",
                flush=True
            )

            return False

        # 3. Tao ban co moc neu chua co
        if self.base is None:

            # Kiem tra ban co truoc khi luu
            try:
                remaining, captured = count_pieces(board)

            except ValueError as error:
                self.status = "BAN CO MOC KHONG HOP LE"

                print(
                    "KHONG THE XAC NHAN BAN CO:",
                    error,
                    flush=True
                )

                return False

            # Luu ban co da xac nhan
            self.base = tuple(
                tuple(row)
                for row in board
            )

            self.base_unsure = set(unsure)

            self.status = (
                "BAN CO DA XAC NHAN - " + mode
            )

            # In tong so quan
            print(
                "\nBAN CO MOC DA DUOC XAC NHAN",
                flush=True
            )

            print(
                "Tong quan con tren ban:",
                sum(remaining.values()),
                flush=True
            )

            print(
                "Tong quan thieu so voi 32 quan:",
                sum(captured.values()),
                flush=True
            )

            # In so quan con lai
            print(
                "SO QUAN CON LAI:",
                flush=True
            )

            for piece in sorted(remaining):
                print(
                    f"  {piece}: {remaining[piece]}",
                    flush=True
                )

            # In so quan da thieu
            print(
                "SO QUAN DA THIEU:",
                flush=True
            )

            for piece in sorted(captured):
                if captured[piece] > 0:
                    print(
                        f"  {piece}: {captured[piece]}",
                        flush=True
                    )

            return True
        print(
            "DANG KIEM TRA NUOC DI VOI BAN CO MOC",
            flush=True
        )
        # Lay cac o an quan da duoc xac minh
        trusted = set(trusted_capture_positions)

        # Chi loai UNSURE tai cac o da xac minh
        result = detect_move(
            self.base,
            board,
            set(self.base_unsure) - trusted,
            set(unsure) - trusted
        )

        kind = result["status"]

        # REVIEW do UNSURE thi thu xac minh CAPTURE
        if kind == "REVIEW" and not trusted:
            return self.try_confirm_uncertain_capture(
                number,
                board,
                unsure
            )

        # Xoa ung vien khi khong phai CAPTURE da xac minh
        if (
            kind != "CAPTURE"
            or mode != "AUTO_CAPTURE_CONTEXT"
        ):
            self.clear_capture_candidate()
        # In ket qua phat hien nuoc di
        print(
            "MOVE DETECTOR:",
            kind,
            "|",
            result.get("reason", ""),
            flush=True
        )

        print(
            "Quan:",
            result.get("piece"),
            "| Tu:",
            result.get("from"),
            "| Den:",
            result.get("to"),
            flush=True
        )        
        if kind == "NO_CHANGE":
            print(
                "BAN CO KHONG DOI - KHONG CO NUOC DI DE GHI",
                flush=True
            )
            self.base_unsure = set(unsure)

            if self.checked_color is not None:
                self.status = (
                    "CHIEU TUONG " +
                    self.checked_color.upper()
                )
            else:
                self.status = "BAN CO KHONG DOI"

            return True
        if kind not in ("MOVE", "CAPTURE"):
            self.status = kind + " - GIU MOC; P/C HOAC R"
            print(
                "MOVE TRACKER:",
                kind,
                result["reason"],
                flush=True
            )
            return False

        # 13.1. KIEM TRA LUOT DANH
        moving_color = result["piece"].rsplit("_", 1)[-1]

        if moving_color != self.next_color:

            expected_name = TURN_NAMES[self.next_color]
            actual_name = TURN_NAMES.get(
                moving_color,
                moving_color
            )

            self.status = (
                "SAI LUOT - PHAI DI QUAN " + expected_name
            )

            print(
                "\nCANH BAO: DI SAI LUOT",
                flush=True
            )

            print(
                "DANG DEN LUOT QUAN:",
                expected_name,
                flush=True
            )

            print(
                "NHUNG PHAT HIEN QUAN:",
                actual_name,
                flush=True
            )

            print(
                "KHONG CAP NHAT BAN CO",
                "KHONG GHI LICH SU",
                flush=True
            )

            return False

        # 13.2. KIEM TRA LUAT DI CHUYEN CUA QUAN
        move_check = check_piece_move(
            self.base,
            result["from"],
            result["to"]
        )
        # Canh bao khi nguoi choi di sai luat
        if not move_check["valid"]:
            self.status = "CANH BAO: NUOC DI SAI LUAT"
            self.last_move = str(move_check["reason"])

            print(
                "\nCANH BAO: NUOC DI SAI LUAT",
                flush=True
            )

            print(
                "Quan:",
                result.get("piece"),
                flush=True
            )

            print(
                "Tu:",
                result.get("from"),
                "Den:",
                result.get("to"),
                flush=True
            )

            print(
                "Ly do:",
                move_check["reason"],
                flush=True
            )

            return False
        check_result = validate_move_with_check(
            self.base,
            board,
            result["from"],
            result["to"]
        )

        if not check_result["valid"]:
            self.status = "SAI LUAT - CHUA GIAI CHIEU"
            self.last_move = check_result["reason"]

            print(
                "CANH BAO:",
                check_result["reason"],
                flush=True
            )
            return False
        print(
            "MOVE TRACKER: NUOC DI HOP LE",
            result["piece"],
            result["from"],
            "->",
            result["to"],
            flush=True
        )
        # Xac dinh ben di va ben den luot tiep theo
        moving_color = result["piece"].rsplit("_", 1)[-1]

        next_color = (
            "den" if moving_color == "do" else "do"
        )

        # Kiem tra ket thuc van sau nuoc di
        try:
            end_result = evaluate_game_end(
                board,
                next_color
            )

        except ValueError as error:
            self.status = "LOI KIEM TRA KET THUC VAN CO"

            print(
                "LOI GAME END:",
                error,
                flush=True
            )

            return False

        if end_result["status"] == "INVALID":
            self.status = "BAN CO SAI LUAT - GIU MOC"
            return False

        # Chuyen toa do nguon va dich sang mm truoc khi ghi lich su
        try:
            geometry_mm = load_board_geometry()
            coordinates = convert_move(
                result["from"],
                result["to"],
                geometry_mm,
                piece=result["piece"],
                origin_x_mm=-ROBOT_BASE_X_BOARD_MM,
                origin_y_mm=-ROBOT_BASE_Y_BOARD_MM,
                angle_deg=ROBOT_BASE_ANGLE_DEG
            )
            # Dao truc Y: Y robot duong huong len tren ban co.
            # Giu nguyen X robot va toa do Z tu mat dat.
            for endpoint in ("from", "to"):
                point = coordinates[endpoint]["robot"]
                point["y_mm"] = round(-point["y_mm"], 3)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status = "LOI TOA DO ROBOT - GIU BAN CO MOC"
            print("LOI CHUYEN TOA DO:", error, flush=True)
            return False

        # Tao ke hoach robot mo phong tu nuoc di hop le
        try:
            robot_move = dict(result)
            robot_move["coordinates"] = coordinates
            robot_plan = build_robot_plan(robot_move)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.status = "LOI MO PHONG ROBOT - GIU BAN CO MOC"
            print("LOI TAO LENH MO PHONG:", error, flush=True)
            return False

        # Tao du lieu lich su
        entry = dict(result)
        entry["coordinates"] = coordinates
        entry["robot_simulation"] = robot_plan
        entry["check"] = check_result["check"]
        entry["checked_color"] = check_result["checked_color"]

        # Luu them trang thai van co
        entry["game_status"] = end_result["status"]
        entry["winner"] = end_result["winner"]
        entry["game_over_reason"] = end_result["reason"]
        entry.update(
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            scan=number, move_number=self.count + 1, confirmation=mode
        )
        # Luu thanh cong moi doi moc; tranh mat nuoc di khi loi ghi file.
        try:
            self.history.parent.mkdir(parents=True, exist_ok=True)
            with self.history.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as error:
            self.status = "LOI LUU LICH SU - GIU MOC"
            print("LOI LUU NUOC DI:", error, flush=True)
            return False
        # Luu thong bao toa do de hien duoi khung BAN CO AO
        def fmt_point(x, y, z):
            return f"X={x:.1f}  Y={y:.1f}  Z={z:.1f} mm"

        # Lay toa do theo he robot
        source = coordinates["from"]["robot"]
        destination = coordinates["to"]["robot"]

        sx = float(source["x_mm"])
        sy = float(source["y_mm"])
        dx = float(destination["x_mm"])
        dy = float(destination["y_mm"])

        z_pick = float(robot_plan["pick_z_mm"])

        # Hien thi nuoc an quan
        if robot_plan["status"] == "CAPTURE":
            capture_bin = robot_plan["capture_bin"]

            bx = float(capture_bin["x_mm"])
            by = float(capture_bin["y_mm"])

            self.robot_notice_lines = [
                f"ROBOT | AN QUAN: {robot_plan['captured']}",
                "AN - GAP: " + fmt_point(dx, dy, z_pick),
                "AN - DAT KHAY: " + fmt_point(bx, by, z_pick),
                "DI - GAP: " + fmt_point(sx, sy, z_pick),
                "DI - DAT: " + fmt_point(dx, dy, z_pick),
            ]

        # Hien thi nuoc di thong thuong
        else:
            self.robot_notice_lines = [
                f"ROBOT | {robot_plan['piece']} | {robot_plan['from_square']} -> {robot_plan['to_square']}",
                "TOA DO GAP: " + fmt_point(sx, sy, z_pick),
                "TOA DO DAT: " + fmt_point(dx, dy, z_pick),
            ]

        # Giu thong bao tren terminal, khong in lenh mo/dong kep
        print_robot_plan(robot_plan)

        # Da ghi nuoc di vao lich su thanh cong
        self.count += 1

        # Chuyen luot sang ben doi phuong
        self.next_color = (
            "den" if self.next_color == "do" else "do"
        )

        print(
            "DA CHUYEN LUOT - LUOT QUAN",
            TURN_NAMES[self.next_color],
            "DANH",
            flush=True
        )

        self.last_event = entry
        self.last_event_at = time.monotonic()
        self.recent_moves.append(entry)
        self.recent_moves = self.recent_moves[-5:]
        print(
            f"HIEN THI NUOC DI #{self.count}: "
            f"{entry['piece']} "
            f"{entry['from']} -> {entry['to']}",
            flush=True
        )
        self.base = board    
        self.base_unsure = set(unsure)
        sr, sc = result["from"]
        dr, dc = result["to"]
        self.last_move = (
            f"#{self.count} {kind}: {result['piece']} "
            f"r{sr:02d}_c{sc:02d} -> r{dr:02d}_c{dc:02d}"
        )
         # Lay trang thai chieu Tuong
        self.checked_color = check_result["checked_color"]

        # Nuoc di hop le va dang chieu Tuong
        if self.checked_color is not None:

            self.status = (
                "CHIEU TUONG " +
                self.checked_color.upper()
            )

            print(
                "\nCANH BAO: CHIEU TUONG",
                self.checked_color.upper(),
                flush=True
            )

            print(
                "QUAN CHIEU:",
                result["piece"],
                flush=True
            )

            print(
                "TU:",
                result["from"],
                "DEN:",
                result["to"],
                flush=True
            )

        # Nuoc di hop le nhung khong chieu
        else:
            self.status = "DA GHI NUOC DI - " + mode

        # Kiem tra da ket thuc van hay chua
        if end_result["status"] in ("CHECKMATE", "STALEMATE"):

            self.game_over = True
            self.winner = end_result["winner"]
            self.game_over_reason = end_result["reason"]

            loser = (
                "den" if self.winner == "do" else "do"
            )

            self.status = (
                f"CO {self.winner.upper()} THANG - "
                f"CO {loser.upper()} THUA"
            )

            self.last_move = (
                f"{end_result['reason']} - "
                f"CO {self.winner.upper()} THANG"
            )

            print(
                "\nKET THUC VAN CO",
                flush=True
            )

            print(
                self.status,
                flush=True
            )

            print(
                "LY DO:",
                self.game_over_reason,
                flush=True
            )

            print(
                "NHAN R DE BAT DAU VAN MOI",
                flush=True
            )

        print_result(result)
        print("DA LUU:", self.history, flush=True)

        return True

    def toggle_preview(self):
        self.clear_pending()
        if self.preview is not None:
            self.preview = None
            self.status = "DA DONG XEM TAM"
        elif self.latest is not None:
            self.preview = self.latest
            self.status = f"XEM TAM LUOT {self.preview[0]} - C DE XAC NHAN"
        else:
            self.status = "CHUA CO KET QUA TOI UU DE XEM"

    def confirm_preview(self):

        # Can mo xem tam bang P truoc
        if self.preview is None:
            self.status = "NHAN P DE XEM TAM TRUOC"
            return None

        number, frame, board, _ = self.preview

        # Xac nhan ban co da xem
        if not self.accept(
            number,
            board,
            set(),
            "MANUAL"
        ):
            return None

        self.preview = None
        self.clear_pending()

        # Ve tu ban co da xac nhan
        image = vb.create_virtual_board(
            self.base,
            set()
        )

        confirmed_frame = cv2.cvtColor(
            np.asarray(image),
            cv2.COLOR_RGB2BGR
        )

        # Cap nhat trang thai moi nhat
        self.latest = (
            number,
            confirmed_frame,
            self.base,
            set()
        )

        print(
            "DA XAC NHAN BAN CO BANG P/C",
            flush=True
        )

        return confirmed_frame, number
    def footer(self):

        # Tao thanh thong tin
        footer = np.full(
            (110, PANEL_WIDTH * 2 + SIDEBAR_WIDTH, 3),
            35,
            dtype=np.uint8
        )

        # Hien trang thai nuoc di
        cv2.putText(
            footer,
            "NUOC DI: " + self.status,
            (15, 22),
            FONT,
            0.52,
            (0, 220, 255),
            1,
            cv2.LINE_AA
        )

        # Hien nuoc di cuoi cung
        cv2.putText(
            footer,
            self.last_move,
            (15, 46),
            FONT,
            0.55,
            (220, 255, 220),
            1,
            cv2.LINE_AA
        )

        # Xac dinh noi dung luot danh
        if getattr(self, "game_over", False):

            turn_text = "VAN CO DA KET THUC"
            turn_color = (0, 0, 255)

        elif self.base is None:

            turn_text = "CHUA XAC NHAN BAN CO MOC"
            turn_color = (220, 220, 220)

        else:

            turn_text = (
                "LUOT QUAN "
                + TURN_NAMES[self.next_color]
                + " DANH"
            )

            # OpenCV dung he mau BGR
            turn_color = (
                (0, 0, 255)
                if self.next_color == "do"
                else (255, 255, 255)
            )

        # Hien luot danh
        cv2.putText(
            footer,
            turn_text,
            (15, 73),
            FONT,
            0.70,
            turn_color,
            2,
            cv2.LINE_AA
        )

        # Phim dieu khien
        cv2.putText(
            footer,
            "P: xem tam | C: xac nhan | R: reset | Q: thoat",
            (15, 99),
            FONT,
            0.48,
            (230, 230, 230),
            1,
            cv2.LINE_AA
        )

        # Hien thong bao toa do o vung duoi BAN CO AO, khong che ban co
        right_x = PANEL_WIDTH + 12
        cv2.line(footer, (PANEL_WIDTH, 4), (PANEL_WIDTH, 106),
                 (105, 105, 105), 1)
        lines = self.robot_notice_lines
        if lines:
            # Can deu cac dong thong bao de khong bi khuat
            top_y = 19
            bottom_y = 96
            step = min(19, (bottom_y - top_y) // max(1, len(lines) - 1))

            for i, line in enumerate(lines):
                cv2.putText(
                    footer,
                    line[:76],
                    (right_x, top_y + i * step),
                    FONT,
                    0.43,
                    (0, 220, 255) if i == 0 else (220, 255, 220),
                    1,
                    cv2.LINE_AA
                )

        else:
            cv2.putText(
                footer,
                "ROBOT: CHUA CO NUOC DI",
                (right_x, 28),
                FONT,
                0.53,
                (190, 190, 190),
                1,
                cv2.LINE_AA
            )

        return footer



# 14. NHAN KET QUA AI

def handle_results(
    virtual_frame,
    ai_status,
    has_confirmed_board,
    tracker
):

    while True:

        try:
            result = RESULT_QUEUE.get_nowait()

        except queue.Empty:
            break

        kind = result[0]
        # Giu ket qua thang thua sau khi ket thuc van
        if tracker.game_over and kind in ("OK", "REVIEW", "FAILED"):

            if tracker.has_both_generals(tracker.base):

                image = vb.create_virtual_board(
                    tracker.base,
                    set()
                )

                virtual_frame = cv2.cvtColor(
                    np.asarray(image),
                    cv2.COLOR_RGB2BGR
                )

                has_confirmed_board = True

            ai_status = "VAN CO DA KET THUC"

            continue
        # 14.0. NHAN DIEN NUOC DI TRONG MOT LUOT
        if (
            kind in ("OK", "REVIEW")
            and tracker.base is not None
            and tracker.preview is None
            and tracker.has_both_generals(tracker.base)
        ):

            number = result[1]

            try:

                # Phan tich CNN + ban co moc + luat co
                analysis = analyze_move(
                    tracker.base,
                    TOP3_PATH
                )

                status = analysis["status"]

                # Kiem tra sai luot voi nuoc di da xac dinh
                if status in ("VALID", "ILLEGAL"):

                    moving_piece = analysis.get("piece")

                    if moving_piece is not None:

                        moving_color = moving_piece.rsplit("_", 1)[-1]

                        if moving_color != tracker.next_color:

                            tracker.status = (
                                "SAI LUOT - PHAI DI QUAN "
                                + TURN_NAMES[tracker.next_color]
                            )

                            ai_status = (
                                "DI SAI LUOT - GIU BAN CO MOC"
                            )

                            print(
                                "CANH BAO: DI SAI LUOT",
                                "| Phai di:",
                                TURN_NAMES[tracker.next_color],
                                "| Phat hien:",
                                TURN_NAMES.get(
                                    moving_color,
                                    moving_color
                                ),
                                flush=True
                            )

                            status = "WRONG_TURN"

                print(
                    "CONTEXT:",
                    status,
                    analysis.get("reason", ""),
                    flush=True
                )

                # 14.0A. NUOC DI HOP LE
                if status == "VALID":

                    source = analysis["source"]
                    destination = analysis["destination"]

                    confirmed = tracker.accept(
                        number,
                        analysis["board"],
                        set(),
                        "AUTO_CONTEXT",
                        trusted_capture_positions={
                            source,
                            destination
                        }
                    )

                    
                    if confirmed:

                        # Xoa ung vien an quan dang cho
                        tracker.clear_capture_candidate()

                        # Giu thong bao chieu Tuong neu co
                        ai_status = (
                            f"DA GHI NUOC DI - LUOT {number}"
                        )

                        print(
                            "NUOC DI HOP LE:",
                            analysis["piece"],
                            source,
                            "->",
                            destination,
                            flush=True
                        )

                # 14.0B. NUOC DI SAI LUAT
                elif status == "ILLEGAL":

                    tracker.status = (
                        "CANH BAO: NUOC DI SAI LUAT"
                    )

                    tracker.last_move = (
                        str(analysis["reason"])
                    )

                    ai_status = (
                        "NUOC DI SAI LUAT - GIU BAN CO MOC"
                    )

                    print(
                        "\nCANH BAO: NUOC DI SAI LUAT",
                        flush=True
                    )

                    print(
                        "Quan:",
                        analysis["piece"],
                        flush=True
                    )

                    print(
                        "Tu:",
                        analysis["source"],
                        "Den:",
                        analysis["destination"],
                        flush=True
                    )

                    print(
                        "Ly do:",
                        analysis["reason"],
                        flush=True
                    )

                    print(
                        "KHONG CAP NHAT BAN CO",
                        flush=True
                    )

                # 14.0C. CHUA XAC MINH DUOC NUOC DI
                elif status == "WRONG_TURN":

                    print(
                        "GIU BAN CO MOC - KHONG DOI LUOT",
                        flush=True
                    )

                # 14.0D. CHUA XAC MINH DUOC NUOC DI
                else:

                    tracker.status = (
                        "DA CO BAN CO MOC - CHUA XAC MINH "
                        "NUOC DI MOI"
                    )

                    ai_status = (
                        "GIU BAN CO DA XAC NHAN"
                    )

                    print(
                        "GIU BAN CO MOC:",
                        analysis.get("reason", ""),
                        flush=True
                    )

            except (
                OSError,
                ValueError,
                KeyError,
                TypeError
            ) as error:

                tracker.status = (
                    "DA CO BAN CO MOC - LOI PHAN TICH CNN"
                )

                ai_status = (
                    "GIU BAN CO MOC"
                )

                # In chi tiet file va dong code gay loi

                print(
                    "LOI CONTEXT:",
                    repr(error),
                    flush=True
                )

                traceback.print_exc()

            # Luon ve tu ban co da xac nhan
            image = vb.create_virtual_board(
                tracker.base,
                set()
            )

            # Chuyen anh PIL sang OpenCV BGR
            virtual_frame = cv2.cvtColor(
                np.asarray(image),
                cv2.COLOR_RGB2BGR
            )

            # Dong bo ban co ao va du lieu xem tam
            tracker.latest = (
                number,
                virtual_frame,
                tracker.base,
                set()
            )

            # Bao da co ban co moc hop le
            has_confirmed_board = True


            # Dem quan con tren ban va quan da thieu
            remaining, captured = count_pieces(
                tracker.base
            )

            total_remaining = sum(
                remaining.values()
            )

            total_captured = sum(
                captured.values()
            )

            print(
                "THONG KE BAN CO:",
                f"Con {total_remaining} quan",
                f"| Thieu {total_captured} quan",
                flush=True
            )

            # Da co moc thi khong xu ly REVIEW cu nua
            continue

        # 14.1. Tien do
        if kind == "PROGRESS":
            ai_status = result[1]

        # 14.2. Ban co duoc xac nhan
        elif kind == "OK":

            (
                _,
                number,
                new_frame,
                pieces,
                unsure,
                seconds,
                changed,
                move_board,
                move_unsure
            ) = result

            # Kiem tra nuoc di truoc khi hien thi
            generals_ok = tracker.has_both_generals(
                move_board
            )

            accepted_move = False

            # 2. Chi xu ly neu ban co du hai Tuong
            if generals_ok:

                accepted_move = tracker.observe(
                    number,
                    new_frame,
                    move_board,
                    move_unsure,
                    True
                )

            else:

                tracker.clear_capture_candidate()

                tracker.status = (
                    "THIEU TUONG - GIU BAN CO MOC"
                )

                print(
                    "CANH BAO: BAN CO MOI "
                    "THIEU TUONG DEN HOAC TUONG DO",
                    flush=True
                )

            # 3. Neu nuoc di duoc xac nhan
            if (
                accepted_move
                and tracker.has_both_generals(tracker.base)
            ):

                image = vb.create_virtual_board(
                    tracker.base,
                    set()
                )

                virtual_frame = cv2.cvtColor(
                    np.asarray(image),
                    cv2.COLOR_RGB2BGR
                )

                has_confirmed_board = True

                ai_status = (
                    f"DA XAC NHAN - LUOT {number}"
                )

            else:

                # 4. Da co moc thi giu ban co da xac nhan
                if tracker.has_both_generals(tracker.base):

                    image = vb.create_virtual_board(
                        tracker.base,
                        set()
                    )

                    virtual_frame = cv2.cvtColor(
                        np.asarray(image),
                        cv2.COLOR_RGB2BGR
                    )

                    has_confirmed_board = True
                    ai_status = "GIU BAN CO DA XAC NHAN"

                # 5. Chua co moc thi hien ket qua CNN de xem tam
                elif (
                    new_frame is not None
                    and tracker.has_both_generals(move_board)
                ):

                    virtual_frame = new_frame

                    tracker.latest = (
                        number,
                        new_frame,
                        tuple(tuple(row) for row in move_board),
                        set(move_unsure)
                    )

                    has_confirmed_board = False

                    ai_status = (
                        f"CHUA XAC NHAN - LUOT {number}"
                    )

                    tracker.status = (
                        "CHUA CO MOC - NHAN P ROI C"
                    )

                    print(
                        "DA HIEN BAN CO TAM - NHAN P ROI C",
                        flush=True
                    )

                # 6. Khong co du lieu ban co hop le
                else:

                    virtual_frame = create_waiting_frame()

                    has_confirmed_board = False

                    ai_status = (
                        "CHO BAN CO CO DU HAI TUONG"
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

        # 14.3. Ban co chua duoc xac nhan
        elif kind == "REVIEW":

            (
                _,
                number,
                preview_frame,
                pieces,
                unsure,
                seconds,
                reason,
                move_board,
                move_unsure
            ) = result

            # Luu ban co tam de nguoi dung xem bang P
            if (
                tracker.base is None
                and tracker.preview is None
                and preview_frame is not None
                and tracker.has_both_generals(move_board)
            ):
                tracker.latest = (
                    number,
                    preview_frame,
                    tuple(tuple(row) for row in move_board),
                    set(move_unsure)
                )

                tracker.status = (
                    "CHUA CO MOC - NHAN P ROI C"
                )

            # Xac minh ngu canh neu can
            can_accept_move = False
            if (
                tracker.base is not None
                and move_board is not None
                and tracker.has_both_generals(move_board)
                and "sua nhan duoi" in reason.lower()
            ):

                # Tim cac o thay doi so voi ban co moc
                differences = [
                    (r, c)
                    for r in range(10)
                    for c in range(9)
                    if tracker.base[r][c] != move_board[r][c]
                ]

                # Chi phan tich khi co dung 2 o thay doi
                if len(differences) == 2:

                    try:
                        # Phat hien nuoc di ung vien
                        candidate = detect_move(
                            tracker.base,
                            move_board,
                            set(),
                            set()
                        )

                        if candidate["status"] in ("MOVE", "CAPTURE"):

                            source = candidate["from"]
                            destination = candidate["to"]

                            # Kiem tra hai o nguon va dich
                            reliable_positions = (
                                source not in move_unsure
                                and destination not in move_unsure
                            )

                            # Doc CNN goc
                            raw_board, raw_unsure = read_move_csv(
                                CSV_PATH
                            )

                            # Lay xac suat CNN goc
                            with CSV_PATH.open(
                                "r",
                                newline="",
                                encoding="utf-8-sig"
                            ) as file:

                                raw_confidence = {
                                    (
                                        int(item["row"]),
                                        int(item["col"])
                                    ): float(item["confidence"])
                                    for item in csv.DictReader(file)
                                }

                            # Xac minh CNN o nguon va dich
                            cnn_confirmed = (
                                raw_board[source[0]][source[1]]
                                == move_board[source[0]][source[1]]
                                and raw_board[destination[0]][destination[1]]
                                == move_board[destination[0]][destination[1]]
                                and source not in raw_unsure
                                and destination not in raw_unsure
                                and raw_confidence.get(source, 0) >= 0.70
                                and raw_confidence.get(destination, 0) >= 0.70
                            )

                            if reliable_positions and cnn_confirmed:

                                # Kiem tra luat di quan
                                move_check = check_piece_move(
                                    tracker.base,
                                    source,
                                    destination
                                )

                                if not move_check["valid"]:

                                    tracker.status = (
                                        "CANH BAO: NUOC DI SAI LUAT"
                                    )

                                    ai_status = (
                                        "NUOC DI SAI LUAT - GIU BAN CO MOC"
                                    )

                                    print(
                                        "CANH BAO: NUOC DI SAI LUAT",
                                        candidate["piece"],
                                        source,
                                        "->",
                                        destination,
                                        "| Ly do:",
                                        move_check["reason"],
                                        flush=True
                                    )

                                    continue

                                # Kiem tra chieu Tuong
                                check_result = validate_move_with_check(
                                    tracker.base,
                                    move_board,
                                    source,
                                    destination
                                )

                                if not check_result["valid"]:

                                    tracker.status = (
                                        "SAI LUAT - CHUA GIAI CHIEU"
                                    )

                                    ai_status = (
                                        "NUOC DI SAI LUAT - GIU BAN CO MOC"
                                    )

                                    print(
                                        "CANH BAO:",
                                        check_result["reason"],
                                        flush=True
                                    )

                                    continue

                                # Xac nhan nuoc di hop le
                                confirmed = tracker.accept(
                                    number,
                                    move_board,
                                    set(),
                                    "AUTO_REVIEW_CONTEXT",
                                    trusted_capture_positions={
                                        source,
                                        destination
                                    }
                                )

                                if confirmed:

                                    image = vb.create_virtual_board(
                                        tracker.base,
                                        set()
                                    )

                                    virtual_frame = cv2.cvtColor(
                                        np.asarray(image),
                                        cv2.COLOR_RGB2BGR
                                    )

                                    has_confirmed_board = True

                                    tracker.latest = (
                                        number,
                                        virtual_frame,
                                        tracker.base,
                                        set()
                                    )

                                    ai_status = (
                                        f"DA XAC NHAN NUOC DI - LUOT {number}"
                                    )

                                    print(
                                        "XAC NHAN TU BAN CO MOC:",
                                        candidate["piece"],
                                        source,
                                        "->",
                                        destination,
                                        flush=True
                                    )

                                    continue

                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        TypeError
                    ) as error:

                        print(
                            "LOI KIEM TRA NUOC DI TU BAN CO MOC:",
                            error,
                            flush=True
                        )
            if (
                tracker.base is not None
                and move_board is not None
                and preview_frame is not None
                and 1 <= len(move_unsure) <= 4
                and (
                    "sua nhan duoi" in reason
                    or "du phong" in reason.lower()
                )
                and "Qua nhieu UNSURE" not in reason
            ):

                try:
                    # Lay cac o trong du phong
                    fallback_positions = set()

                    if OPTIMIZED_PATH.is_file():
                        with OPTIMIZED_PATH.open(
                            "r",
                            newline="",
                            encoding="utf-8-sig"
                        ) as file:

                            for item in csv.DictReader(file):
                                if (
                                    item.get("reason")
                                    == "DUNG_PHUONG_AN_TRONG_DU_PHONG"
                                ):
                                    fallback_positions.add(
                                        (
                                            int(item["row"]),
                                            int(item["col"])
                                        )
                                    )

                    # Xac minh dua tren ban co moc
                    recovered = recover_board(
                        tracker.base,
                        move_board,
                        move_unsure,
                        TOP3_PATH,
                        max_unsure=4,
                        fallback_positions=fallback_positions
                    )
                    if recovered is not None:

                        (
                            verified_board,
                            verified_positions,
                            mode
                        ) = recovered

                        # Tat ca o UNSURE da duoc
                        # xac minh bang ngu canh
                        verified_unsure = set()

                        # Chi chap nhan sau khi
                        # da kiem tra luat va so quan
                        accepted = tracker.accept(
                            number,
                            verified_board,
                            verified_unsure,
                            "AUTO_CONTEXT"
                        )

                        if accepted:

                            tracker.latest = (
                                number,
                                preview_frame,
                                verified_board,
                                verified_unsure
                            )

                            # Tao lai ban co ao
                            image = vb.create_virtual_board(
                                verified_board,
                                verified_unsure
                            )

                            virtual_frame = cv2.cvtColor(
                                np.asarray(image),
                                cv2.COLOR_RGB2BGR
                            )

                            can_accept_move = True
                            has_confirmed_board = True

                            print(
                                "XAC NHAN THEO NGO CANH:",
                                mode,
                                "| UNSURE:",
                                len(verified_positions),
                                flush=True
                            )

                except (
                    OSError,
                    ValueError,
                    KeyError
                ) as error:

                    print(
                        "CHUA XAC NHAN DUOC NGO CANH:",
                        error,
                        flush=True
                    )

            # thi giu nguyen REVIEW
            if not can_accept_move:

                # Thu xac minh nuoc an quan co UNSURE
                confirmed_capture = tracker.observe(
                    number,
                    preview_frame,
                    move_board,
                    move_unsure,
                    False
                )

                # Neu nuoc an quan da duoc xac nhan
                if confirmed_capture:

                    # Ve lai ban co da duoc xac nhan
                    image = vb.create_virtual_board(
                        tracker.base,
                        set()
                    )

                    virtual_frame = cv2.cvtColor(
                        np.asarray(image),
                        cv2.COLOR_RGB2BGR
                    )

                    has_confirmed_board = True
                    can_accept_move = True
            # hien ban co tam de nguoi dung kiem tra.
            # giu nguyen ban co do.
            if can_accept_move:

                ai_status = (
                    f"DA XAC NHAN THEO NGO CANH - LUOT {number}"
                )

            # Chua co ban co moc
            elif (
                not has_confirmed_board
                and preview_frame is not None
            ):

                # Kiem tra bat buoc du hai Tuong
                if tracker.has_both_generals(move_board):

                    # Chi hien ban co tam co du hai Tuong
                    virtual_frame = preview_frame

                    ai_status = (
                        f"CHUA XAC NHAN - LUOT {number}"
                    )

                else:

                    # Khong hien ban co thieu Tuong
                    virtual_frame = create_waiting_frame()

                    ai_status = (
                        "THIEU TUONG - CHO BAN CO HOP LE"
                    )

            # Da co ban co moc hop le
            elif has_confirmed_board:

                # Giu ban co ao da xac nhan
                ai_status = (
                    "GIU BAN CO DA XAC NHAN"
                )

            # Chua co du lieu ban co
            else:

                virtual_frame = create_waiting_frame()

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

            if can_accept_move:
                print(
                    "DA XAC NHAN BANG NGU CANH",
                    flush=True
                )

            elif has_confirmed_board:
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

        # 14.4. Loi chuong trinh
        elif kind == "FAILED":

            (
                _,
                number,
                error,
                seconds
            ) = result

            # Loi CNN khong lam mat ban co moc
            if tracker.base is not None:

                tracker.status = (
                    "DA CO MOC - LOI NHAN DIEN CNN"
                )

                ai_status = (
                    "AI FAILED - GIU BAN CO DA XAC NHAN"
                )

                has_confirmed_board = True

            else:

                tracker.status = (
                    "LOI CNN - CHUA CO BAN CO MOC"
                )

                ai_status = (
                    "AI FAILED - CHUA CO BAN CO MOC"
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


# 15. CHUONG TRINH CHINH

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
        "P: xem tam | C: xac nhan | R: reset moc | Q/ESC: thoat\n",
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

        # 15.1. Nap ArUco
        marker_corners = geo.load_config()
        detector = geo.create_detector()

        # 15.2. Nap CNN mot lan
        print(
            "DANG NAP RESNET18 VAO RAM...",
            flush=True
        )

        predictor = BoardPredictor()

        print(
            "RESNET18 SAN SANG!",
            flush=True
        )

        # 15.3. Mo giao dien
        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            PANEL_WIDTH * 2 + SIDEBAR_WIDTH,
            PANEL_HEIGHT + HEADER_HEIGHT + 110
        )

        # 15.4. Trang thai ban dau
        virtual_frame = create_waiting_frame()

        has_confirmed_board = False
        tracker = MoveTracker()
        print("LICH SU NUOC DI:", tracker.history, flush=True)

        detected = {}
        H = None

        marker_status = "DANG TIM MARKER"
        ai_status = "CHUA NHAN DIEN"

        last_scan_end = 0.0
        scan_number = 0
        frame_count = 0

        # 15.5. Vong lap camera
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

            # 15.6. Phat hien marker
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

            # 15.7. Nhan ket qua tu worker
            (
                virtual_frame,
                ai_status,
                has_confirmed_board
            ) = handle_results(
                virtual_frame,
                ai_status,
                has_confirmed_board,
                tracker
            )

            # 15.8. Kiem tra worker
            if (
                worker is not None
                and not worker.is_alive()
            ):

                worker.join()
                worker = None

                last_scan_end = (
                    time.monotonic()
                )

            # 15.9. Bat dau nhan dien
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

            # 15.10. Ve luoi camera
            camera_view = geo.annotate_camera(
                frame,
                detected,
                H
            )

            # 15.11. Tao hai khung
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

            if tracker.preview is not None:
                preview_number, preview_frame, _, _ = tracker.preview
                right = make_panel(
                    preview_frame, f"XEM TAM - LUOT {preview_number} - C DE XAC NHAN"
                )
            else:
                right = make_panel(
                    virtual_frame, "BAN CO AO - " + display_status
                )

            # 15.12. Ghep giao dien
            sidebar = create_move_sidebar(
                tracker,
                PANEL_HEIGHT,
                HEADER_HEIGHT
            )

            combined_top = np.hstack(
                (left, right, sidebar)
            )

            combined = np.vstack(
                (combined_top, tracker.footer())
            )
            cv2.imshow(
                WINDOW_NAME,
                combined
            )

            # 15.13. Phim thoat
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("p"), ord("P")):
                tracker.toggle_preview()
            elif key in (ord("c"), ord("C")):
                confirmed = tracker.confirm_preview()
                if confirmed is not None:
                    virtual_frame, number = confirmed
                    has_confirmed_board = True
                    ai_status = f"XAC NHAN TAY - LUOT {number}"
            elif key in (ord("r"), ord("R")):

                # Xoa ban co moc
                tracker.reset()

                # Xoa hinh ban co cu
                virtual_frame = create_waiting_frame()

                # Cho xac nhan moc moi
                has_confirmed_board = False

                ai_status = "CHO BAN CO MOC MOI"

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


# 16. CHAY CHUONG TRINH

if __name__ == "__main__":
    main()
