
# 1. IMPORT THU VIEN

import csv
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from uuid import uuid4
from pathlib import Path
import virtual_board as vb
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
from check_tuong import validate_move_with_check
from context_validator import recover_board
from predict_board_optimized import BoardPredictor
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
                preview_frame, _, _ = (
                    render_virtual_board(path)
                )
                if path == CHECKED_PATH:
                    move_board, move_unsure = read_move_csv(path)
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
    def __init__(self):
        self.base = None
        self.base_unsure = set()
        self.pending = None
        self.pending_unsure = set()
        self.streak = 0
        self.latest = None
        self.preview = None
        self.checked_color = None
        self.status = "CHO BAN CO MOC"
        self.last_move = "Chua co nuoc di"
        self.count = 0
        self.last_event = None
        self.last_event_at = None        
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
    def clear_pending(self):
        self.pending = None
        self.pending_unsure = set()
        self.streak = 0

    def reset(self):
        self.base = None
        self.base_unsure = set()
        self.preview = None
        self.latest = None
        self.last_event = None
        self.last_event_at = None
        self.checked_color = None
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
            if not accepted:
                self.status = "CHUA CO MOC - NHAN P ROI C"

                print(
                    "MOVE DEBUG: CHUA CO BAN CO MOC",
                    flush=True
                )
                print(
                    "NHAN P DE XEM TAM, C DE XAC NHAN "
                    "NEU BAN CO DUNG",
                    flush=True
                )
                return

            # Tao ban co moc khi AI du tin cay
            self.accept(number, board, unsure, "AUTO")
            return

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

        if not accepted:
            self.status = "BAN CO CHUA DU TIN CAY"
            print(
                "MOVE DEBUG: LUOT BI REVIEW - CHUA GHI LICH SU",
                flush=True
            )
            return

        # Xu ly ngay, khong cho 2/2
        self.accept(number, board, unsure, "AUTO")

    def accept(self, number, board, unsure, mode):
        if self.base is None:
            self.base = board
            self.base_unsure = set(unsure)
            self.status = "DA LUU BAN CO MOC - " + mode
            print(self.status, flush=True)
            return True
        print(
            "DANG KIEM TRA NUOC DI VOI BAN CO MOC",
            flush=True
        )
        result = detect_move(self.base, board, self.base_unsure, unsure)
        kind = result["status"]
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
            print("MOVE TRACKER:", kind, result["reason"], flush=True)
            return False
        # 13.1. KIEM TRA LUAT DI CHUYEN CUA QUAN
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
        entry = dict(result)
        entry["check"] = check_result["check"]
        entry["checked_color"] = check_result["checked_color"]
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
        self.count += 1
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
        self.checked_color = check_result["checked_color"]

        if self.checked_color is not None:
            self.status = (
                "CHIEU TUONG " +
                self.checked_color.upper()
            )
        else:
            self.status = "DA GHI NUOC DI - " + mode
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
        if self.preview is None:
            self.status = "NHAN P ROI KIEM TRA BAN CO TRUOC"
            return None
        number, frame, board, _ = self.preview
        # C nghia la nguoi dung da doi chieu tat ca 90 o trong anh tam.
        if not self.accept(number, board, set(), "MANUAL"):
            return None
        self.preview = None
        self.clear_pending()
        return frame, number

    def footer(self):
        footer = np.full(
            (88, PANEL_WIDTH * 2 + SIDEBAR_WIDTH, 3),
            35,
            dtype=np.uint8
        )
        cv2.putText(footer, "NUOC DI: " + self.status, (15, 22), FONT,
                    0.52, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(footer, self.last_move, (15, 46), FONT,
                    0.55, (220, 255, 220), 1, cv2.LINE_AA)
        cv2.putText(footer, "P: xem tam | C: xac nhan anh tam | R: reset moc | Q: thoat",
                    (15, 72), FONT, 0.50, (230, 230, 230), 1, cv2.LINE_AA)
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

            tracker.observe(number, new_frame, move_board, move_unsure, True)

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
            # XAC MINH NGU CANH KHI CO DUOI 5 O UNSURE
            can_accept_move = False

            if (
                tracker.base is not None
                and move_board is not None
                and preview_frame is not None
                and 1 <= len(move_unsure) < 5
                and "sua nhan duoi" in reason
                and "du phong" not in reason.lower()
                and "Qua nhieu UNSURE" not in reason
            ):

                try:
                    # Kiem tra ban co truoc, Top 3,
                    # so quan con lai va luat co
                    recovered = recover_board(
                        tracker.base,
                        move_board,
                        move_unsure,
                        TOP3_PATH,
                        max_unsure=4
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

            # Neu chua xac minh duoc
            # thi giu nguyen REVIEW
            if not can_accept_move:

                tracker.observe(
                    number,
                    preview_frame,
                    move_board,
                    move_unsure,
                    False
                )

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

            tracker.observe(number, None, None, set(), False)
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
            PANEL_HEIGHT + HEADER_HEIGHT + 88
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
                tracker.reset()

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
