
# 1. THU VIEN

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


# 2. CAU HINH BAN CO

ROWS = 10
COLS = 9
EMPTY = "trong"

MAX_PIECES = {
    "tuong": 1,
    "si": 2,
    "tuong_voi": 2,
    "ma": 2,
    "xe": 2,
    "phao": 2,
    "tot": 5,
}

PIECE_NAMES = {
    "tuong": "Tuong",
    "si": "Si",
    "tuong_voi": "Tuong voi",
    "ma": "Ma",
    "xe": "Xe",
    "phao": "Phao",
    "tot": "Tot",
}

COLORS = {
    "do": "DO",
    "den": "DEN",
}

VALID_LABELS = {EMPTY}

for piece in MAX_PIECES:
    for color in COLORS:
        VALID_LABELS.add(f"{piece}_{color}")


# 3. CAC VI TRI HOP LE

BLACK_PALACE = {
    (row, col)
    for row in range(0, 3)
    for col in range(3, 6)
}

RED_PALACE = {
    (row, col)
    for row in range(7, 10)
    for col in range(3, 6)
}

BLACK_ADVISOR = {
    (0, 3), (0, 5),
    (1, 4),
    (2, 3), (2, 5),
}

RED_ADVISOR = {
    (7, 3), (7, 5),
    (8, 4),
    (9, 3), (9, 5),
}

BLACK_ELEPHANT = {
    (0, 2), (0, 6),
    (2, 0), (2, 4), (2, 8),
    (4, 2), (4, 6),
}

RED_ELEPHANT = {
    (5, 2), (5, 6),
    (7, 0), (7, 4), (7, 8),
    (9, 2), (9, 6),
}

POSITION_RULES = {
    "tuong_den": BLACK_PALACE,
    "tuong_do": RED_PALACE,
    "si_den": BLACK_ADVISOR,
    "si_do": RED_ADVISOR,
    "tuong_voi_den": BLACK_ELEPHANT,
    "tuong_voi_do": RED_ELEPHANT,
}


# 4. HAM KIEM TRA VI TRI TOT

def is_valid_pawn_position(row, col, color):
    if color == "den":
        if row < 3:
            return False

        if row <= 4 and col not in (0, 2, 4, 6, 8):
            return False

    elif color == "do":
        if row > 6:
            return False

        if row >= 5 and col not in (0, 2, 4, 6, 8):
            return False

    return True


# 5. DOC FILE CSV

def read_board_csv(csv_path):
    cells = {}
    errors = []

    if not csv_path.exists():
        raise FileNotFoundError(f"Khong tim thay file: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {"row", "col", "label"}

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                "CSV phai co cac cot: row, col, label"
            )

        for line_number, item in enumerate(reader, start=2):
            try:
                row = int(item["row"])
                col = int(item["col"])
            except (ValueError, TypeError):
                errors.append(
                    f"Dong CSV {line_number}: row/col khong hop le"
                )
                continue

            if not (0 <= row < ROWS and 0 <= col < COLS):
                errors.append(
                    f"Dong CSV {line_number}: vi tri ({row}, {col}) "
                    "nam ngoai ban co"
                )
                continue

            position = (row, col)

            if position in cells:
                errors.append(
                    f"Vi tri r{row:02d}_c{col:02d} bi lap trong CSV"
                )
                continue

            label = (item.get("label") or "").strip().lower()
            status = (item.get("status") or "OK").strip().upper()

            try:
                confidence = float(item.get("confidence") or 0.0)
            except (ValueError, TypeError):
                confidence = 0.0

            cells[position] = {
                "label": label,
                "status": status,
                "confidence": confidence,
            }

    missing = [
        (r, c)
        for r in range(ROWS)
        for c in range(COLS)
        if (r, c) not in cells
    ]

    if missing:
        errors.append(
            f"Thieu {len(missing)} vi tri trong ma tran 10 x 9"
        )

    return cells, errors


# 6. KIEM TRA SO LUONG VA VI TRI

def check_board(cells, strict_pawns=False):
    errors = []
    warnings = []

    counts = Counter()
    positions_by_label = defaultdict(list)

    for (row, col), item in sorted(cells.items()):
        label = item["label"]
        status = item["status"]
        confidence = item["confidence"]

        position_name = f"r{row:02d}_c{col:02d}"

        if label not in VALID_LABELS:
            errors.append(
                f"{position_name}: nhan khong hop le '{label}'"
            )
            continue

        if status == "UNSURE":
            warnings.append(
                f"{position_name}: UNSURE | {label} | "
                f"{confidence * 100:.1f}%"
            )

        if label == EMPTY:
            continue

        counts[label] += 1
        positions_by_label[label].append(position_name)

        if label in POSITION_RULES:
            allowed = POSITION_RULES[label]

            if (row, col) not in allowed:
                errors.append(
                    f"{position_name}: {label} "
                    "nam ngoai vi tri duoc phep"
                )

        if strict_pawns and label.startswith("tot_"):
            color = label.split("_")[-1]

            if not is_valid_pawn_position(row, col, color):
                errors.append(
                    f"{position_name}: {label} "
                    "nam tai vi tri Tot khong the di den"
                )

    for color in COLORS:
        total_color = 0

        for piece, max_count in MAX_PIECES.items():
            label = f"{piece}_{color}"
            count = counts[label]
            total_color += count

            if count > max_count:
                errors.append(
                    f"{COLORS[color]}: {PIECE_NAMES[piece]} "
                    f"co {count} quan, toi da {max_count}. "
                    f"Vi tri: {', '.join(positions_by_label[label])}"
                )

        if total_color > 16:
            errors.append(
                f"{COLORS[color]} co {total_color} quan, "
                "vuot qua 16 quan"
            )

    total_pieces = sum(counts.values())

    if total_pieces > 32:
        errors.append(
            f"Tong co {total_pieces} quan, vuot qua 32 quan"
        )

    return errors, warnings, counts, total_pieces


# 7. IN BAO CAO

def print_report(csv_path, file_errors, rule_errors,
                 warnings, counts, total_pieces):

    print("=" * 55)
    print("KIEM TRA LUAT CO TUONG")
    print("=" * 55)
    print(f"File: {csv_path}")
    print(f"Tong so quan AI du doan: {total_pieces}")

    print("\nSO LUONG TUNG LOAI QUAN")
    print("-" * 55)

    for color in COLORS:
        print(f"\nBEN {COLORS[color]}")

        for piece, limit in MAX_PIECES.items():
            label = f"{piece}_{color}"

            print(
                f"  {label:18s}: "
                f"{counts[label]}/{limit}"
            )

    print("\nCAC VI TRI CHUA CHAC CHAN")
    print("-" * 55)

    if warnings:
        for message in warnings:
            print(f"[UNSURE] {message}")
    else:
        print("Khong co vi tri UNSURE")

    all_errors = file_errors + rule_errors

    print("\nCAC VI PHAM LUAT")
    print("-" * 55)

    if all_errors:
        for index, message in enumerate(all_errors, start=1):
            print(f"[{index}] {message}")
    else:
        print("Khong phat hien vi pham")

    print("\nKET LUAN")
    print("-" * 55)

    if all_errors:
        print("CAN KIEM TRA LAI KET QUA AI")
        print(f"So vi pham: {len(all_errors)}")
    elif warnings:
        print("KHONG PHAT HIEN VI PHAM, NHUNG CON UNSURE")
    else:
        print("VUOT QUA KIEM TRA LUAT CO BAN")

    print("=" * 55)


# 8. CHUONG TRINH CHINH

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--board",
        type=int,
        default=9000,
        help="Ma so ban co"
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Duong dan CSV neu muon chi dinh truc tiep"
    )

    parser.add_argument(
        "--strict-pawns",
        action="store_true",
        help="Kiem tra them cac vi tri Tot co the di den"
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]

    if args.csv:
        csv_path = Path(args.csv)
    else:
        csv_path = (
            project_root
            / "runs"
            / "predictions"
            / f"board_v{args.board}.csv"
        )

    try:
        cells, file_errors = read_board_csv(csv_path)

        rule_errors, warnings, counts, total_pieces = check_board(
            cells,
            strict_pawns=args.strict_pawns
        )

        print_report(
            csv_path,
            file_errors,
            rule_errors,
            warnings,
            counts,
            total_pieces
        )

    except (FileNotFoundError, ValueError) as error:
        print(f"LOI: {error}")


if __name__ == "__main__":
    main()
