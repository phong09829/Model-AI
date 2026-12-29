
# 1. IMPORT THU VIEN

import csv
from collections import Counter
from pathlib import Path

from move_rules import check_piece_move
from check_tuong import validate_move_with_check


# 2. CAU HINH

EMPTY = "trong"
ROWS = 10
COLS = 9

# Nguong nhan dien tai hai o nguon va dich
MIN_CONFIDENCE = 0.70

# Nguong canh bao nuoc di sai luat
MIN_ILLEGAL_CONFIDENCE = 0.80

# Xac suat nhan moi phai manh hon nhan cu
MIN_MARGIN = 2.0

# So quan toi da cua moi ben
INITIAL_COUNTS = {
    f"{piece}_{color}": number
    for color in ("do", "den")
    for piece, number in (
        ("tuong", 1),
        ("si", 2),
        ("tuong_voi", 2),
        ("xe", 2),
        ("ma", 2),
        ("phao", 2),
        ("tot", 5),
    )
}


# 3. KIEM TRA BAN CO

def validate_board(board):

    # Kiem tra so hang
    if board is None or len(board) != ROWS:
        raise ValueError("Ban co phai co 10 hang")

    # Kiem tra so cot va nhan quan
    for r, row in enumerate(board):

        if len(row) != COLS:
            raise ValueError(
                f"Hang {r} khong du 9 cot"
            )

        for c, piece in enumerate(row):

            if piece != EMPTY and piece not in INITIAL_COUNTS:
                raise ValueError(
                    f"Nhan quan sai tai ({r}, {c}): {piece}"
                )

    return True


# 4. DEM QUAN CON LAI VA QUAN DA THIEU

def count_pieces(board):

    # Kiem tra tinh hop le cua ban co
    validate_board(board)

    remaining = Counter(
        piece
        for row in board
        for piece in row
        if piece != EMPTY
    )

    # Kiem tra gioi han so luong tung quan
    for piece, number in remaining.items():

        maximum = INITIAL_COUNTS[piece]

        if number > maximum:
            raise ValueError(
                f"Qua so luong {piece}: {number}/{maximum}"
            )

    # Kiem tra tong so quan
    if sum(remaining.values()) > 32:
        raise ValueError("Ban co co qua 32 quan")

    # Dem quan da thieu so voi bo 32 quan
    captured = {
        piece: INITIAL_COUNTS[piece] - remaining[piece]
        for piece in INITIAL_COUNTS
    }

    return remaining, captured


# 5. DOC DU LIEU CNN TOP 3

def read_top3(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Khong tim thay Top3: {path}"
        )

    result = {}

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        # Kiem tra ten cot trong CSV
        required = {"row", "col"} | {
            f"top{k}_{field}"
            for k in (1, 2, 3)
            for field in ("label", "prob")
        }

        if not required.issubset(reader.fieldnames or []):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(
                f"Top3 thieu cot: {sorted(missing)}"
            )

        # Doc tung vi tri
        for item in reader:

            position = (
                int(item["row"]),
                int(item["col"])
            )

            r, c = position

            if not (0 <= r < ROWS and 0 <= c < COLS):
                raise ValueError(
                    f"Toa do sai: {position}"
                )

            if position in result:
                raise ValueError(
                    f"Trung toa do: {position}"
                )

            probabilities = {}

            # Doc xac suat cua ba nhan
            for k in (1, 2, 3):

                label = item[
                    f"top{k}_label"
                ].strip().lower()

                probability = float(
                    item[f"top{k}_prob"]
                )

                if not label:
                    raise ValueError(
                        f"Nhan rong tai {position}"
                    )

                if label != EMPTY and label not in INITIAL_COUNTS:
                    raise ValueError(
                        f"Nhan CNN sai: {label}"
                    )

                if not 0 <= probability <= 1:
                    raise ValueError(
                        f"Xac suat sai tai {position}"
                    )

                probabilities[label] = max(
                    probabilities.get(label, 0.0),
                    probability
                )

            top_label = item[
                "top1_label"
            ].strip().lower()

            result[position] = (
                top_label,
                probabilities
            )

    # Bat buoc phai doc du 90 o
    if len(result) != 90:
        raise ValueError(
            f"Top3 chi co {len(result)}/90 o"
        )

    return result


# 6. TAO TRANG THAI CHUA XAC MINH

def uncertain(reason):

    return {
        "status": "UNCERTAIN",
        "reason": reason
    }


# 7. PHAN TICH NUOC DI TU BAN CO MOC

def analyze_move(base, top3_path):

    # Kiem tra ban co moc va file CNN
    if base is None:
        return uncertain("Chua co ban co moc")

    if not Path(top3_path).is_file():
        return uncertain("Chua co file CNN Top3")

    validate_board(base)

    before = tuple(
        tuple(row)
        for row in base
    )

    # Dem quan con va quan da thieu
    remaining, captured = count_pieces(before)

    if (
        remaining["tuong_do"] != 1
        or remaining["tuong_den"] != 1
    ):
        return uncertain(
            "Ban co moc thieu Tuong"
        )

    # Doc xac suat CNN tai 90 vi tri
    observed = read_top3(top3_path)

    sources = []

    # 8. TIM CAC O NGUON

    for r in range(ROWS):
        for c in range(COLS):

            old_piece = before[r][c]

            if old_piece == EMPTY:
                continue

            # Khong tu dong di chuyen Tuong
            if old_piece in ("tuong_do", "tuong_den"):
                continue

            top_label, probs = observed[(r, c)]

            p_empty = probs.get(EMPTY, 0.0)
            p_old = probs.get(old_piece, 0.0)

            # CNN xac nhan quan da roi vi tri
            if (
                top_label == EMPTY
                and p_empty >= MIN_CONFIDENCE
                and p_empty >= MIN_MARGIN * p_old
            ):
                sources.append(
                    ((r, c), old_piece, p_empty)
                )

    candidates = []

    # 9. TIM CAC O DICH

    for source, piece, p_source in sources:

        for r in range(ROWS):
            for c in range(COLS):

                destination = (r, c)

                if destination == source:
                    continue

                old_target = before[r][c]

                moving_color = piece.rsplit("_", 1)[-1]

                same_color = (
                    old_target != EMPTY
                    and old_target.rsplit("_", 1)[-1] == moving_color
                )

                # Khong tu dong an quan Tuong
                if old_target in ("tuong_do", "tuong_den"):
                    continue

                top_label, probs = observed[destination]

                p_piece = probs.get(piece, 0.0)
                p_target = probs.get(old_target, 0.0)

                # CNN phai nhan ra quan tai o dich
                if not (
                    top_label == piece
                    and p_piece >= MIN_CONFIDENCE
                    and p_piece >= MIN_MARGIN * p_target
                ):
                    continue

                # 10. TAO BAN CO UNG VIEN

                after = [
                    list(row)
                    for row in before
                ]

                after[source[0]][source[1]] = EMPTY
                after[r][c] = piece

                after = tuple(
                    tuple(row)
                    for row in after
                )

                # 11. KIEM TRA LUAT DI CHUYEN

                if same_color:
                    basic = {
                        "valid": False,
                        "reason": "O dich co quan cung mau"
                    }
                else:
                    basic = check_piece_move(
                        before,
                        source,
                        destination
                    )

                if basic["valid"]:
                    checked = validate_move_with_check(
                        before,
                        after,
                        source,
                        destination
                    )
                else:
                    checked = basic

                legal = checked["valid"]

                # Giu ca ung vien sai luat de canh bao
                candidates.append({
                    "status": (
                        "VALID" if legal else "ILLEGAL"
                    ),
                    "reason": checked.get(
                        "reason",
                        "Khong co ly do"
                    ),
                    "board": after,
                    "source": source,
                    "destination": destination,
                    "piece": piece,
                    "captured": (
                        old_target
                        if old_target != EMPTY
                        else None
                    ),
                    "p_source": p_source,
                    "p_destination": p_piece
                })

    # 12. KIEM TRA SO LUONG UNG VIEN

    if len(candidates) != 1:

        valid_count = sum(
            item["status"] == "VALID"
            for item in candidates
        )

        illegal_count = sum(
            item["status"] == "ILLEGAL"
            for item in candidates
        )

        return uncertain(
            f"Nguon={len(sources)}, "
            f"Ung vien={len(candidates)}, "
            f"Hop le={valid_count}, "
            f"Sai luat={illegal_count}"
        )

    result = candidates[0]

    # 13. KIEM TRA DO TIN CAY CUA NUOC SAI LUAT

    if result["status"] == "ILLEGAL":

        confidence = min(
            result["p_source"],
            result["p_destination"]
        )

        if confidence < MIN_ILLEGAL_CONFIDENCE:
            return uncertain(
                "Nghi ngo sai luat nhung CNN chua du ro"
            )

    # 14. TRA VE NUOC DI DUOC PHAN TICH

    return result
