# 1. IMPORT THU VIEN
import argparse
import csv
import json
from pathlib import Path


# 2. CAU HINH
ROWS, COLS = 10, 9
EMPTY = "trong"
PIECES = ("tuong", "si", "tuong_voi", "ma", "xe", "phao", "tot")
VALID_LABELS = {EMPTY} | {
    f"{piece}_{color}" for piece in PIECES for color in ("do", "den")
}


# 3. KIEM TRA MA TRAN BAN CO
def validate_board(board):
    if len(board) != ROWS or any(len(row) != COLS for row in board):
        raise ValueError("Ma tran phai co kich thuoc 10 x 9")
    for r, row in enumerate(board):
        for c, label in enumerate(row):
            if label not in VALID_LABELS:
                raise ValueError(f"Nhan sai tai r{r:02d}_c{c:02d}: {label}")


def read_board_csv(path):
    board = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
    unsure = set()
    seen = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"row", "col", "label", "status"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Can CSV 7 cot cua CNN hoac checked, khong dung Top 3/optimized")
        for item in reader:
            r, c = int(item["row"]), int(item["col"])
            if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in seen:
                raise ValueError(f"Toa do sai hoac trung: {r}, {c}")
            seen.add((r, c))
            board[r][c] = item["label"].strip().lower()
            if item["status"].strip().upper() != "OK":
                unsure.add((r, c))
    if len(seen) != ROWS * COLS:
        raise ValueError(f"CSV chi co {len(seen)}/90 vi tri")
    validate_board(board)
    return board, unsure


# 4. SO SANH HAI MA TRAN
def detect_move(before, after, unsure_before=(), unsure_after=()):
    validate_board(before)
    validate_board(after)
    uncertain = set(unsure_before) | set(unsure_after)
    changes = [(r, c) for r in range(ROWS) for c in range(COLS)
               if before[r][c] != after[r][c]]
    result = {
        "status": "NO_CHANGE", "piece": None, "from": None, "to": None,
        "captured": None, "changed_positions": changes,
        "uncertain_positions": sorted(uncertain), "reason": ""
    }
    if not changes:
        result["reason"] = "Khong co thay doi nhan; khong khang dinh ban co da chinh xac"
        return result

    if len(changes) != 2:
        result.update(status="INVALID_CHANGE", reason="Can dung hai o thay doi cho mot nuoc di")
        return result

    # O nguon: co quan truoc do, tro thanh trong.
    sources = [(r, c) for r, c in changes
               if before[r][c] != EMPTY and after[r][c] == EMPTY]
    if len(sources) != 1:
        result.update(status="INVALID_CHANGE", reason="Khong xac dinh duoc mot o nguon")
        return result
    sr, sc = sources[0]
    dr, dc = next(pos for pos in changes if pos != (sr, sc))
    piece = before[sr][sc]
    target = before[dr][dc]
    if after[dr][dc] != piece:
        result.update(status="INVALID_CHANGE", reason="Nhan quan o dich khong khop o nguon")
        return result
    if target != EMPTY and target.rsplit("_", 1)[-1] == piece.rsplit("_", 1)[-1]:
        result.update(status="INVALID_CHANGE", reason="Khong the an quan cung mau")
        return result

    result.update(piece=piece, **{"from": (sr, sc), "to": (dr, dc)},
                  captured=None if target == EMPTY else target)
    if uncertain.intersection(changes):
        result.update(status="REVIEW", reason="O nguon hoac o dich chua du tin cay")
    else:
        result.update(status="MOVE" if target == EMPTY else "CAPTURE",
                      reason="Phat hien mau thay doi; chua kiem tra luat di quan")
    return result


# 5. IN KET QUA
def format_pos(pos):
    if pos is None:
        return "-"
    return f"r{pos[0]:02d}_c{pos[1]:02d}"


def print_result(result):
    print("\n" + "=" * 45)
    print("PHAT HIEN NUOC DI")
    print("Trang thai:", result["status"])
    print("Quan di:", result["piece"] or "-")
    print("Tu:", format_pos(result["from"]))
    print("Den:", format_pos(result["to"]))
    print("Quan bi an:", result["captured"] or "-")
    print("So o thay doi:", len(result["changed_positions"]))
    for pos in result["changed_positions"]:
        print("  ", format_pos(pos))
    print("So o chua chac chan:", len(result["uncertain_positions"]))
    print("Ghi chu:", result["reason"])


# 6. KIEM THU BANG DU LIEU GIA LAP
def run_demo():
    before = [[EMPTY] * COLS for _ in range(ROWS)]
    before[0][4] = "tuong_den"
    before[9][4] = "tuong_do"
    before[6][4] = "tot_do"
    before[5][0] = "xe_do"
    before[5][3] = "ma_den"
    before[5][6] = "si_do"

    def clone():
        return [row[:] for row in before]

    normal = clone()
    normal[6][4], normal[5][4] = EMPTY, "tot_do"
    capture = clone()
    capture[5][0], capture[5][3] = EMPTY, "xe_do"
    removed = clone()
    removed[6][4] = EMPTY
    wrong_label = clone()
    wrong_label[6][4], wrong_label[5][4] = EMPTY, "ma_do"
    friendly = clone()
    friendly[5][0], friendly[5][6] = EMPTY, "xe_do"
    multiple = [row[:] for row in normal]
    multiple[5][0], multiple[5][3] = EMPTY, "xe_do"
    swapped = clone()
    swapped[5][0], swapped[5][3] = "ma_den", "xe_do"
    cases = [
        ("Ban co khong doi", clone(), set(), "NO_CHANGE"),
        ("Tot do di mot o", normal, set(), "MOVE"),
        ("Xe do an Ma den", capture, set(), "CAPTURE"),
        ("O dich UNSURE", normal, {(5, 4)}, "REVIEW"),
        ("Chi mat mot quan", removed, set(), "INVALID_CHANGE"),
        ("Nhan quan khong khop", wrong_label, set(), "INVALID_CHANGE"),
        ("An quan cung mau", friendly, set(), "INVALID_CHANGE"),
        ("Hai nuoc thay doi", multiple, set(), "INVALID_CHANGE"),
        ("Hai quan doi cho", swapped, set(), "INVALID_CHANGE"),
    ]
    for name, after, unsure, expected in cases:
        result = detect_move(before, after, unsure_after=unsure)
        assert result["status"] == expected, (name, result)
        print(f"[OK] {name}: {expected}")
    print_result(detect_move(before, normal))
    print_result(detect_move(before, capture))
    print(f"\nKIEM THU THANH CONG: {len(cases)}/{len(cases)}")


# 7. CHUONG TRINH CHINH
def main():
    parser = argparse.ArgumentParser(description="So sanh hai trang thai ban co 10 x 9")
    parser.add_argument("--demo", action="store_true", help="Chay kiem thu gia lap")
    parser.add_argument("--before", type=Path, help="CSV truoc nuoc di")
    parser.add_argument("--after", type=Path, help="CSV sau nuoc di")
    parser.add_argument("--output", type=Path, help="Luu ket qua JSON neu can")
    args = parser.parse_args()
    if args.demo:
        run_demo()
        return
    if args.before is None or args.after is None:
        parser.error("Dung --demo hoac cung cap ca --before va --after")
    try:
        before, unsure_before = read_board_csv(args.before)
        after, unsure_after = read_board_csv(args.after)
        result = detect_move(before, after, unsure_before, unsure_after)
        print_result(result)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print("DA LUU:", args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"LOI: {error}\n")


if __name__ == "__main__":
    main()
