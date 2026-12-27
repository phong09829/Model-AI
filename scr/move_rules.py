
# 1. IMPORT THU VIEN
import argparse
from move_detector import EMPTY, validate_board


# 2. CAU HINH
ROWS, COLS = 10, 9


# 3. KIEM TRA CUNG VA DUONG DI
def in_board(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS


def piece_color(label):
    return None if label == EMPTY else label.rsplit("_", 1)[-1]


def inside_palace(r, c, color):
    return 3 <= c <= 5 and (
        7 <= r <= 9 if color == "do" else 0 <= r <= 2
    )


def count_between(board, src, dst):
    sr, sc = src
    dr, dc = dst

    if sr != dr and sc != dc:
        return None

    step_r = (dr > sr) - (dr < sr)
    step_c = (dc > sc) - (dc < sc)

    r = sr + step_r
    c = sc + step_c
    count = 0

    while (r, c) != (dr, dc):
        if board[r][c] != EMPTY:
            count += 1

        r += step_r
        c += step_c

    return count


# 4. KIEM TRA LUAT DI CUA 7 LOAI QUAN
def check_piece_move(board, source, destination):
    validate_board(board)

    sr, sc = source
    dr, dc = destination

    result = {
        "valid": False,
        "reason": "",
        "piece": None,
        "captured": None,
        "from": source,
        "to": destination
    }

    def reject(reason):
        result["reason"] = reason
        return result

    # Kiem tra toa do nam trong ban co
    if not all(
        isinstance(v, int)
        for v in (sr, sc, dr, dc)
    ):
        return reject("Toa do phai la so nguyen")

    if not in_board(sr, sc) or not in_board(dr, dc):
        return reject("Toa do nam ngoai ban co")

    if source == destination:
        return reject("O nguon va o dich trung nhau")

    piece = board[sr][sc]
    target = board[dr][dc]

    result["piece"] = piece
    result["captured"] = (
        None if target == EMPTY else target
    )

    if piece == EMPTY:
        return reject("O nguon khong co quan")

    color = piece_color(piece)

    if piece_color(target) == color:
        return reject("Khong duoc an quan cung mau")

    kind = piece.rsplit("_", 1)[0]

    delta_r = dr - sr
    delta_c = dc - sc

    ar = abs(delta_r)
    ac = abs(delta_c)

    allowed = False
    reason = "Nuoc di khong dung luat cua quan"

    # Kiem tra nuoc di cua Tuong
    if kind == "tuong":
        allowed = (
            ar + ac == 1
            and inside_palace(dr, dc, color)
        )
        reason = "Tuong chi di mot o ngang/doc trong cung"

    # Kiem tra nuoc di cua Si
    elif kind == "si":
        allowed = (
            ar == 1
            and ac == 1
            and inside_palace(dr, dc, color)
        )
        reason = "Si chi di cheo mot o trong cung"

    # Kiem tra nuoc di cua Tuong voi
    elif kind == "tuong_voi":
        own_side = (
            dr >= 5 if color == "do" else dr <= 4
        )

        if ar == 2 and ac == 2 and own_side:
            eye = (
                sr + delta_r // 2,
                sc + delta_c // 2
            )

            allowed = (
                board[eye[0]][eye[1]] == EMPTY
            )

            if not allowed:
                reason = "Tuong voi bi chan mat"
        else:
            reason = (
                "Tuong voi di cheo hai o va khong qua song"
            )

    # Kiem tra nuoc di cua Ma
    elif kind == "ma":
        if (ar, ac) == (2, 1):
            leg = (sr + delta_r // 2, sc)

        elif (ar, ac) == (1, 2):
            leg = (sr, sc + delta_c // 2)

        else:
            leg = None

        allowed = (
            leg is not None
            and board[leg[0]][leg[1]] == EMPTY
        )

        reason = "Ma di chu L va khong bi can chan"

    # Kiem tra nuoc di cua Xe
    elif kind == "xe":
        occupied = count_between(
            board,
            source,
            destination
        )

        allowed = occupied == 0

        reason = (
            "Xe chi di ngang/doc va khong duoc bi chan"
        )

    # Kiem tra nuoc di cua Phao
    elif kind == "phao":
        occupied = count_between(
            board,
            source,
            destination
        )

        if occupied is not None:
            allowed = occupied == (
                1 if target != EMPTY else 0
            )

        reason = (
            "Phao di thuong khong qua quan, "
            "an quan phai dung mot ngan"
        )

    # Kiem tra nuoc di cua Tot
    elif kind == "tot":
        forward = -1 if color == "do" else 1

        crossed = (
            sr <= 4 if color == "do" else sr >= 5
        )

        allowed = (
            delta_r == forward and delta_c == 0
        ) or (
            crossed
            and delta_r == 0
            and ac == 1
        )

        reason = (
            "Tot chi di tien, sau khi qua song "
            "duoc di ngang, khong lui"
        )

    # Tra ve neu nuoc di sai
    if not allowed:
        return reject(reason)

    # Tra ve neu nuoc di dung cach di
    result["valid"] = True
    result["reason"] = (
        "Hop le theo cach di cua quan; "
        "chua kiem tra chieu Tuong"
    )

    return result


# 5. TAO BAN CO KIEM THU
def demo_board(
    piece,
    source,
    target=None,
    destination=None,
    obstacles=()
):
    board = [
        [EMPTY for _ in range(COLS)]
        for _ in range(ROWS)
    ]

    board[source[0]][source[1]] = piece

    if target is not None and destination is not None:
        board[destination[0]][destination[1]] = target

    for r, c in obstacles:
        board[r][c] = "tot_den"

    return board


# 6. KIEM THU TU DONG
def run_demo():
    cases = [
        ("Tuong trong cung", "tuong_do",
         (9, 4), (8, 4), None, (), True),

        ("Tuong ra ngoai cung", "tuong_do",
         (9, 4), (9, 6), None, (), False),

        ("Si di cheo", "si_do",
         (9, 3), (8, 4), None, (), True),

        ("Si di ngang", "si_do",
         (9, 3), (9, 4), None, (), False),

        ("Tuong voi di hop le", "tuong_voi_do",
         (9, 2), (7, 4), None, (), True),

        ("Tuong voi bi chan mat", "tuong_voi_do",
         (9, 2), (7, 4), None, ((8, 3),), False),

        ("Tuong voi qua song", "tuong_voi_do",
         (5, 2), (3, 4), None, (), False),

        ("Ma di chu L", "ma_do",
         (7, 2), (5, 3), None, (), True),

        ("Ma bi chan chan", "ma_do",
         (7, 2), (5, 3), None, ((6, 2),), False),

        ("Xe di ngang", "xe_do",
         (5, 0), (5, 4), None, (), True),

        ("Xe bi chan", "xe_do",
         (5, 0), (5, 4), None, ((5, 2),), False),

        ("Phao di khong ngan", "phao_do",
         (7, 1), (7, 5), None, (), True),

        ("Phao di co ngan", "phao_do",
         (7, 1), (7, 5), None, ((7, 3),), False),

        ("Phao an mot ngan", "phao_do",
         (7, 1), (7, 5), "ma_den",
         ((7, 3),), True),

        ("Phao an khong ngan", "phao_do",
         (7, 1), (7, 5), "ma_den",
         (), False),

        ("Phao an hai ngan", "phao_do",
         (7, 1), (7, 5), "ma_den",
         ((7, 2), (7, 3)), False),

        ("Tot do tien", "tot_do",
         (6, 0), (5, 0), None, (), True),

        ("Tot do ngang truoc song", "tot_do",
         (6, 0), (6, 1), None, (), False),

        ("Tot do ngang sau song", "tot_do",
         (4, 0), (4, 1), None, (), True),

        ("Tot do lui", "tot_do",
         (4, 0), (5, 0), None, (), False),

        ("Tot den tien", "tot_den",
         (3, 0), (4, 0), None, (), True),

        ("Tot den ngang sau song", "tot_den",
         (5, 0), (5, 1), None, (), True),

        ("An quan cung mau", "xe_do",
         (5, 0), (5, 3), "ma_do", (), False),

        ("Xe an quan doi phuong", "xe_do",
         (5, 0), (5, 3), "ma_den", (), True),
    ]

    for name, piece, src, dst, target, obstacles, expected in cases:
        board = demo_board(
            piece,
            src,
            target,
            dst,
            obstacles
        )

        result = check_piece_move(
            board,
            src,
            dst
        )

        assert result["valid"] == expected, (
            name,
            result
        )

        print(f"[OK] {name}")

    print(
        f"KIEM THU THANH CONG: {len(cases)}/{len(cases)}"
    )


# 7. CHUONG TRINH CHINH
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demo",
        action="store_true"
    )

    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
