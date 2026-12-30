# Kiem tra chieu Tuong tren ban co tuong 10x9.
from move_rules import check_piece_move, piece_color
from move_detector import EMPTY, validate_board


def find_general(board, color):
    label = f"tuong_{color}"
    positions = [(r, c) for r in range(10) for c in range(9)
                 if board[r][c] == label]
    if len(positions) != 1:
        raise ValueError(f"Can dung 1 Tuong {color}, tim thay {len(positions)}")
    return positions[0]


def generals_face(board):
    red = find_general(board, "do")
    black = find_general(board, "den")
    if red[1] != black[1]:
        return False
    col = red[1]
    return all(board[r][col] == EMPTY
               for r in range(min(red[0], black[0]) + 1,
                              max(red[0], black[0])))


def is_in_check(board, color):
    validate_board(board)
    target = find_general(board, color)
    if generals_face(board):
        return True
    enemy = "den" if color == "do" else "do"
    for r in range(10):
        for c in range(9):
            piece = board[r][c]
            if piece == EMPTY or piece_color(piece) != enemy:
                continue
            if check_piece_move(board, (r, c), target)["valid"]:
                return True
    return False


def validate_move_with_check(before, after, source, destination):
    validate_board(before)
    validate_board(after)
    sr, sc = source
    mover = piece_color(before[sr][sc])
    if mover not in ("do", "den"):
        return {"valid": False, "reason": "O nguon khong co quan"}
    enemy = "den" if mover == "do" else "do"
    if before[destination[0]][destination[1]] == f"tuong_{enemy}":
        return {"valid": False, "reason": "Khong duoc an truc tiep quan Tuong"}
    basic = check_piece_move(before, source, destination)
    if not basic["valid"]:
        return {"valid": False, "reason": basic["reason"]}
    expected = [list(row) for row in before]
    expected[destination[0]][destination[1]] = expected[sr][sc]
    expected[sr][sc] = EMPTY
    if expected != [list(row) for row in after]:
        return {"valid": False, "reason": "Ban co moi khong khop mot nuoc di"}
    try:
        my_check_before = is_in_check(before, mover)
        enemy_check_before = is_in_check(before, enemy)

        # Kiem tra ban co moc bat thuong
        if my_check_before and enemy_check_before:
            return {
                "valid": False,
                "reason": "BAN CO MOC SAI - HAI BEN DEU BI CHIEU"
            }

        # Ben dang bi chieu phai di truoc de giai chieu
        if enemy_check_before:
            return {
                "valid": False,
                "reason": f"BEN {enemy.upper()} DANG BI CHIEU - PHAI DI BEN {enemy.upper()}"
            }

        # Khong cho phep hai Tuong nhin thang vao nhau
        if generals_face(after):
            return {
                "valid": False,
                "reason": "SAI LUAT - HAI TUONG DOI MAT"
            }

        # Kiem tra nuoc di co giai duoc chieu hay khong
        if is_in_check(after, mover):

            if my_check_before:
                return {
                    "valid": False,
                    "reason": "SAI LUAT - NUOC DI KHONG GIAI CHIEU"
                }

            return {
                "valid": False,
                "reason": "SAI LUAT - TU DUA TUONG MINH VAO THE BI CHIEU"
            }

        # Kiem tra nuoc di co chieu Tuong doi phuong
        enemy_in_check = is_in_check(after, enemy)

    except ValueError as exc:
        return {
            "valid": False,
            "reason": str(exc)
        }

    # Tra ket qua nuoc di hop le
    return {
        "valid": True,
        "reason": "HOP LE - CHIEU TUONG" if enemy_in_check else "HOP LE",
        "check": enemy_in_check,
        "checked_color": enemy if enemy_in_check else None
    }
if __name__ == "__main__":
    def board():
        b = [[EMPTY] * 9 for _ in range(10)]
        b[0][4] = "tuong_den"
        b[9][4] = "tuong_do"
        b[5][4] = "tot_do"  # Chan hai Tuong nhin nhau
        return b
    b = board()
    b[4][3] = "xe_do"
    a = [row[:] for row in b]
    a[4][4], a[4][3] = a[4][3], EMPTY
    assert validate_move_with_check(b, a, (4, 3), (4, 4))["check"]
    assert is_in_check(a, "den")
    # Ben do khong duoc tiep tuc di khi den dang bi chieu.
    c = [row[:] for row in a]
    c[5][4], c[4][4] = c[4][4], EMPTY  # chi test turn without legal move? cannot as same-color conflict
    b2 = [row[:] for row in a]
    b2[5][4] = "trong"
    b2[6][4] = "tot_do"
    # Di tot do khi den dang bi chieu: khong hop le neu duoc cong nhan la mot nuoc.
    assert not validate_move_with_check(a, b2, (5, 4), (6, 4))["valid"]
    # Ben den can di thoat chieu bang cach di Tuong sang canh.
    b3 = [row[:] for row in a]
    b3[0][3], b3[0][4] = b3[0][4], EMPTY
    assert validate_move_with_check(a, b3, (0, 4), (0, 3))["valid"]
    print("CHECK_TUONG TEST OK")
