
# 1. IMPORT THU VIEN
from move_detector import EMPTY, validate_board
from move_rules import check_piece_move, piece_color
from check_tuong import find_general, generals_face, is_in_check


# 2. KIEM TRA BEN DANG BI CHIEU CO THE THOAT KHONG
def has_legal_escape(board, color):

    validate_board(board)

    if color not in ("do", "den"):
        raise ValueError("Mau quan khong hop le")

    # Duyet tat ca quan cua ben dang xet
    for sr in range(10):
        for sc in range(9):

            piece = board[sr][sc]

            if piece == EMPTY or piece_color(piece) != color:
                continue

            # Thu tat ca o dich tren ban co
            for dr in range(10):
                for dc in range(9):

                    target = board[dr][dc]

                    # Khong cho an truc tiep Tuong
                    if target in ("tuong_do", "tuong_den"):
                        continue

                    # Kiem tra cach di cua quan
                    result = check_piece_move(
                        board,
                        (sr, sc),
                        (dr, dc)
                    )

                    if not result["valid"]:
                        continue

                    # Tao ban co gia lap sau nuoc di
                    after = [list(row) for row in board]

                    after[dr][dc] = piece
                    after[sr][sc] = EMPTY

                    # Neu Tuong an toan thi van con nuoc hop le
                    if not is_in_check(after, color):
                        return True

    # Khong tim duoc nuoc hop le
    return False


# 3. KIEM TRA KET THUC VAN CO
def evaluate_game_end(board, side_to_move):

    validate_board(board)

    if side_to_move not in ("do", "den"):
        raise ValueError("Mau quan khong hop le")

    # Kiem tra hai Tuong ton tai
    find_general(board, "do")
    find_general(board, "den")

    # Hai Tuong doi mat la ban co sai luat
    if generals_face(board):
        return {
            "status": "INVALID",
            "winner": None,
            "reason": "HAI TUONG DOI MAT"
        }

    # Ben den luot co dang bi chieu khong
    checked = is_in_check(board, side_to_move)

    # Ben den luot co con nuoc hop le khong
    has_move = has_legal_escape(board, side_to_move)

    winner = "den" if side_to_move == "do" else "do"

    # Chieu bi
    if checked and not has_move:
        return {
            "status": "CHECKMATE",
            "winner": winner,
            "reason": "CHIEU BI"
        }

    # Het nuoc hop le cung bi xu thua
    if not checked and not has_move:
        return {
            "status": "STALEMATE",
            "winner": winner,
            "reason": "HET NUOC DI HOP LE"
        }

    # Dang bi chieu nhung con cach thoat
    if checked:
        return {
            "status": "CHECK",
            "winner": None,
            "reason": "CHIEU TUONG"
        }

    # Van dang choi binh thuong
    return {
        "status": "PLAYING",
        "winner": None,
        "reason": "VAN DANG CHOI"
    }
