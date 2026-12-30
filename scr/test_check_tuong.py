
# 1. IMPORT
from check_tuong import validate_move_with_check

EMPTY = "trong"


# 2. TAO BAN CO KIEM THU
def create_board(black=(0, 3), red=(9, 4)):

    board = [[EMPTY for _ in range(9)] for _ in range(10)]

    board[black[0]][black[1]] = "tuong_den"
    board[red[0]][red[1]] = "tuong_do"

    return board


# 3. THUC HIEN NUOC DI GIA LAP
def move(board, source, destination):

    after = [row[:] for row in board]

    sr, sc = source
    dr, dc = destination

    after[dr][dc] = after[sr][sc]
    after[sr][sc] = EMPTY

    return validate_move_with_check(
        board,
        after,
        source,
        destination
    )


# 4. KIEM TRA HAI TUONG DOI MAT
def test_generals_face():

    board = create_board(black=(0, 4))
    board[4][4] = "tot_do"

    result = move(board, (4, 4), (4, 3))

    assert result["valid"] is False
    assert "HAI TUONG DOI MAT" in result["reason"]

    print("[PASS] HAI TUONG DOI MAT")


# 5. KIEM TRA NUOC KHONG GIAI CHIEU
def test_not_escape_check():

    board = create_board()
    board[7][4] = "xe_den"
    board[9][1] = "ma_do"

    result = move(board, (9, 1), (7, 2))

    assert result["valid"] is False
    assert "KHONG GIAI CHIEU" in result["reason"]

    print("[PASS] NUOC DI KHONG GIAI CHIEU")


# 6. KIEM TRA TU DUA TUONG VAO THE CHIEU
def test_self_check():

    board = create_board()
    board[7][4] = "xe_den"
    board[8][4] = "xe_do"

    result = move(board, (8, 4), (8, 3))

    assert result["valid"] is False
    assert "TU DUA TUONG" in result["reason"]

    print("[PASS] TU DUA TUONG VAO THE BI CHIEU")


# 7. KIEM TRA NUOC CHIEU TUONG HOP LE
def test_give_check():

    board = create_board(black=(0, 4))

    board[6][4] = "tot_do"
    board[5][3] = "xe_do"

    result = move(board, (5, 3), (5, 4))

    assert result["valid"] is True
    assert result["check"] is True
    assert result["checked_color"] == "den"

    print("[PASS] CHIEU TUONG DEN")


# 8. KIEM TRA TUONG THOAT CHIEU
def test_escape_check():

    board = create_board()
    board[7][4] = "xe_den"

    result = move(board, (9, 4), (9, 5))

    assert result["valid"] is True

    print("[PASS] TUONG THOAT CHIEU")


# 9. CHAY TAT CA KIEM THU
if __name__ == "__main__":

    test_generals_face()
    test_not_escape_check()
    test_self_check()
    test_give_check()
    test_escape_check()

    print("\nHOAN THANH 5/5 KIEM THU LUAT CHIEU TUONG")
