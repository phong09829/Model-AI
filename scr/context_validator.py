
# KIEM TRA BAN CO BANG NGU CANH VA LUAT CO

from collections import Counter

from board_optimizer import (
    read_top3_csv,
    valid_position,
    get_label_limits
)

from move_rules import check_piece_move
from check_tuong import validate_move_with_check


ROWS = 10
COLS = 9
EMPTY = "trong"


def recover_board(
    baseline,
    predicted,
    uncertain,
    top3_path,
    max_unsure=4,
    fallback_positions=()
):
    """
    Xac minh ban co moi dua tren:
    - Ban co moc da xac nhan
    - Top 3 cua ResNet18
    - So quan con lai
    - Luat vi tri
    - Luat di chuyen
    - Kiem tra chieu Tuong

    Chi chap nhan neu co duy nhat 1 phuong an.
    """

    # 1. Phai co ban co moc
    if baseline is None or predicted is None:
        return None

    uncertain = set(uncertain)
    fallback_positions = set(fallback_positions)
    if len(uncertain) > max_unsure:
        return None

    before = tuple(
        tuple(row) for row in baseline
    )

    observed = tuple(
        tuple(row) for row in predicted
    )

    if len(before) != ROWS or len(observed) != ROWS:
        return None

    if any(
        len(row) != COLS
        for row in before + observed
    ):
        return None

    # 2. Doc Top 3 cua 90 vi tri
    records = read_top3_csv(top3_path)

    top3 = {
        (item["row"], item["col"]): item["candidates"]
        for item in records
    }

    # 3. Kiem tra mot phuong an co phu hop
    # voi ResNet18 va luat vi tri hay khong
    def agrees(board):

        for r in range(ROWS):
            for c in range(COLS):

                position = (r, c)
                expected = board[r][c]
                actual = observed[r][c]

                # Loai quan dung sai vi tri
                if not valid_position(
                    expected,
                    r,
                    c,
                    strict_pawns=True
                ):
                    return False

                # Giong ket qua da toi uu
                if expected == actual:
                    continue

                # Chi duoc sua tai o UNSURE
                if position not in uncertain:
                    return False

                # 1. Neu nhan co trong Top 3
                # thi cho phep kiem tra tiep
                probability = top3[position].get(
                    expected,
                    0.0
                )

                if probability > 0.0:
                    continue

                # 2. Neu camera che khuat quan cu
                # va Min-Cost Flow chon o trong du phong
                # thi giu quan tu ban co moc
                if (
                    position in fallback_positions
                    and position in uncertain
                    and actual == EMPTY
                    and expected == before[r][c]
                    and expected != EMPTY
                ):
                    continue

                # 3. Khong co du co so xac minh
                return False
                

        return True

    # 4. Kiem tra so quan con lai
    def counts_ok(board):

        old_counts = Counter(
            piece
            for row in before
            for piece in row
            if piece != EMPTY
        )

        new_counts = Counter(
            piece
            for row in board
            for piece in row
            if piece != EMPTY
        )

        limits = get_label_limits()

        for piece, count in new_counts.items():

            # Khong vuot so quan ban dau
            if count > limits[piece]:
                return False

            # Khong duoc tang so quan so voi moc
            if count > old_counts[piece]:
                return False

        return True

    # 5. Danh sach cac trang thai hop le
    found = []

    # Truong hop A: Ban co khong thay doi
    if agrees(before) and counts_ok(before):
        found.append(
            (before, "NO_CHANGE")
        )

    # Truong hop B: Co mot nuoc di
    for sr in range(ROWS):
        for sc in range(COLS):

            piece = before[sr][sc]

            if piece == EMPTY:
                continue

            for dr in range(ROWS):
                for dc in range(COLS):

                    if (sr, sc) == (dr, dc):
                        continue

                    target = before[dr][dc]

                    # Khong an quan cung mau
                    if target != EMPTY:

                        source_color = piece.rsplit(
                            "_", 1
                        )[-1]

                        target_color = target.rsplit(
                            "_", 1
                        )[-1]

                        if source_color == target_color:
                            continue

                    # O nguon phai tro thanh trong
                    # neu do khong phai o UNSURE
                    if (
                        (sr, sc) not in uncertain
                        and observed[sr][sc] != EMPTY
                    ):
                        continue

                    # O dich phai la quan dang di
                    # neu do khong phai o UNSURE
                    if (
                        (dr, dc) not in uncertain
                        and observed[dr][dc] != piece
                    ):
                        continue

                    # 6. Kiem tra luat di chuyen
                    move_check = check_piece_move(
                        before,
                        (sr, sc),
                        (dr, dc)
                    )

                    if not move_check["valid"]:
                        continue

                    # 7. Tao ban co gia dinh
                    trial = [
                        list(row)
                        for row in before
                    ]

                    trial[sr][sc] = EMPTY
                    trial[dr][dc] = piece

                    trial = tuple(
                        tuple(row)
                        for row in trial
                    )

                    # Kiem tra ResNet18 va luat vi tri
                    if not agrees(trial):
                        continue

                    # Kiem tra so quan va quan bi an
                    if not counts_ok(trial):
                        continue

                    # 8. Kiem tra chieu Tuong
                    check_result = validate_move_with_check(
                        before,
                        trial,
                        (sr, sc),
                        (dr, dc)
                    )

                    if not check_result["valid"]:
                        continue

                    found.append(
                        (trial, "MOVE")
                    )

                    # Nhieu phuong an thi khong
                    # du co so de tu xac nhan
                    if len(found) > 1:
                        return None

    # 9. Chi chap nhan 1 phuong an duy nhat
    if len(found) != 1:
        return None

    verified_board, mode = found[0]

    return (
        verified_board,
        uncertain,
        mode
    )
