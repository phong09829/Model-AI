
# 1. IMPORT THU VIEN
from pathlib import Path
import sys
import ast


# 2. KIEM TRA DUONG DAN
if len(sys.argv) != 2:
    raise SystemExit(
        r"Dung: python apply_capture_fix.py scr\live_recognition.py"
    )

src = Path(sys.argv[1])

if not src.is_file():
    raise SystemExit(f"Khong tim thay file: {src}")

s = src.read_text(encoding="utf-8")


# 3. HAM THAY THE CODE AN TOAN
def replace_once(old, new, title):
    global s

    count = s.count(old)

    if count != 1:
        raise SystemExit(
            f"KHONG SUA FILE: {title} "
            f"| Tim thay {count} doan, can dung 1."
        )

    s = s.replace(old, new)


# 4. THEM BIEN THEO DOI CAPTURE
old = '''        self.pending_unsure = set()
        self.streak = 0
        self.latest = None'''

new = '''        self.pending_unsure = set()
        self.streak = 0

        # Ung vien an quan can hai luot quet
        self.capture_candidate = None
        self.capture_candidate_scan = None
        self.capture_streak = 0

        self.latest = None'''

replace_once(old, new, "THEM BIEN CAPTURE")


# 5. THEM HAM XAC MINH AN QUAN
old = '''    def clear_pending(self):
        self.pending = None
        self.pending_unsure = set()
        self.streak = 0

    def reset(self):'''

new = '''    def clear_capture_candidate(self):
        # Xoa ung vien, khong xoa ban co moc
        self.capture_candidate = None
        self.capture_candidate_scan = None
        self.capture_streak = 0

    def clear_pending(self):
        self.pending = None
        self.pending_unsure = set()
        self.streak = 0
        self.clear_capture_candidate()

    def try_confirm_uncertain_capture(
        self, number, board, unsure
    ):
        # 1. Kiem tra ban co moc
        if self.base is None or board is None:
            self.clear_capture_candidate()
            return False

        board = tuple(tuple(row) for row in board)
        unsure = set(unsure)

        # 2. Kiem tra ket qua phat hien ban dau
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

        # 3. Tim ung vien an quan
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

        # 4. Kiem tra mau quan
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

        # 8. Xac minh hai luot quet khac nhau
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

        # 11. Goi accept de ghi lich su
        return self.accept(
            number,
            board,
            unsure - trusted,
            "AUTO_CAPTURE_CONTEXT",
            trusted_capture_positions=trusted
        )

    def reset(self):'''

replace_once(old, new, "THEM HAM XAC MINH CAPTURE")


# 6. XU LY KHI KHONG CO BAN CO
old = '''        if board is None or frame is None:
            self.latest = None
            self.status = "KHONG CO DU LIEU BAN CO"'''

new = '''        if board is None or frame is None:
            self.clear_capture_candidate()
            self.latest = None
            self.status = "KHONG CO DU LIEU BAN CO"'''

replace_once(old, new, "XU LY MAT DU LIEU")


# 7. SUA NHANH REVIEW TRONG OBSERVE
old = '''        if not accepted:
            self.status = "BAN CO CHUA DU TIN CAY"
            print(
                "MOVE DEBUG: LUOT BI REVIEW - CHUA GHI LICH SU",
                flush=True
            )
            return

        # Xu ly ngay, khong cho 2/2
        self.accept(number, board, unsure, "AUTO")'''

new = '''        if not accepted:
            # Thu xac minh CAPTURE co UNSURE
            confirmed = self.try_confirm_uncertain_capture(
                number,
                board,
                unsure
            )

            if confirmed:
                return True

            if self.capture_streak == 0:
                self.status = "BAN CO CHUA DU TIN CAY"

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
        )'''

replace_once(old, new, "SUA OBSERVE REVIEW")


# 8. SUA KHAI BAO ACCEPT
old = '''    def accept(self, number, board, unsure, mode):
        if self.base is None:'''

new = '''    def accept(
        self,
        number,
        board,
        unsure,
        mode,
        trusted_capture_positions=()
    ):
        if self.base is None:'''

replace_once(old, new, "SUA KHAI BAO ACCEPT")


# 9. SUA PHAN GOI DETECT_MOVE
old = '''        result = detect_move(self.base, board, self.base_unsure, unsure)
        kind = result["status"]'''

new = '''        # Lay cac o da xac minh
        trusted = set(trusted_capture_positions)

        # Chi mien UNSURE o nguon va dich
        result = detect_move(
            self.base,
            board,
            set(self.base_unsure) - trusted,
            set(unsure) - trusted
        )

        kind = result["status"]

        # Neu REVIEW thi thu xac minh CAPTURE
        if kind == "REVIEW" and not trusted:
            return self.try_confirm_uncertain_capture(
                number,
                board,
                unsure
            )

        # Huy ung vien khi khong phu hop
        if (
            kind != "CAPTURE"
            or mode != "AUTO_CAPTURE_CONTEXT"
        ):
            self.clear_capture_candidate()'''

replace_once(old, new, "SUA DETECT_MOVE")


# 10. CAP NHAT BAN CO AO SAU CAPTURE
old = '''            if not can_accept_move:

                tracker.observe(
                    number,
                    preview_frame,
                    move_board,
                    move_unsure,
                    False
                )'''

new = '''            if not can_accept_move:

                # Thu xac minh CAPTURE
                confirmed_capture = tracker.observe(
                    number,
                    preview_frame,
                    move_board,
                    move_unsure,
                    False
                )

                # Chi ve lai khi da xac nhan
                if confirmed_capture:
                    image = vb.create_virtual_board(
                        tracker.base,
                        set()
                    )

                    virtual_frame = cv2.cvtColor(
                        np.asarray(image),
                        cv2.COLOR_RGB2BGR
                    )

                    has_confirmed_board = True
                    can_accept_move = True'''

replace_once(old, new, "CAP NHAT BAN CO AO")


# 11. KIEM TRA CU PHAP TRUOC KHI LUU
ast.parse(s, filename=str(src))


# 12. LUU CODE DA SUA
src.write_text(s, encoding="utf-8")

print("=" * 45)
print("DA SUA THANH CONG:", src)
print("CU PHAP PYTHON: HOP LE")
print("DA BO SUNG XAC MINH CAPTURE CO UNSURE")
print("=" * 45)
