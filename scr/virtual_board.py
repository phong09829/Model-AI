
# 1. IMPORT THU VIEN
from pathlib import Path
import csv
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]

PREDICTION_DIR = BASE / "runs" / "predictions"

OUTPUT_DIR = BASE / "runs" / "virtual_board"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROWS = 10
COLS = 9

WIDTH = 800
HEIGHT = 930

X0 = 96
Y0 = 108
CELL = 76

BG_COLOR = "#E6BB78"
LINE_COLOR = "#694223"
RED_COLOR = "#C62828"
BLACK_COLOR = "#30343A"

# 3. BANG KY TU QUAN CO
# 15 lop theo model ResNet18 hien tai
PIECE_CHARS = {
    "tuong_do": "帥",
    "si_do": "仕",
    "tuong_voi_do": "相",
    "ma_do": "傌",
    "xe_do": "俥",
    "phao_do": "炮",
    "tot_do": "兵",

    "tuong_den": "將",
    "si_den": "士",
    "tuong_voi_den": "象",
    "ma_den": "馬",
    "xe_den": "車",
    "phao_den": "砲",
    "tot_den": "卒",

    "trong": "",
}

# Du phong neu Windows khong co font chu Han
PIECE_FALLBACK = {
    "tuong_do": "TD",
    "si_do": "SD",
    "tuong_voi_do": "VD",
    "ma_do": "MD",
    "xe_do": "XD",
    "phao_do": "PD",
    "tot_do": "TTD",

    "tuong_den": "TB",
    "si_den": "SB",
    "tuong_voi_den": "VB",
    "ma_den": "MB",
    "xe_den": "XB",
    "phao_den": "PB",
    "tot_den": "TTB",
}


# 4. TIM FONT CHU HAN TREN WINDOWS
def load_fonts():
    candidates = [
        Path("C:/Windows/Fonts/simsun.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/mingliu.ttc"),
    ]

    for path in candidates:
        if path.exists():
            return (
                ImageFont.truetype(str(path), 36),
                ImageFont.truetype(str(path), 25),
                True,
            )

    print("Khong tim thay font chu Han, dung ky hieu Latin.")
    return (
        ImageFont.truetype("arial.ttf", 20),
        ImageFont.truetype("arial.ttf", 25),
        False,
    )


# 5. DOC MA TRAN 10 X 9 TU CSV
def read_board_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay CSV: {path}")

    board = [["trong"] * COLS for _ in range(ROWS)]
    unsure = set()
    positions = set()

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for item in reader:
            row = int(item["row"])
            col = int(item["col"])

            if not (0 <= row < ROWS and 0 <= col < COLS):
                raise ValueError(f"Vi tri khong hop le: {row}, {col}")

            if (row, col) in positions:
                raise ValueError(f"Vi tri trung: {row}, {col}")

            positions.add((row, col))

            label = item["label"].strip()

            if label not in PIECE_CHARS:
                raise ValueError(
                    f"Nhãn khong hop le tai r{row:02d}_c{col:02d}: {label}"
                )

            board[row][col] = label

            if item.get("status", "").upper() == "UNSURE":
                unsure.add((row, col))

    if len(positions) != ROWS * COLS:
        raise ValueError(
            f"CSV chi co {len(positions)}/90 vi tri"
        )

    return board, unsure


# 6. VE CHU CAN GIUA
def draw_centered_text(draw, xy, text, font, fill):
    x, y = xy

    bbox = draw.textbbox((0, 0), text, font=font)

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    draw.text(
        (
            x - text_width / 2 - bbox[0],
            y - text_height / 2 - bbox[1],
        ),
        text,
        font=font,
        fill=fill,
    )


# 7. VE BAN CO TUONG
def draw_board(draw, font_small):
    # Khung ngoai
    draw.rounded_rectangle(
        (34, 38, WIDTH - 34, HEIGHT - 45),
        radius=18,
        fill="#D9A968",
        outline="#6E4326",
        width=7,
    )

    draw.rectangle(
        (
            X0 - 28,
            Y0 - 28,
            X0 + 8 * CELL + 28,
            Y0 + 9 * CELL + 28,
        ),
        outline="#8A542D",
        width=3,
    )

    # 10 duong ngang
    for row in range(ROWS):
        y = Y0 + row * CELL

        draw.line(
            (X0, y, X0 + 8 * CELL, y),
            fill=LINE_COLOR,
            width=3,
        )

    # 9 duong doc, ngat o phan song
    for col in range(COLS):
        x = X0 + col * CELL

        if col == 0 or col == 8:
            draw.line(
                (x, Y0, x, Y0 + 9 * CELL),
                fill=LINE_COLOR,
                width=3,
            )
        else:
            draw.line(
                (x, Y0, x, Y0 + 4 * CELL),
                fill=LINE_COLOR,
                width=3,
            )

            draw.line(
                (x, Y0 + 5 * CELL, x, Y0 + 9 * CELL),
                fill=LINE_COLOR,
                width=3,
            )

    # Cung Tuong ben den
    draw.line(
        (X0 + 3 * CELL, Y0,
         X0 + 5 * CELL, Y0 + 2 * CELL),
        fill=LINE_COLOR,
        width=3,
    )

    draw.line(
        (X0 + 5 * CELL, Y0,
         X0 + 3 * CELL, Y0 + 2 * CELL),
        fill=LINE_COLOR,
        width=3,
    )

    # Cung Tuong ben do
    draw.line(
        (X0 + 3 * CELL, Y0 + 7 * CELL,
         X0 + 5 * CELL, Y0 + 9 * CELL),
        fill=LINE_COLOR,
        width=3,
    )

    draw.line(
        (X0 + 5 * CELL, Y0 + 7 * CELL,
         X0 + 3 * CELL, Y0 + 9 * CELL),
        fill=LINE_COLOR,
        width=3,
    )

    # Ten song
    river_y = Y0 + 4.5 * CELL

    draw_centered_text(
        draw,
        (X0 + 2 * CELL, river_y),
        "楚 河",
        font_small,
        LINE_COLOR,
    )

    draw_centered_text(
        draw,
        (X0 + 6 * CELL, river_y),
        "漢 界",
        font_small,
        LINE_COLOR,
    )


# 8. VE QUAN CO
def draw_piece(draw, row, col, label, unsure, piece_font, use_han):
    if label == "trong":
        return

    x = X0 + col * CELL
    y = Y0 + row * CELL

    radius = 29

    # Bong quan
    draw.ellipse(
        (x - radius + 3, y - radius + 4,
         x + radius + 3, y + radius + 4),
        fill="#A17D50",
    )

    # Than quan
    draw.ellipse(
        (x - radius, y - radius,
         x + radius, y + radius),
        fill="#F6E5BC",
        outline="#765031",
        width=3,
    )

    # Vong trong
    draw.ellipse(
        (x - radius + 6, y - radius + 6,
         x + radius - 6, y + radius - 6),
        outline="#B68B58",
        width=2,
    )

    color = RED_COLOR if label.endswith("_do") else BLACK_COLOR

    text = (
        PIECE_CHARS[label]
        if use_han
        else PIECE_FALLBACK[label]
    )

    draw_centered_text(
        draw,
        (x, y - 2),
        text,
        piece_font,
        color,
    )

    # Vong vang bao vi tri AI chua chac chan
    if (row, col) in unsure:
        draw.ellipse(
            (x - radius - 4, y - radius - 4,
             x + radius + 4, y + radius + 4),
            outline="#E8A400",
            width=4,
        )


# 9. TAO ANH BAN CO AO
def create_virtual_board(board, unsure):
    image = Image.new(
        "RGB",
        (WIDTH, HEIGHT),
        color=BG_COLOR,
    )

    draw = ImageDraw.Draw(image)

    piece_font, small_font, use_han = load_fonts()

    draw_board(draw, small_font)

    for row in range(ROWS):
        for col in range(COLS):
            draw_piece(
                draw,
                row,
                col,
                board[row][col],
                unsure,
                piece_font,
                use_han,
            )

    return image


# 10. CHUONG TRINH CHINH

# 10. TIM FILE CSV MOI NHAT
def find_latest_csv():
    files = list(PREDICTION_DIR.glob("board_v[0-9]*.csv"))

    if not files:
        return None

    # Chon CSV duoc cap nhat gan nhat
    return max(files, key=lambda p: p.stat().st_mtime_ns)


# 11. CAP NHAT BAN CO AO
def update_virtual_board(csv_path):
    # Lay ten board tu ten CSV
    board_name = csv_path.stem

    # Doc du lieu 90 vi tri
    board, unsure = read_board_csv(csv_path)

    # Ve ban co ao bang code Ngay 34
    image = create_virtual_board(board, unsure)

    # Luu anh ket qua
    output_path = OUTPUT_DIR / f"{board_name}_virtual.png"
    image.save(output_path)

    # Chuyen PIL sang OpenCV
    frame = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR,
    )

    # Tinh so quan
    piece_count = sum(
        label != "trong"
        for row in board
        for label in row
    )

    print("\nBAN CO AO DA CAP NHAT")
    print(f"Board: {board_name}")
    print(f"So quan co: {piece_count}")
    print(f"So o trong: {ROWS * COLS - piece_count}")
    print(f"UNSURE: {len(unsure)}")
    print(f"Da luu: {output_path}")

    return frame


# 12. THEO DOI CSV VA TU DONG CAP NHAT
def main():
    print("KHOI DONG BAN CO TUONG AO")
    print("Dang theo doi ket qua AI...")
    print("Nhan Q hoac ESC de thoat.")

    window_name = "BAN CO TUONG AO"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_AUTOSIZE,
    )

    current_csv = None
    current_mtime = None
    current_frame = None

    while True:
        latest_csv = find_latest_csv()

        if latest_csv is not None:
            latest_mtime = latest_csv.stat().st_mtime_ns

            # Chi doc lai khi co ket qua moi
            if (
                latest_csv != current_csv
                or latest_mtime != current_mtime
            ):
                try:
                    new_frame = update_virtual_board(latest_csv)

                    current_frame = new_frame
                    current_csv = latest_csv
                    current_mtime = latest_mtime

                    cv2.imshow(window_name, current_frame)

                except Exception as e:
                    print(f"Chua the cap nhat CSV: {e}")

        # Giu cua so mo va kiem tra moi 500 ms
        key = cv2.waitKey(500) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break

        # Thoat neu nguoi dung dong cua so
        try:
            if cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE,
            ) < 1:
                break
        except cv2.error:
            break

    cv2.destroyAllWindows()


# 13. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
