
# 1. IMPORT THU VIEN
import argparse
import csv
import json
import math
from pathlib import Path


# 2. CAU HINH
ROWS = 10
COLS = 9

BASE = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    BASE / "configs" / "board_calibrated.json"
)


# 3. DOC HE TOA DO BAN CO DA HIEU CHUAN
def load_board_geometry(config_path=CONFIG_PATH):

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Khong tim thay cau hinh ban co: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    coord = config.get("coordinate_system", {})

    if (
        coord.get("origin"),
        coord.get("x_direction"),
        coord.get("y_direction")
    ) != ("top_left", "right", "down"):

        raise ValueError(
            "He toa do phai la: top_left, right, down"
        )

    if coord.get("extra_rotation", False):
        raise ValueError(
            "Cau hinh dang bat extra_rotation"
        )

    if (
        int(coord.get("rows", 0)) != ROWS
        or int(coord.get("cols", 0)) != COLS
    ):
        raise ValueError(
            "Ban co phai co 10 hang, 9 cot"
        )

    dx = float(config["spacing_x_mm"])
    dy = float(config["spacing_y_mm"])

    if (
        not math.isfinite(dx)
        or not math.isfinite(dy)
        or dx <= 0
        or dy <= 0
    ):
        raise ValueError(
            "spacing_x_mm va spacing_y_mm phai duong"
        )

    return {
        "dx_mm": dx,
        "dy_mm": dy,
        "width_mm": dx * 8,
        "height_mm": dy * 9
    }


# 4. CHUYEN MA O THANH HANG COT
def parse_square(square):

    if isinstance(square, str):

        import re

        match = re.fullmatch(
            r"r(\d{2})_c(\d{2})",
            square.strip()
        )

        if not match:
            raise ValueError(
                f"Ma o sai: {square}"
            )

        row, col = map(int, match.groups())

    elif (
        isinstance(square, (tuple, list))
        and len(square) == 2
    ):

        row, col = square

        if type(row) is not int or type(col) is not int:
            raise ValueError(
                "Hang va cot phai la so nguyen"
            )

    else:
        raise ValueError(
            "Vi tri phai la (row, col) hoac rXX_cYY"
        )

    if not (
        0 <= row < ROWS
        and 0 <= col < COLS
    ):
        raise ValueError(
            f"O nam ngoai ban co: ({row}, {col})"
        )

    return row, col


# 5. CHUYEN VI TRI SANG TOA DO BAN CO MM
def square_to_board_mm(square, geometry):

    row, col = parse_square(square)

    x_mm = col * geometry["dx_mm"]
    y_mm = row * geometry["dy_mm"]

    return {
        "row": row,
        "col": col,
        "square": f"r{row:02d}_c{col:02d}",
        "x_mm": round(x_mm, 3),
        "y_mm": round(y_mm, 3)
    }


# 6. CHUYEN TOA DO BAN CO SANG ROBOT GIA LAP
def board_to_robot_mm(
    x_mm,
    y_mm,
    origin_x_mm=0.0,
    origin_y_mm=0.0,
    angle_deg=0.0
):

    # Kiem tra tham so toa do
    for name, value in (
        ("origin_x_mm", origin_x_mm),
        ("origin_y_mm", origin_y_mm),
        ("angle_deg", angle_deg)
    ):

        if not math.isfinite(value):
            raise ValueError(
                f"{name} khong huu han"
            )

    # Chuyen goc sang radian
    angle = math.radians(angle_deg)

    # Xoay va tinh tien he toa do
    x_robot = (
        origin_x_mm
        + x_mm * math.cos(angle)
        - y_mm * math.sin(angle)
    )

    y_robot = (
        origin_y_mm
        + x_mm * math.sin(angle)
        + y_mm * math.cos(angle)
    )

    return {
        "x_mm": round(x_robot, 3),
        "y_mm": round(y_robot, 3)
    }


# 7. CHUYEN MOT GIAO DIEM SANG TOA DO ROBOT
def square_to_robot_mm(
    square,
    geometry,
    origin_x_mm=0.0,
    origin_y_mm=0.0,
    angle_deg=0.0
):

    point = square_to_board_mm(
        square,
        geometry
    )

    robot = board_to_robot_mm(
        point["x_mm"],
        point["y_mm"],
        origin_x_mm,
        origin_y_mm,
        angle_deg
    )

    return {
        "square": point["square"],
        "board": {
            "x_mm": point["x_mm"],
            "y_mm": point["y_mm"]
        },
        "robot": robot
    }


# 8. CHUYEN TOA DO MOT NUOC DI
def convert_move(
    source,
    destination,
    geometry,
    piece=None,
    origin_x_mm=0.0,
    origin_y_mm=0.0,
    angle_deg=0.0
):

    # Khong cho phep nguon va dich trung nhau
    if parse_square(source) == parse_square(destination):
        raise ValueError(
            "O nguon va o dich phai khac nhau"
        )

    # Lay toa do nguon
    source_point = square_to_robot_mm(
        source,
        geometry,
        origin_x_mm,
        origin_y_mm,
        angle_deg
    )

    # Lay toa do dich
    destination_point = square_to_robot_mm(
        destination,
        geometry,
        origin_x_mm,
        origin_y_mm,
        angle_deg
    )

    return {
        "piece": piece,
        "from": source_point,
        "to": destination_point,
        "coordinate_mode": "SIMULATION_NOT_CALIBRATED",
        "units": "mm"
    }


# 9. XUAT TOA DO 90 GIAO DIEM RA CSV
def export_grid_csv(
    path,
    geometry,
    origin_x_mm=0.0,
    origin_y_mm=0.0,
    angle_deg=0.0
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "square",
            "row",
            "col",
            "board_x_mm",
            "board_y_mm",
            "robot_x_mm",
            "robot_y_mm"
        ])

        for row in range(ROWS):
            for col in range(COLS):

                point = square_to_robot_mm(
                    (row, col),
                    geometry,
                    origin_x_mm,
                    origin_y_mm,
                    angle_deg
                )

                writer.writerow([
                    point["square"],
                    row,
                    col,
                    point["board"]["x_mm"],
                    point["board"]["y_mm"],
                    point["robot"]["x_mm"],
                    point["robot"]["y_mm"]
                ])

    return path


# 10. CHUONG TRINH CHINH
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Chuyen toa do ban co sang robot"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=BASE / "runs" / "robot" / "board_coordinates_90.csv"
    )

    parser.add_argument(
        "--from-square",
        default="r09_c00"
    )

    parser.add_argument(
        "--to-square",
        default="r08_c00"
    )

    parser.add_argument(
        "--piece",
        default="xe_do"
    )

    parser.add_argument(
        "--origin-x",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--origin-y",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--angle",
        type=float,
        default=0.0
    )

    args = parser.parse_args()

    # Doc cau hinh ban co
    geometry = load_board_geometry(
        args.config
    )

    # Xuat CSV 90 giao diem
    csv_path = export_grid_csv(
        args.csv,
        geometry,
        args.origin_x,
        args.origin_y,
        args.angle
    )

    # Tao nuoc di gia lap
    move = convert_move(
        args.from_square,
        args.to_square,
        geometry,
        args.piece,
        args.origin_x,
        args.origin_y,
        args.angle
    )

    print(
        "GEOMETRY:",
        json.dumps(
            geometry,
            ensure_ascii=False
        )
    )

    print(
        "DA XUAT 90 O:",
        csv_path
    )

    print(
        "NUOC DI GIA LAP:",
        json.dumps(
            move,
            ensure_ascii=False,
            indent=2
        )
    )
