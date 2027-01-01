
# 1. IMPORT THU VIEN
import csv
import json
import tempfile
from pathlib import Path

from board_coordinates import (
    load_board_geometry,
    parse_square,
    square_to_board_mm,
    square_to_robot_mm,
    convert_move,
    export_grid_csv
)


# 2. TAO CAU HINH BAN CO GIA LAP
with tempfile.TemporaryDirectory() as folder:

    folder = Path(folder)

    config = folder / "board_calibrated.json"

    config.write_text(
        json.dumps({
            "coordinate_system": {
                "origin": "top_left",
                "x_direction": "right",
                "y_direction": "down",
                "rows": 10,
                "cols": 9,
                "extra_rotation": False
            },
            "spacing_x_mm": 325 / 8,
            "spacing_y_mm": 368 / 9
        }),
        encoding="utf-8"
    )

    geometry = load_board_geometry(config)

    # 3. KIEM TRA GOC TREN TRAI
    point = square_to_board_mm(
        "r00_c00",
        geometry
    )

    assert point["x_mm"] == 0.0
    assert point["y_mm"] == 0.0

    print("[PASS] GOC TREN TRAI")


    # 4. KIEM TRA GOC TREN PHAI
    point = square_to_board_mm(
        "r00_c08",
        geometry
    )

    assert point["x_mm"] == 325.0
    assert point["y_mm"] == 0.0

    print("[PASS] GOC TREN PHAI")


    # 5. KIEM TRA GOC DUOI TRAI
    point = square_to_board_mm(
        "r09_c00",
        geometry
    )

    assert point["x_mm"] == 0.0
    assert point["y_mm"] == 368.0

    print("[PASS] GOC DUOI TRAI")


    # 6. KIEM TRA GOC DUOI PHAI
    point = square_to_board_mm(
        "r09_c08",
        geometry
    )

    assert point["x_mm"] == 325.0
    assert point["y_mm"] == 368.0

    print("[PASS] GOC DUOI PHAI")


    # 7. KIEM TRA TOA DO GIAO DIEM
    point = square_to_board_mm(
        (8, 0),
        geometry
    )

    assert point["y_mm"] == 327.111

    print("[PASS] TOA DO GIAO DIEM")


    # 8. KIEM TRA TINH TIEN
    point = square_to_robot_mm(
        (0, 8),
        geometry,
        origin_x_mm=100,
        origin_y_mm=200
    )

    assert point["robot"] == {
        "x_mm": 425.0,
        "y_mm": 200.0
    }

    print("[PASS] TINH TIEN TOA DO")


    # 9. KIEM TRA XOAY 90 DO
    point = square_to_robot_mm(
        (0, 8),
        geometry,
        angle_deg=90
    )

    assert point["robot"] == {
        "x_mm": 0.0,
        "y_mm": 325.0
    }

    print("[PASS] XOAY TOA DO")


    # 10. KIEM TRA NUOC DI GIA LAP
    move = convert_move(
        "r09_c00",
        "r08_c00",
        geometry,
        piece="xe_do"
    )

    assert move["from"]["board"] == {
        "x_mm": 0.0,
        "y_mm": 368.0
    }

    assert move["to"]["board"] == {
        "x_mm": 0.0,
        "y_mm": 327.111
    }

    print("[PASS] NUOC DI GIA LAP")


    # 11. KIEM TRA VI TRI KHONG HOP LE
    invalid_squares = [
        "r10_c00",
        "r00_c09",
        "r-1_c00",
        "bad",
        (10, 0)
    ]

    for square in invalid_squares:

        try:
            parse_square(square)

        except ValueError:
            pass

        else:
            raise AssertionError(
                f"Khong chan vi tri sai: {square}"
            )

    print("[PASS] CHAN TOA DO NGOAI BAN CO")


    # 12. KIEM TRA NGUON TRUNG DICH
    try:
        convert_move(
            "r01_c01",
            "r01_c01",
            geometry
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Khong chan nguon trung dich"
        )

    print("[PASS] CHAN NGUON TRUNG DICH")


    # 13. KIEM TRA XUAT CSV
    csv_path = export_grid_csv(
        folder / "grid.csv",
        geometry
    )

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    assert len(rows) == 90

    assert rows[0]["square"] == "r00_c00"
    assert rows[-1]["square"] == "r09_c08"

    print("[PASS] XUAT CSV 90 GIAO DIEM")


    print(
        "\nHOAN THANH KIEM THU TOA DO BAN CO"
    )
