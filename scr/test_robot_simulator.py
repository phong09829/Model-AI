# KIEM TRA CHI XUAT TOA DO GAP VA DAT THEO ROBOT
from board_coordinates import convert_move
from robot_simulator import build_robot_plan

GEOMETRY = {"dx_mm": 325 / 8, "dy_mm": 368 / 9}


def make_move(status="MOVE", captured=None):
    move = {
        "status": status,
        "piece": "phao_do",
        "captured": captured,
        "coordinates": convert_move(
            (7, 4), (2, 4), GEOMETRY, piece="phao_do",
            origin_x_mm=180.0, origin_y_mm=-184.0,
        ),
    }
    for endpoint in ("from", "to"):
        robot = move["coordinates"][endpoint]["robot"]
        robot["y_mm"] = round(-robot["y_mm"], 3)
    return move


def must_fail(data):
    try:
        build_robot_plan(data)
    except (ValueError, KeyError, TypeError):
        return
    raise AssertionError("Du lieu sai ma van duoc chap nhan")


def run_tests():
    plan = build_robot_plan(make_move())
    assert [x["action"] for x in plan["commands"]] == ["PICK", "PLACE"]
    assert plan["commands"][0] == {"action": "PICK", "x_mm": 342.5, "y_mm": round(184 - 7 * 368 / 9, 3), "z_mm": 18.0}
    assert plan["commands"][1]["y_mm"] == round(184 - 2 * 368 / 9, 3)
    assert plan["safe_z_mm"] == 350.0
    print("[PASS] Hai toa do GAP va DAT theo robot")

    plan = build_robot_plan(make_move("CAPTURE", "ma_den"))
    assert [x["action"] for x in plan["commands"]] == ["PICK", "PLACE", "PICK", "PLACE"]
    assert plan["commands"][1]["x_mm"] == 100.0
    assert plan["commands"][1]["y_mm"] == 0.0
    print("[PASS] An quan: dua quan bi an ve khay truoc")

    custom = build_robot_plan(make_move(), safe_z_mm=400, pick_z_mm=22)
    assert custom["commands"][0]["z_mm"] == 22
    assert custom["safe_z_mm"] == 400
    print("[PASS] Thay doi Z theo tham so")

    for status in ("REVIEW", "ILLEGAL", "WRONG_TURN", "NO_CHANGE"):
        must_fail(make_move(status))
    must_fail(make_move("CAPTURE", None))
    must_fail(make_move("MOVE", "ma_den"))
    invalid = make_move()
    invalid["coordinates"]["to"]["robot"]["x_mm"] = float("nan")
    must_fail(invalid)
    print("[PASS] Tu choi du lieu khong hop le")
    print("\nHOAN THANH KIEM THU")


if __name__ == "__main__":
    run_tests()
