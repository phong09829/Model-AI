# 1. CAU HINH MO PHONG ROBOT (MM, KHONG PHAI THONG SO ROBOT THAT)
import json
import math
from pathlib import Path


# Mat dat la goc Z = 0
GROUND_Z_MM = 0.0

# Do cao mat tren ban co so voi mat dat
BOARD_HEIGHT_MM = 12.0

# Chieu cao quan co
PIECE_HEIGHT_MM = 12.0

# Tam dau gap o giua quan co
PICK_Z_MM = BOARD_HEIGHT_MM + PIECE_HEIGHT_MM / 2

# Do cao di chuyen tren khong
SAFE_Z_MM = 350.0

# Khay quan bi an theo he toa do robot
CAPTURE_BIN_X_MM = 0.0
CAPTURE_BIN_Y_MM = 184.0

def _point(coordinates, key):
    data = coordinates[key]
    square = data["square"]
    robot = data["robot"]
    x = float(robot["x_mm"])
    y = float(robot["y_mm"])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Toa do robot khong hop le")
    return square, x, y


def _command(action, x=None, y=None, z=None, note=None):
    item = {"action": action}
    if x is not None:
        item["x_mm"] = round(x, 3)
    if y is not None:
        item["y_mm"] = round(y, 3)
    if z is not None:
        item["z_mm"] = round(z, 3)
    if note is not None:
        item["note"] = note
    return item


# 3. TAO CHUOI LENH NHAC MOT QUAN CO

def _pick_and_place(source_x, source_y, target_x, target_y, name):
    return [
        _command("MOVE_TO", source_x, source_y, SAFE_Z_MM, "Tiep can " + name),
        _command("GRIP_OPEN"),
        _command("MOVE_TO", source_x, source_y, PICK_Z_MM, "Ha dau gap"),
        _command("GRIP_CLOSE"),
        _command("MOVE_TO", source_x, source_y, SAFE_Z_MM, "Nang quan"),
        _command("MOVE_TO", target_x, target_y, SAFE_Z_MM, "Mang quan den dich"),
        _command("MOVE_TO", target_x, target_y, PICK_Z_MM, "Ha quan"),
        _command("GRIP_OPEN"),
        _command("MOVE_TO", target_x, target_y, SAFE_Z_MM, "Rut dau gap"),
    ]


# 4. TAO KE HOACH ROBOT TU NUOC DI DA DUOC XAC NHAN

def build_robot_plan(move, safe_z_mm=SAFE_Z_MM, pick_z_mm=PICK_Z_MM,
                     bin_x_mm=CAPTURE_BIN_X_MM, bin_y_mm=CAPTURE_BIN_Y_MM):
    if move.get("status") not in ("MOVE", "CAPTURE"):
        raise ValueError("Chi tao lenh cho nuoc di MOVE hoac CAPTURE")
    if not move.get("piece"):
        raise ValueError("Thieu ten quan di")
    coordinates = move["coordinates"]
    if coordinates.get("coordinate_mode") != "SIMULATION_NOT_CALIBRATED":
        raise ValueError("Chi chap nhan he toa do mo phong da biet")
    src_square, sx, sy = _point(coordinates, "from")
    dst_square, dx, dy = _point(coordinates, "to")
    if src_square == dst_square:
        raise ValueError("Nguon va dich trung nhau")
    params = (safe_z_mm, pick_z_mm, bin_x_mm, bin_y_mm)
    if not all(math.isfinite(float(value)) for value in params):
        raise ValueError("Thong so robot khong huu han")
    if safe_z_mm <= pick_z_mm or pick_z_mm < 0:
        raise ValueError("Can SAFE_Z > PICK_Z >= 0")

    kind = move["status"]
    captured = move.get("captured")
    if kind == "CAPTURE" and (not captured or captured == "trong"):
        raise ValueError("Nuoc an quan khong co thong tin quan bi an")
    if kind == "MOVE" and captured not in (None, "", "trong"):
        raise ValueError("Nuoc MOVE khong duoc co quan bi an")

    steps = []
    if kind == "CAPTURE":
        # Quan bi an dang nam tai o dich: chuyen ra khay TRUOC.
        steps.append(_command("BEGIN_CAPTURE_REMOVAL", note=captured))
        steps.extend(_pick_and_place(dx, dy, bin_x_mm, bin_y_mm, "quan bi an"))
        steps.append(_command("END_CAPTURE_REMOVAL"))

    steps.append(_command("BEGIN_PIECE_MOVE", note=move["piece"]))
    steps.extend(_pick_and_place(sx, sy, dx, dy, "quan dang di"))
    steps.append(_command("END_PIECE_MOVE"))

    return {
        "simulation_only": True,
        "units": "mm",
        "status": kind,
        "piece": move["piece"],
        "captured": captured if kind == "CAPTURE" else None,
        "from_square": src_square,
        "to_square": dst_square,
        "safe_z_mm": round(float(safe_z_mm), 3),
        "pick_z_mm": round(float(pick_z_mm), 3),
        "capture_bin": {"x_mm": round(float(bin_x_mm), 3),
                        "y_mm": round(float(bin_y_mm), 3)},
        "commands": steps,
    }


# 5. IN LENH MO PHONG KHONG DIEU KHIEN DONG CO

def print_robot_plan(plan):
    print("\n========== ROBOT SIMULATION ==========")
    print("Che do: SIMULATION ONLY - KHONG GUI LENH RA PHAN CUNG")
    print("Quan:", plan["piece"], "|", plan["from_square"], "->", plan["to_square"])
    if plan["status"] == "CAPTURE":
        print("An quan:", plan["captured"], "| Dua quan bi an ra khay truoc")
    for index, item in enumerate(plan["commands"], 1):
        pos = " ".join(f"{key}={item[key]:.3f}" for key in ("x_mm", "y_mm", "z_mm") if key in item)
        print(f"{index:02d}. {item['action']} {pos}".rstrip())
    print("ROBOT SIMULATION COMPLETED\n")


# 6. CHAY THU KHONG CAN CAMERA
if __name__ == "__main__":
    from board_coordinates import convert_move
    geometry = {"dx_mm": 325 / 8, "dy_mm": 368 / 9}
    normal = {
        "status": "MOVE", "piece": "xe_do", "captured": None,
        "coordinates": convert_move((9, 0), (8, 0), geometry, piece="xe_do")
    }
    capture = {
        "status": "CAPTURE", "piece": "phao_do", "captured": "ma_den",
        "coordinates": convert_move((7, 4), (2, 4), geometry, piece="phao_do")
    }
    for example in (normal, capture):
        print_robot_plan(build_robot_plan(example))
