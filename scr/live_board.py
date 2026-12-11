
# 1. IMPORT THU VIEN
from pathlib import Path
import cv2
import numpy as np

import virtual_board as vb


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]

RAW_DIR = BASE / "data" / "raw"
PREDICTION_DIR = BASE / "runs" / "predictions"

RAW_DIR.mkdir(parents=True, exist_ok=True)

# Camera DroidCam da kiem tra thanh cong
CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF

# Xoay camera cho ban co dung doc
# 0 = khong xoay
# 1 = xoay 90 do theo chieu kim dong ho
# 2 = xoay 90 do nguoc chieu kim dong ho
# 3 = xoay 180 do
ROTATE_MODE = 1

# ID bat dau cho anh chup truc tiep
FIRST_BOARD_ID = 136

WINDOW_NAME = "CAMERA VA BAN CO TUONG AO"

PANEL_WIDTH = 600
PANEL_HEIGHT = 720
HEADER_HEIGHT = 48

FONT = cv2.FONT_HERSHEY_SIMPLEX


# 3. XOAY ANH CAMERA
def rotate_frame(frame):
    if ROTATE_MODE == 1:
        return cv2.rotate(
            frame, cv2.ROTATE_90_CLOCKWISE
        )

    if ROTATE_MODE == 2:
        return cv2.rotate(
            frame, cv2.ROTATE_90_COUNTERCLOCKWISE
        )

    if ROTATE_MODE == 3:
        return cv2.rotate(
            frame, cv2.ROTATE_180
        )

    return frame


# 4. TIM CSV AI MOI NHAT
def find_latest_csv():
    files = list(
        PREDICTION_DIR.glob("board_v[0-9]*.csv")
    )

    if not files:
        return None

    return max(
        files,
        key=lambda p: p.stat().st_mtime_ns
    )


# 5. CO ANH VAO KHUNG
def fit_image(image, width, height):
    result = np.full(
        (height, width, 3),
        (42, 42, 42),
        dtype=np.uint8
    )

    h, w = image.shape[:2]

    scale = min(width / w, height / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    x = (width - new_w) // 2
    y = (height - new_h) // 2

    result[y:y + new_h, x:x + new_w] = resized

    return result


# 6. TAO KHUNG HIEN THI
def make_panel(image, title):
    panel = np.full(
        (
            PANEL_HEIGHT + HEADER_HEIGHT,
            PANEL_WIDTH,
            3
        ),
        (35, 35, 35),
        dtype=np.uint8
    )

    cv2.putText(
        panel,
        title,
        (20, 32),
        FONT,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    panel[HEADER_HEIGHT:, :] = fit_image(
        image, PANEL_WIDTH, PANEL_HEIGHT
    )

    return panel


# 7. DOC CSV VA VE BAN CO AO
def load_virtual_board(csv_path):
    board, unsure = vb.read_board_csv(csv_path)

    image = vb.create_virtual_board(
        board, unsure
    )

    frame = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

    print(f"\nBAN CO AO CAP NHAT: {csv_path.name}")
    print(f"UNSURE: {len(unsure)}")

    return frame


# 8. TIM TEN ANH MOI, KHONG GHI DE ANH CU
def next_capture_path():
    board_id = FIRST_BOARD_ID

    while True:
        path = RAW_DIR / f"board_v{board_id}.png"

        if not path.exists():
            return board_id, path

        board_id += 1


# 9. LUU FRAME CAMERA
def save_camera_frame(frame):
    board_id, path = next_capture_path()

    success = cv2.imwrite(str(path), frame)

    if success:
        print("\nCHUP ANH THANH CONG")
        print(f"BOARD_ID = {board_id}")
        print(f"Da luu: {path}")
        print(f"Kich thuoc: {frame.shape[1]} x {frame.shape[0]}")
    else:
        print("LOI: KHONG LUU DUOC ANH!")

    return board_id if success else None


# 10. MO CAMERA DROIDCAM
def open_camera():
    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        BACKEND
    )

    if not camera.isOpened():
        print("KHONG MO DUOC CAMERA DROIDCAM!")
        return None

    print("DA KET NOI CAMERA DROIDCAM")
    return camera


# 11. CHUONG TRINH CHINH
def main():
    print("=" * 45)
    print("NGAY 38 - KIEM TRA VIDEO DROIDCAM")
    print("=" * 45)

    print("Nhan S de chup frame camera")
    print("Nhan Q hoac ESC de thoat")

    camera = open_camera()

    if camera is None:
        return

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        PANEL_WIDTH * 2,
        PANEL_HEIGHT + HEADER_HEIGHT
    )

    virtual_frame = np.full(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        (50, 50, 50),
        dtype=np.uint8
    )

    cv2.putText(
        virtual_frame,
        "CHUA CO DU LIEU CSV",
        (100, PANEL_HEIGHT // 2),
        FONT,
        0.6,
        (255, 255, 255),
        2
    )

    current_csv = None
    current_mtime = None

    try:
        while True:
            # 11.1. Lay frame truc tiep tu DroidCam
            ok, raw_frame = camera.read()

            if not ok or raw_frame is None:
                print("KHONG DOC DUOC FRAME!")
                break

            # 11.2. Xoay anh cho ban co dung huong
            camera_frame = rotate_frame(raw_frame)

            # 11.3. Cap nhat ban co ao tu CSV
            latest_csv = find_latest_csv()

            if latest_csv is not None:
                try:
                    mtime = latest_csv.stat().st_mtime_ns

                    if (
                        latest_csv != current_csv
                        or mtime != current_mtime
                    ):
                        new_frame = load_virtual_board(
                            latest_csv
                        )

                        virtual_frame = new_frame
                        current_csv = latest_csv
                        current_mtime = mtime

                except Exception as e:
                    print(f"Chua doc duoc CSV: {e}")

            # 11.4. Ghep video va ban co ao
            left_panel = make_panel(
                camera_frame,
                "CAMERA DROIDCAM - S: CHUP ANH"
            )

            board_name = (
                current_csv.stem
                if current_csv is not None
                else "CHUA CO CSV"
            )

            right_panel = make_panel(
                virtual_frame,
                f"BAN CO AO - {board_name}"
            )

            combined = np.hstack(
                (left_panel, right_panel)
            )

            cv2.imshow(WINDOW_NAME, combined)

            # 11.5. Doc phim
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("s"), ord("S")):
                save_camera_frame(camera_frame.copy())

            elif key in (ord("q"), ord("Q"), 27):
                break

            # 11.6. Thoat neu dong cua so
            try:
                if cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("DA DONG CAMERA.")


# 12. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
