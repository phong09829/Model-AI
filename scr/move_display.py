
# 1. IMPORT THU VIEN
import cv2
import numpy as np
import time 

# 2. CAU HINH GIAO DIEN
SIDEBAR_WIDTH = 440
FONT = cv2.FONT_HERSHEY_SIMPLEX


# 3. TEN CAC QUAN CO
PIECE_NAMES = {
    "tuong": "Tuong",
    "si": "Si",
    "tuong_voi": "Tuong voi",
    "ma": "Ma",
    "xe": "Xe",
    "phao": "Phao",
    "tot": "Tot",
}


def piece_name(label):
    if not label or label == "trong":
        return "Khong co"

    kind, color = label.rsplit("_", 1)

    return (
        f"{PIECE_NAMES.get(kind, kind)} "
        f"{'do' if color == 'do' else 'den'}"
    )


def position_name(position):
    if position is None:
        return "-"

    return f"r{position[0]:02d}_c{position[1]:02d}"


# 4. VE CHU LEN GIAO DIEN
def write_line(
    image,
    text,
    x,
    y,
    scale=0.56,
    color=(235, 235, 235),
    thickness=1
):
    cv2.putText(
        image,
        str(text),
        (x, y),
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )

def wrap_text(text, max_width, scale=0.50, thickness=1):
    words = str(text).split()
    lines = []
    current = ""

    for word in words:
        test = (current + " " + word).strip()

        width = cv2.getTextSize(
            test, FONT, scale, thickness
        )[0][0]

        if width <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines
# 5. TAO BANG THONG TIN NUOC DI
def get_visible_event(tracker):
    event = getattr(tracker, "last_event", None)
    event_at = getattr(tracker, "last_event_at", None)

    if event is None or event_at is None:
        return None

    if time.monotonic() - event_at >= 2.0: 
        return None

    return event
def create_move_sidebar(
    tracker,
    height,
    header_height=45
):
    panel = np.full(
        (
            height + header_height,
            SIDEBAR_WIDTH,
            3
        ),
        (37, 39, 43),
        dtype=np.uint8
    )

    write_line(
        panel,
        "THONG TIN NUOC DI",
        16, 31,
        0.68,
        (255, 255, 255),
        2
    )

    cv2.line(
        panel,
        (12, 45),
        (SIDEBAR_WIDTH - 12, 45),
        (105, 105, 105),
        1
    )
    # Lay trang thai
    status = str(tracker.status)

    if len(status) > 35:
        status = status[:32] + "..."

    # Canh bao mau do khi chieu Tuong hoac sai luat
    is_warning = (
        "CHIEU TUONG" in status
        or "SAI LUAT" in status
        or "CHUA GIAI CHIEU" in status
    )

    if "THANG" in status or "THUA" in status:
        status_color = (0, 0, 255)
    elif is_warning:
        status_color = (0, 0, 255)
    else:
        status_color = (235, 235, 235)

    
    # Lay trang thai day du, khong cat dau ...
    status = str(tracker.status)

    is_warning = (
        "CHIEU TUONG" in status
        or "SAI LUAT" in status
        or "CHUA GIAI CHIEU" in status
        or "THANG" in status
        or "THUA" in status
    )

    status_color = (
        (0, 0, 255)
        if is_warning
        else (235, 235, 235)
    )

    # Tang co chu trang thai
    status_scale = 0.68 if ("THANG" in status or "THUA" in status) else 0.60
    status_thickness = 2 if ("THANG" in status or "THUA" in status) else 2
    write_line(
        panel,
        status,
        16, 100,
        status_scale,
        status_color,
        status_thickness
    )

    # Hien thi ly do sai luat tren nhieu dong
    if "SAI LUAT" in status or "CHUA GIAI CHIEU" in status:
        reason = str(tracker.last_move)

        lines = wrap_text(
            reason,
            SIDEBAR_WIDTH - 32,
            0.50,
            1
        )

        for i, line in enumerate(lines):
            write_line(
                panel,
                line,
                16,
                132 + i * 23,
                0.50,
                (0, 165, 255),
                1
            )
    event = get_visible_event(tracker)

    # Hien thi nuoc di gan nhat
    if event is None:
        write_line(
            panel,
            "CHO NUOC DI TIEP THEO...",
            16, 166,
            0.49,
            (0, 220, 255)
        )

    else:
        action = (
            "AN QUAN"
            if event.get("status") == "CAPTURE"
            else "DI CHUYEN"
        )

        write_line(
            panel,
            action,
            16, 158,
            0.75,
            (100, 240, 140),
            2
        )

        write_line(
            panel,
            "Quan di: " + piece_name(
                event.get("piece")
            ),
            16, 205
        )

        write_line(
            panel,
            "Tu:  " + position_name(
                event.get("from")
            ),
            16, 243
        )

        write_line(
            panel,
            "Den: " + position_name(
                event.get("to")
            ),
            16, 281
        )

        # Hien thi quan bi an neu co
        if event.get("captured"):
            write_line(
                panel,
                "An: " + piece_name(
                    event["captured"]
                ),
                16, 322,
                0.57,
                (100, 220, 255)
            )
        else:
            write_line(
                panel,
                "Khong an quan",
                16, 322,
                0.55
            )

    cv2.line(
        panel,
        (12, 355),
        (SIDEBAR_WIDTH - 12, 355),
        (95, 95, 95),
        1
    )

    # Hien thi nam nuoc di gan nhat
    write_line(
        panel,
        "LICH SU 5 NUOC GAN NHAT",
        16, 390,
        0.56,
        (145, 205, 255)
    )

    events = list(
        getattr(tracker, "recent_moves", [])
    )[-5:]
    if not events:
        write_line(
            panel,
            "Chua co nuoc di hop le",
            16, 435,
            0.50,
            (0, 220, 255)
        )
    for i, item in enumerate(reversed(events)):
        y = 430 + 74 * i

        if y + 42 > height + header_height:
            break

        number = item.get(
            "move_number",
            "?"
        )

        short = (
            "AN"
            if item.get("status") == "CAPTURE"
            else "DI"
        )

        write_line(
            panel,
            f"{number}: {short} - "
            + piece_name(item.get("piece")),
            16, y,
            0.52
        )

        write_line(
            panel,
            position_name(item.get("from"))
            + " -> "
            + position_name(item.get("to")),
            28, y + 27,
            0.49,
            (190, 220, 190)
        )

    return panel


# 6. DANH DAU NUOC DI TREN BAN CO AO
def highlight_last_move(frame, tracker):
    event = get_visible_event(tracker)

    if frame is None or event is None:
        return frame

    output = frame.copy()

    source = event.get("from")
    destination = event.get("to")

    if source is None or destination is None:
        return output

    # Lay toa do tu virtual_board.py
    def xy(position):
        row, col = position

        return (
            96 + col * 76,
            108 + row * 76
        )

    src = xy(source)
    dst = xy(destination)

    # Ve vong cam tai o nguon
    cv2.circle(
        output,
        src,
        34,
        (255, 170, 0),
        5,
        cv2.LINE_AA
    )

    # Ve vong xanh tai o dich
    cv2.circle(
        output,
        dst,
        34,
        (60, 220, 60),
        5,
        cv2.LINE_AA
    )

    # Ve mui ten chi huong di
    cv2.arrowedLine(
        output,
        src,
        dst,
        (20, 185, 245),
        3,
        cv2.LINE_AA,
        tipLength=0.04
    )

    return output
