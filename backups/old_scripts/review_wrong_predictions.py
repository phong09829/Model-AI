

import csv
import os
import sys
from pathlib import Path

# Sua duong dan Tcl/Tk cho Python tren Windows
PYTHON_DIR = Path(sys.base_prefix)

os.environ["TCL_LIBRARY"] = str(
    PYTHON_DIR / "tcl" / "tcl8.6"
)

os.environ["TK_LIBRARY"] = str(
    PYTHON_DIR / "tcl" / "tk8.6"
)

import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

# ==========================
# 1. DUONG DAN
# ==========================
BASE = Path(__file__).resolve().parent.parent

EVAL_DIR = BASE / "runs/evaluation"

INPUT_CSV = EVAL_DIR / "wrong_predictions.csv"
OUTPUT_CSV = EVAL_DIR / "review_results.csv"

STATUSES = {
    "1": "anh_hop_le_ai_sai",
    "2": "nghi_nhan_sai",
    "3": "crop_kem",
    "4": "chua_xac_dinh"
}

STATUS_NAMES = {
    "anh_hop_le_ai_sai": "Anh hop le - AI nhan sai",
    "nghi_nhan_sai": "Nghi ngo nhan sai",
    "crop_kem": "Anh crop kem",
    "chua_xac_dinh": "Chua xac dinh",
    "": "Chua kiem tra"
}

FIELDS = [
    "image_path",
    "true_class",
    "predicted_class",
    "confidence",
    "review_status",
    "note"
]

# ==========================
# 2. DOC DANH SACH ANH SAI
# ==========================
if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Khong tim thay: {INPUT_CSV}"
    )

with open(
    INPUT_CSV,
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise RuntimeError("Danh sach anh sai dang rong!")

required = {
    "image_path",
    "true_class",
    "predicted_class",
    "confidence"
}

if not required.issubset(rows[0]):
    raise RuntimeError("File CSV thieu cot!")

for row in rows:
    row["review_status"] = ""
    row["note"] = ""

# ==========================
# 3. KHOI PHUC KET QUA CU
# ==========================
if OUTPUT_CSV.exists():
    with open(
        OUTPUT_CSV,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        old_rows = list(csv.DictReader(f))

    old_results = {
        row["image_path"]: row
        for row in old_rows
    }

    for row in rows:
        old = old_results.get(row["image_path"])

        if old:
            status = old.get("review_status", "")

            if status in STATUS_NAMES:
                row["review_status"] = status

            row["note"] = old.get("note", "")

# ==========================
# 4. HAM LUU KET QUA
# ==========================
def save_results():
    temp_path = OUTPUT_CSV.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()

        for row in rows:
            writer.writerow({
                field: row.get(field, "")
                for field in FIELDS
            })

    temp_path.replace(OUTPUT_CSV)


# ==========================
# 5. TAO CUA SO
# ==========================
root = tk.Tk()
root.title("Kiem tra anh AI du doan sai")
root.geometry("760x700")

index = 0
photo_ref = None

title_label = tk.Label(
    root,
    font=("Arial", 17, "bold")
)
title_label.pack(pady=10)

info_label = tk.Label(
    root,
    font=("Arial", 12),
    justify="center"
)
info_label.pack(pady=5)

image_label = tk.Label(root)
image_label.pack(pady=10)

status_label = tk.Label(
    root,
    font=("Arial", 12, "bold")
)
status_label.pack(pady=5)

progress_label = tk.Label(
    root,
    font=("Arial", 11)
)
progress_label.pack(pady=5)

tk.Label(
    root,
    text="Ghi chu (neu can):",
    font=("Arial", 11)
).pack(pady=(10, 3))

note_var = tk.StringVar()

note_entry = tk.Entry(
    root,
    textvariable=note_var,
    width=75,
    font=("Arial", 11)
)
note_entry.pack(pady=5)


def resolve_image_path(path_text):
    path = Path(path_text)

    if path.exists():
        return path

    if not path.is_absolute():
        candidate = BASE / path

        if candidate.exists():
            return candidate

    return path


# ==========================
# 6. HIEN THI ANH
# ==========================
def show_image():
    global photo_ref

    row = rows[index]

    image_path = resolve_image_path(
        row["image_path"]
    )

    title_label.config(
        text=f"Anh {index + 1}/{len(rows)}"
    )

    info_label.config(
        text=(
            f"Nhan that: {row['true_class']}\n"
            f"AI du doan: {row['predicted_class']}\n"
            f"Do tin cay: "
            f"{float(row['confidence']) * 100:.1f}%"
        )
    )

    try:
        with Image.open(image_path) as img:
            img = img.resize(
                (280, 280),
                Image.Resampling.NEAREST
            )

            photo_ref = ImageTk.PhotoImage(img)

        image_label.config(
            image=photo_ref,
            text=""
        )

    except (OSError, ValueError):
        photo_ref = None
        image_label.config(
            image="",
            text=f"Khong mo duoc anh:\n{image_path}"
        )

    status = row["review_status"]

    status_label.config(
        text="Trang thai: " + STATUS_NAMES[status]
    )

    checked = sum(
        bool(r["review_status"])
        for r in rows
    )

    progress_label.config(
        text=(
            f"Da danh gia: {checked}/{len(rows)}"
        )
    )

    note_var.set(row["note"])


# ==========================
# 7. LUU GHI CHU
# ==========================
def save_note():
    rows[index]["note"] = note_var.get().strip()
    save_results()


# ==========================
# 8. DANH DAU TRANG THAI
# ==========================
def mark_status(key):
    rows[index]["review_status"] = STATUSES[key]
    rows[index]["note"] = note_var.get().strip()

    save_results()

    if index < len(rows) - 1:
        go_next()
    else:
        show_image()
        messagebox.showinfo(
            "Hoan thanh",
            "Da den anh cuoi cung. "
            "Kiem tra tien do truoc khi dong."
        )


# ==========================
# 9. DIEU HUONG
# ==========================
def go_next():
    global index

    save_note()

    if index < len(rows) - 1:
        index += 1

    show_image()


def go_previous():
    global index

    save_note()

    if index > 0:
        index -= 1

    show_image()


def first_unreviewed():
    global index

    save_note()

    for i, row in enumerate(rows):
        if not row["review_status"]:
            index = i
            show_image()
            return

    messagebox.showinfo(
        "Thong bao",
        "Tat ca anh da duoc danh dau!"
    )


# ==========================
# 10. CAC NUT BAM
# ==========================
button_frame = tk.Frame(root)
button_frame.pack(pady=10)

button_texts = [
    ("1 - Anh hop le, AI sai", "1"),
    ("2 - Nghi nhan sai", "2"),
    ("3 - Crop kem", "3"),
    ("4 - Chua xac dinh", "4")
]

for label, key in button_texts:
    tk.Button(
        button_frame,
        text=label,
        width=25,
        command=lambda k=key: mark_status(k)
    ).pack(pady=3)

nav_frame = tk.Frame(root)
nav_frame.pack(pady=8)

tk.Button(
    nav_frame,
    text="<< Anh truoc",
    command=go_previous,
    width=15
).pack(side="left", padx=5)

tk.Button(
    nav_frame,
    text="Anh tiep >>",
    command=go_next,
    width=15
).pack(side="left", padx=5)

tk.Button(
    root,
    text="Den anh chua kiem tra",
    command=first_unreviewed,
    width=28
).pack(pady=3)

tk.Button(
    root,
    text="Luu ghi chu",
    command=save_note,
    width=20
).pack(pady=3)


# ==========================
# 11. PHIM TAT
# ==========================
def on_key(event):
    # Khong chiem phim khi dang nhap ghi chu
    if root.focus_get() == note_entry:
        return

    if event.char in STATUSES:
        mark_status(event.char)

    elif event.keysym == "Left":
        go_previous()

    elif event.keysym == "Right":
        go_next()


root.bind("<Key>", on_key)


# ==========================
# 12. DONG CHUONG TRINH
# ==========================
def on_close():
    save_note()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)

save_results()
show_image()
root.mainloop()
