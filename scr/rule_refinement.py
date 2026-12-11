
# 1. IMPORT THU VIEN
import argparse
import csv
from collections import Counter
from pathlib import Path

from board_rules import (
    COLS,
    ROWS,
    MAX_PIECES,
    VALID_LABELS,
    POSITION_RULES,
    is_valid_pawn_position,
)


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]
PREDICTION_DIR = BASE / "runs" / "predictions"

MIN_SUGGEST_PROB = 0.15
MIN_SUGGEST_RATIO = 0.25

FIELDNAMES = [
    "row",
    "col",
    "original_label",
    "original_confidence",
    "original_status",
    "rule_status",
    "top1_label",
    "top1_prob",
    "top1_rule",
    "top2_label",
    "top2_prob",
    "top2_rule",
    "top3_label",
    "top3_prob",
    "top3_rule",
    "suggested_label",
    "suggested_probability",
    "note",
]


# 3. DOC DU LIEU TOP 3
def read_top3_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []
    seen = set()

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "row",
            "col",
            "label",
            "confidence",
            "status",
            "top1_label",
            "top1_prob",
            "top2_label",
            "top2_prob",
            "top3_label",
            "top3_prob",
        }

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "File Top 3 thieu cot bat buoc"
            )

        for item in reader:
            row = int(item["row"])
            col = int(item["col"])

            if not (
                0 <= row < ROWS
                and 0 <= col < COLS
            ):
                raise ValueError(
                    f"Vi tri ngoai ban co: {row}, {col}"
                )

            position = (row, col)

            if position in seen:
                raise ValueError(
                    f"Vi tri bi lap: {position}"
                )

            seen.add(position)

            candidates = []

            for rank in range(1, 4):
                label = item[
                    f"top{rank}_label"
                ].strip().lower()

                prob = float(
                    item[f"top{rank}_prob"]
                )

                if not 0.0 <= prob <= 1.0:
                    raise ValueError(
                        f"Xac suat khong hop le: {prob}"
                    )

                candidates.append(
                    (label, prob)
                )

            records.append({
                "row": row,
                "col": col,
                "label": item["label"].strip().lower(),
                "confidence": float(
                    item["confidence"]
                ),
                "status": item["status"].strip().upper(),
                "candidates": candidates,
            })

    if len(records) != ROWS * COLS:
        raise ValueError(
            f"Can 90 vi tri, hien co {len(records)}"
        )

    return sorted(
        records,
        key=lambda x: (x["row"], x["col"])
    )


# 4. DEM SO QUAN TREN BAN
def count_pieces(records):
    counts = Counter()

    for item in records:
        label = item["label"]

        if label != "trong":
            counts[label] += 1

    return counts


# 5. KIEM TRA VI TRI THEO LUAT
def check_position(label, row, col):
    if label not in VALID_LABELS:
        return False, "NHAN_KHONG_HOP_LE"

    if label == "trong":
        return True, "HOP_LE"

    if label in POSITION_RULES:
        if (row, col) not in POSITION_RULES[label]:
            return False, "SAI_VI_TRI"

    # Khong ep kiem tra vi tri Tot trong che do
    # sap xep quan bang tay.

    return True, "HOP_LE"


# 6. KIEM TRA GIOI HAN SO LUONG
def check_quantity(label, current_label, counts):
    if label == "trong":
        return True, "HOP_LE"

    parts = label.rsplit("_", 1)

    if len(parts) != 2:
        return False, "NHAN_KHONG_HOP_LE"

    piece, color = parts

    if color not in ("do", "den"):
        return False, "NHAN_KHONG_HOP_LE"

    if piece not in MAX_PIECES:
        return False, "NHAN_KHONG_HOP_LE"

    # Thu thay nhan tai mot o.
    # Tru nhan cu, sau do cong nhan moi.
    count = counts[label]

    if label != current_label:
        count += 1

    if count > MAX_PIECES[piece]:
        return False, "VUOT_SO_LUONG"

    return True, "HOP_LE"


# 7. DANH GIA MOT NHAN
def evaluate_candidate(
    label,
    row,
    col,
    current_label,
    counts
):
    valid_position, position_reason = (
        check_position(label, row, col)
    )

    if not valid_position:
        return False, position_reason

    valid_quantity, quantity_reason = (
        check_quantity(
            label,
            current_label,
            counts
        )
    )

    if not valid_quantity:
        return False, quantity_reason

    return True, "HOP_LE"


# 8. PHAN TICH MOT VI TRI
def analyze_cell(item, counts):
    row = item["row"]
    col = item["col"]

    current_label = item["label"]
    current_prob = item["confidence"]

    valid_top1, reason_top1 = evaluate_candidate(
        current_label,
        row,
        col,
        current_label,
        counts
    )

    evaluated = []

    for label, prob in item["candidates"]:
        valid, reason = evaluate_candidate(
            label,
            row,
            col,
            current_label,
            counts
        )

        evaluated.append({
            "label": label,
            "prob": prob,
            "valid": valid,
            "reason": reason,
        })

    suggested_label = ""
    suggested_probability = ""
    note = ""

    if not valid_top1:
        rule_status = "RULE_VIOLATION"

        alternatives = [
            candidate
            for candidate in evaluated[1:]
            if candidate["valid"]
            and candidate["prob"] >= MIN_SUGGEST_PROB
            and candidate["prob"] >= (
                current_prob * MIN_SUGGEST_RATIO
            )
        ]

        if alternatives:
            best = max(
                alternatives,
                key=lambda x: x["prob"]
            )

            suggested_label = best["label"]
            suggested_probability = round(
                best["prob"],
                6
            )

            note = (
                "GOI_Y_CAN_XAC_NHAN"
                f" | {reason_top1}"
            )

        else:
            note = (
                "KHONG_DU_CAN_CU_THAY_NHAN"
                f" | {reason_top1}"
            )

    elif item["status"] == "UNSURE":
        rule_status = "REVIEW_UNSURE"
        note = "TOP1_HOP_LE_NHUNG_CONFIDENCE_THAP"

    else:
        rule_status = "VALID_TOP1"
        note = "KHONG_PHAT_HIEN_VI_PHAM"

    result = {
        "row": row,
        "col": col,
        "original_label": current_label,
        "original_confidence": round(
            current_prob,
            6
        ),
        "original_status": item["status"],
        "rule_status": rule_status,
        "suggested_label": suggested_label,
        "suggested_probability": suggested_probability,
        "note": note,
    }

    for rank, candidate in enumerate(
        evaluated,
        start=1
    ):
        result[
            f"top{rank}_label"
        ] = candidate["label"]

        result[
            f"top{rank}_prob"
        ] = round(
            candidate["prob"],
            6
        )

        result[
            f"top{rank}_rule"
        ] = candidate["reason"]

    return result


# 9. LUU BAO CAO CSV
def save_report(path, results):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(results)


# 10. IN KET QUA
def print_report(results, output_path):
    violations = [
        item
        for item in results
        if item["rule_status"] == "RULE_VIOLATION"
    ]

    unsure = [
        item
        for item in results
        if item["rule_status"] == "REVIEW_UNSURE"
    ]

    suggestions = [
        item
        for item in results
        if item["suggested_label"]
    ]

    print("=" * 60)
    print("KET HOP RESNET18 VA LUAT CO TUONG")
    print("=" * 60)

    print("Tong vi tri:", len(results))
    print("Vi pham luat:", len(violations))
    print("Top 1 hop le nhung UNSURE:", len(unsure))
    print("So goi y thay nhan:", len(suggestions))

    print("\nCAC VI TRI CAN KIEM TRA")
    print("-" * 60)

    review = violations + unsure

    if not review:
        print("Khong co vi tri can kiem tra")

    for item in review:
        position = (
            f"r{item['row']:02d}_c{item['col']:02d}"
        )

        print(
            f"\n{position} | {item['rule_status']}"
        )

        for rank in range(1, 4):
            label = item[f"top{rank}_label"]
            prob = item[f"top{rank}_prob"]
            reason = item[f"top{rank}_rule"]

            print(
                f"  Top {rank}: "
                f"{label:18s} "
                f"{prob * 100:5.1f}% "
                f"| {reason}"
            )

        if item["suggested_label"]:
            print(
                "  GOI Y:",
                item["suggested_label"]
            )
        else:
            print("  GOI Y: Giu nguyen, can kiem tra")

    print("\nFILE BAO CAO")
    print(output_path)

    print("\nLUU Y")
    print(
        "Khong tu dong sua nhan CNN."
    )
    print(
        "Cac goi y chi dung de kiem tra."
    )
    print("=" * 60)


# 11. CHUONG TRINH CHINH
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--board",
        type=int,
        default=9000
    )

    args = parser.parse_args()

    input_path = (
        PREDICTION_DIR
        / f"board_v{args.board}_top3.csv"
    )

    output_path = (
        PREDICTION_DIR
        / f"board_v{args.board}_rules.csv"
    )

    try:
        records = read_top3_csv(input_path)

        counts = count_pieces(records)

        results = [
            analyze_cell(item, counts)
            for item in records
        ]

        save_report(output_path, results)
        print_report(results, output_path)

    except (
        FileNotFoundError,
        ValueError,
        KeyError
    ) as error:
        print(f"LOI: {error}")


if __name__ == "__main__":
    main()
