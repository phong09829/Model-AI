
# 1. IMPORT THU VIEN
import argparse
import csv
import heapq
import math
from collections import Counter
from pathlib import Path

from board_rules import (
    ROWS,
    COLS,
    MAX_PIECES,
    VALID_LABELS,
    POSITION_RULES,
    is_valid_pawn_position,
)


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE / "runs" / "predictions"

EMPTY_LABEL = "trong"
FALLBACK_PROB = 0.000001
COST_SCALE = 10000
INF = 10**18

OUTPUT_FIELDS = [
    "row",
    "col",
    "original_label",
    "original_confidence",
    "original_status",
    "optimized_label",
    "optimized_probability",
    "optimized_status",
    "changed",
    "reason",
]


# 3. DOC TOP 3 CUA 90 VI TRI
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

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("CSV thieu cot bat buoc")

        for item in reader:
            row = int(item["row"])
            col = int(item["col"])

            if not (
                0 <= row < ROWS
                and 0 <= col < COLS
            ):
                raise ValueError(
                    f"Vi tri khong hop le: {row}, {col}"
                )

            if (row, col) in seen:
                raise ValueError(
                    f"Vi tri bi trung: {row}, {col}"
                )

            seen.add((row, col))

            candidates = {}

            for rank in range(1, 4):
                label = (
                    item[f"top{rank}_label"]
                    .strip()
                    .lower()
                )

                prob = float(
                    item[f"top{rank}_prob"]
                )

                if label not in VALID_LABELS:
                    raise ValueError(
                        f"Nhãn không hợp lệ: {label}"
                    )

                if not 0 <= prob <= 1:
                    raise ValueError(
                        f"Xac suat khong hop le: {prob}"
                    )

                candidates[label] = max(
                    candidates.get(label, 0.0),
                    prob
                )

            original_label = (
                item["label"].strip().lower()
            )

            if original_label not in VALID_LABELS:
                raise ValueError(
                    f"Nhãn gốc không hợp lệ: {original_label}"
                )

            confidence = float(
                item["confidence"]
            )

            if not 0 <= confidence <= 1:
                raise ValueError(
                    "Confidence khong hop le"
                )

            records.append({
                "row": row,
                "col": col,
                "label": original_label,
                "confidence": confidence,
                "status": (
                    item["status"].strip().upper()
                ),
                "candidates": candidates,
            })

    if len(records) != ROWS * COLS:
        raise ValueError(
            f"Can 90 vi tri, hien co {len(records)}"
        )

    return sorted(
        records,
        key=lambda item: (
            item["row"],
            item["col"]
        )
    )


# 4. KIEM TRA VI TRI QUAN CO
def valid_position(
    label,
    row,
    col,
    strict_pawns=False
):
    if label not in VALID_LABELS:
        return False

    if label == EMPTY_LABEL:
        return True

    if label in POSITION_RULES:
        if (row, col) not in POSITION_RULES[label]:
            return False

    if strict_pawns and label.startswith("tot_"):
        color = label.rsplit("_", 1)[-1]

        if not is_valid_pawn_position(
            row,
            col,
            color
        ):
            return False

    return True


# 5. SO LUONG TOI DA CUA MOI NHAN
def get_label_limits():
    limits = {
        EMPTY_LABEL: ROWS * COLS
    }

    for color in ("do", "den"):
        for piece, maximum in MAX_PIECES.items():
            label = f"{piece}_{color}"
            limits[label] = maximum

    return limits


# 6. TAO CANH CHO THUAT TOAN
def add_edge(graph, start, end, capacity, cost):
    forward = [
        end,
        len(graph[end]),
        capacity,
        cost
    ]

    backward = [
        start,
        len(graph[start]),
        0,
        -cost
    ]

    graph[start].append(forward)
    graph[end].append(backward)

    return forward


# 7. TIM TO HOP NHAN CO TONG CHI PHI NHO NHAT
def min_cost_flow(
    graph,
    source,
    sink,
    required_flow
):
    node_count = len(graph)
    potentials = [0] * node_count

    total_flow = 0
    total_cost = 0

    while total_flow < required_flow:
        distances = [INF] * node_count
        previous_node = [-1] * node_count
        previous_edge = [-1] * node_count

        distances[source] = 0
        queue = [(0, source)]

        while queue:
            distance, node = heapq.heappop(queue)

            if distance != distances[node]:
                continue

            for edge_index, edge in enumerate(
                graph[node]
            ):
                next_node, _, capacity, cost = edge

                if capacity <= 0:
                    continue

                new_distance = (
                    distance
                    + cost
                    + potentials[node]
                    - potentials[next_node]
                )

                if new_distance < distances[next_node]:
                    distances[next_node] = new_distance
                    previous_node[next_node] = node
                    previous_edge[next_node] = edge_index

                    heapq.heappush(
                        queue,
                        (new_distance, next_node)
                    )

        if distances[sink] == INF:
            raise RuntimeError(
                "Khong tim duoc phuong an cho 90 vi tri"
            )

        for node in range(node_count):
            if distances[node] != INF:
                potentials[node] += distances[node]

        augment = required_flow - total_flow
        node = sink

        while node != source:
            parent = previous_node[node]
            edge_index = previous_edge[node]

            edge = graph[parent][edge_index]

            augment = min(
                augment,
                edge[2]
            )

            node = parent

        node = sink

        while node != source:
            parent = previous_node[node]
            edge_index = previous_edge[node]

            edge = graph[parent][edge_index]
            reverse_index = edge[1]

            edge[2] -= augment

            graph[node][reverse_index][2] += augment

            total_cost += augment * edge[3]

            node = parent

        total_flow += augment

    return total_cost


# 8. TOI UU TOAN BO 90 VI TRI
def optimize_board(records, strict_pawns=False):
    limits = get_label_limits()
    labels = list(limits.keys())

    number_of_cells = len(records)

    source = 0
    cell_start = 1
    label_start = cell_start + number_of_cells
    sink = label_start + len(labels)

    graph = [
        []
        for _ in range(sink + 1)
    ]

    label_nodes = {
        label: label_start + index
        for index, label in enumerate(labels)
    }

    candidate_edges = []

    for index, item in enumerate(records):
        cell_node = cell_start + index

        add_edge(
            graph,
            source,
            cell_node,
            1,
            0
        )

        options = dict(item["candidates"])

        # Phuong an trong du phong giup thuat toan
        # co ket qua khi cac nhan quan vi pham luat.
        # Xac suat rat nho de han che su dung.
        if EMPTY_LABEL not in options:
            options[EMPTY_LABEL] = FALLBACK_PROB

        edges_for_cell = []

        for label, probability in options.items():
            if not valid_position(
                label,
                item["row"],
                item["col"],
                strict_pawns
            ):
                continue

            probability = max(
                probability,
                FALLBACK_PROB
            )

            cost = round(
                -math.log(probability) * COST_SCALE
            )

            edge = add_edge(
                graph,
                cell_node,
                label_nodes[label],
                1,
                cost
            )

            edges_for_cell.append(
                (label, probability, edge)
            )

        if not edges_for_cell:
            raise RuntimeError(
                "Khong co phuong an cho "
                f"r{item['row']:02d}_c{item['col']:02d}"
            )

        candidate_edges.append(edges_for_cell)

    for label, maximum in limits.items():
        add_edge(
            graph,
            label_nodes[label],
            sink,
            maximum,
            0
        )

    min_cost_flow(
        graph,
        source,
        sink,
        number_of_cells
    )

    results = []

    for item, edges in zip(
        records,
        candidate_edges
    ):
        selected = [
            (label, probability)
            for label, probability, edge in edges
            if edge[2] == 0
        ]

        if len(selected) != 1:
            raise RuntimeError(
                "Loi xac dinh nhan toi uu"
            )

        label, probability = selected[0]

        changed = (
            label != item["label"]
        )

        if (
            label == EMPTY_LABEL
            and probability <= FALLBACK_PROB
        ):
            status = "REVIEW"
            reason = "DUNG_PHUONG_AN_TRONG_DU_PHONG"

        elif changed:
            status = "REVIEW"
            reason = "THAY_NHAN_DO_RANG_BUOC_TOAN_BAN"

        elif item["status"] == "UNSURE":
            status = "UNSURE"
            reason = "GIU_TOP1_CHUA_DU_TIN_CAY"

        else:
            status = "OK"
            reason = "GIU_TOP1"

        results.append({
            "row": item["row"],
            "col": item["col"],
            "original_label": item["label"],
            "original_confidence": round(
                item["confidence"],
                6
            ),
            "original_status": item["status"],
            "optimized_label": label,
            "optimized_probability": round(
                probability,
                6
            ),
            "optimized_status": status,
            "changed": int(changed),
            "reason": reason,
        })

    return results


# 9. KIEM TRA KET QUA TOI UU
def verify_results(results, strict_pawns=False):
    counts = Counter()
    limits = get_label_limits()
    violations = []

    for item in results:
        label = item["optimized_label"]
        row = item["row"]
        col = item["col"]

        if label != EMPTY_LABEL:
            counts[label] += 1

        if not valid_position(
            label,
            row,
            col,
            strict_pawns
        ):
            violations.append(
                f"r{row:02d}_c{col:02d}: sai vi tri"
            )

    for label, count in counts.items():
        if count > limits[label]:
            violations.append(
                f"{label}: {count}/{limits[label]}"
            )

    return violations, counts


# 10. LUU KET QUA RA CSV RIENG
def save_results(path, results):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_FIELDS
        )

        writer.writeheader()
        writer.writerows(results)


# 11. IN BAO CAO SO SANH
def print_report(results, counts, violations, path):
    changed = [
        item
        for item in results
        if item["changed"] == 1
    ]

    review = [
        item
        for item in results
        if item["optimized_status"] in (
            "UNSURE",
            "REVIEW"
        )
    ]

    raw_piece_count = sum(
        item["original_label"] != EMPTY_LABEL
        for item in results
    )

    optimized_piece_count = sum(counts.values())

    fallback = [
        item
        for item in results
        if item["reason"]
        == "DUNG_PHUONG_AN_TRONG_DU_PHONG"
    ]

    print("=" * 60)
    print("TOI UU NHAN DIEN TOAN BAN CO")
    print("=" * 60)

    print("Tong vi tri:", len(results))
    print("So quan ban dau:", raw_piece_count)
    print("So quan sau toi uu:", optimized_piece_count)
    print("So o thay nhan:", len(changed))
    print("So o can xem lai:", len(review))
    print("So o dung phuong an du phong:", len(fallback))
    print("So vi pham rang buoc:", len(violations))

    print("\nCAC VI TRI THAY DOI")
    print("-" * 60)

    if not changed:
        print("Khong thay doi nhan nao")

    for item in changed:
        position = (
            f"r{item['row']:02d}_c{item['col']:02d}"
        )

        print(
            f"{position}: "
            f"{item['original_label']} "
            f"-> {item['optimized_label']} "
            f"| {item['optimized_probability'] * 100:.1f}%"
        )

        print(
            "  Ly do:",
            item["reason"]
        )

    print("\nCAC VI TRI CAN XEM LAI")
    print("-" * 60)

    if not review:
        print("Khong co vi tri can xem lai")

    for item in review:
        position = (
            f"r{item['row']:02d}_c{item['col']:02d}"
        )

        print(
            f"{position}: "
            f"{item['optimized_label']} "
            f"| {item['optimized_status']}"
        )

    print("\nKET QUA KIEM TRA RANG BUOC")
    print("-" * 60)

    if violations:
        for message in violations:
            print("VI PHAM:", message)
    else:
        print("Khong phat hien vi pham rang buoc")

    print("\nFILE KET QUA")
    print(path)

    print("\nLUU Y")
    print("Day la ket qua de xuat, chua cap nhat ban co ao.")
    print("Can doi chieu voi quan co that truoc khi su dung.")
    print("=" * 60)


# 12. CHUONG TRINH CHINH
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--board",
        type=int,
        default=9000
    )

    parser.add_argument(
        "--strict-pawns",
        action="store_true"
    )

    args = parser.parse_args()

    input_path = (
        OUTPUT_DIR
        / f"board_v{args.board}_top3.csv"
    )

    output_path = (
        OUTPUT_DIR
        / f"board_v{args.board}_optimized.csv"
    )

    try:
        records = read_top3_csv(input_path)

        results = optimize_board(
            records,
            strict_pawns=args.strict_pawns
        )

        violations, counts = verify_results(
            results,
            strict_pawns=args.strict_pawns
        )

        if violations:
            raise RuntimeError(
                "Ket qua toi uu van vi pham rang buoc"
            )

        save_results(output_path, results)

        print_report(
            results,
            counts,
            violations,
            output_path
        )

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        KeyError
    ) as error:
        print("LOI:", error)


if __name__ == "__main__":
    main()
