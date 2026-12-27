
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
GENERAL_LABELS = ("tuong_do", "tuong_den")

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
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    records = []
    seen = set()

    required = {
        "row", "col", "label", "confidence", "status",
        "top1_label", "top1_prob",
        "top2_label", "top2_prob",
        "top3_label", "top3_prob",
    }

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "CSV Top 3 thieu cot bat buoc"
            )

        for item in reader:
            row = int(item["row"])
            col = int(item["col"])

            if not (0 <= row < ROWS and 0 <= col < COLS):
                raise ValueError(
                    f"Toa do sai: r{row:02d}_c{col:02d}"
                )

            if (row, col) in seen:
                raise ValueError(
                    f"Trung toa do: r{row:02d}_c{col:02d}"
                )

            seen.add((row, col))
            candidates = {}

            for rank in (1, 2, 3):
                label = (
                    item[f"top{rank}_label"]
                    .strip().lower()
                )
                prob = float(
                    item[f"top{rank}_prob"]
                )

                if label not in VALID_LABELS:
                    raise ValueError(
                        f"Nhan khong hop le: {label}"
                    )

                if not math.isfinite(prob) or not 0 <= prob <= 1:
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
            confidence = float(item["confidence"])

            if original_label not in VALID_LABELS:
                raise ValueError(
                    f"Nhan goc khong hop le: {original_label}"
                )

            if (
                not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                raise ValueError(
                    "Confidence khong hop le"
                )

            records.append({
                "row": row,
                "col": col,
                "label": original_label,
                "confidence": confidence,
                "status": item["status"].strip().upper(),
                "candidates": candidates,
            })

    if len(records) != ROWS * COLS:
        raise ValueError(
            f"Can {ROWS * COLS} vi tri, "
            f"hien co {len(records)}"
        )

    return sorted(
        records,
        key=lambda x: (x["row"], x["col"])
    )


# 4. KIEM TRA VI TRI QUAN CO
def valid_position(
    label, row, col, strict_pawns=False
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
            row, col, color
        ):
            return False

    return True


# 5. GIOI HAN SO LUONG QUAN
def get_label_limits():
    limits = {
        EMPTY_LABEL: ROWS * COLS
    }

    for color in ("do", "den"):
        for piece, maximum in MAX_PIECES.items():
            label = f"{piece}_{color}"
            limits[label] = maximum

    return limits


# 6. TAO CANH DO THI
def add_edge(graph, start, end, capacity, cost):
    forward = [
        end,
        len(graph[end]),
        capacity,
        cost,
    ]

    backward = [
        start,
        len(graph[start]),
        0,
        -cost,
    ]

    graph[start].append(forward)
    graph[end].append(backward)

    return forward


# 7. TAO CANH CO GIOI HAN TOI THIEU
def add_lower_bound_edge(
    graph, demands, start, end,
    minimum, maximum, cost
):
    if minimum < 0 or maximum < minimum:
        raise ValueError(
            "Gioi han luong khong hop le"
        )

    demands[start] -= minimum
    demands[end] += minimum

    return add_edge(
        graph,
        start,
        end,
        maximum - minimum,
        cost
    )


# 8. THUAT TOAN MIN COST FLOW
def min_cost_flow(
    graph, source, sink, required_flow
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
                "Khong tim duoc phuong an hop le. "
                "Kiem tra Top 3 va vi tri Tuong."
            )

        for node in range(node_count):
            if distances[node] != INF:
                potentials[node] += distances[node]

        augment = required_flow - total_flow
        node = sink

        while node != source:
            parent = previous_node[node]
            edge_index = previous_edge[node]

            if parent < 0:
                raise RuntimeError(
                    "Loi duong di trong do thi"
                )

            edge = graph[parent][edge_index]
            augment = min(augment, edge[2])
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


# 9. KIEM TRA TOP 3 CO TUONG HOP LE
def check_general_candidates(
    records, strict_pawns=False
):
    for general in GENERAL_LABELS:
        positions = []

        for item in records:
            probability = item["candidates"].get(
                general, 0.0
            )

            if probability <= 0:
                continue

            if valid_position(
                general,
                item["row"],
                item["col"],
                strict_pawns
            ):
                positions.append(
                    (item["row"], item["col"])
                )

        if not positions:
            raise ValueError(
                f"Khong tim thay {general} "
                "trong Top 3 tai vi tri hop le. "
                "Khong tu tao nhan Tuong."
            )


# 10. TOI UU TOAN BO BAN CO
def optimize_board(
    records,
    strict_pawns=False,
    require_generals=True
):
    if len(records) != ROWS * COLS:
        raise ValueError(
            "Can du 90 vi tri de toi uu"
        )

    positions = [
        (int(item["row"]), int(item["col"]))
        for item in records
    ]

    if len(set(positions)) != ROWS * COLS:
        raise ValueError(
            "Du lieu co toa do trung"
        )

    if require_generals:
        check_general_candidates(
            records, strict_pawns
        )

    limits = get_label_limits()
    labels = list(limits.keys())
    number_of_cells = len(records)

    source = 0
    cell_start = 1
    label_start = cell_start + number_of_cells
    sink = label_start + len(labels)

    super_source = sink + 1
    super_sink = sink + 2

    graph = [
        [] for _ in range(super_sink + 1)
    ]
    demands = [0] * len(graph)

    label_nodes = {
        label: label_start + index
        for index, label in enumerate(labels)
    }

    candidate_edges = []

    # 10.1. Moi o bat buoc nhan dung mot nhan
    for index, item in enumerate(records):
        cell_node = cell_start + index

        add_edge(
            graph, source, cell_node, 1, 0
        )

        options = dict(item["candidates"])

        # Du phong o trong khi moi nhan quan
        # deu vi pham gioi han hoac vi tri.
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

            # Khong ep mot Tuong co xac suat 0.
            if (
                label in GENERAL_LABELS
                and probability <= 0
            ):
                continue

            effective_prob = max(
                probability, FALLBACK_PROB
            )

            cost = round(
                -math.log(effective_prob)
                * COST_SCALE
            )

            edge = add_edge(
                graph,
                cell_node,
                label_nodes[label],
                1,
                cost
            )

            edges_for_cell.append(
                (
                    label,
                    effective_prob,
                    edge,
                    (
                        label == EMPTY_LABEL
                        and label not in item["candidates"]
                    )
                )
            )

        if not edges_for_cell:
            raise RuntimeError(
                "Khong co nhan hop le cho "
                f"r{item['row']:02d}_c{item['col']:02d}"
            )

        candidate_edges.append(edges_for_cell)

    # 10.2. Gioi han quan cua tung loai
    for label, maximum in limits.items():
        minimum = 0

        if (
            require_generals
            and label in GENERAL_LABELS
        ):
            minimum = 1
            maximum = 1

        add_lower_bound_edge(
            graph,
            demands,
            label_nodes[label],
            sink,
            minimum,
            maximum,
            0
        )

    # 10.3. Bat buoc 90 o deu co nhan
    add_lower_bound_edge(
        graph,
        demands,
        sink,
        source,
        number_of_cells,
        number_of_cells,
        0
    )

    # 10.4. Bien doi rang buoc toi thieu
    # thanh bai toan luong cuc tieu chi phi
    required_flow = 0

    for node, demand in enumerate(demands):
        if demand > 0:
            add_edge(
                graph,
                super_source,
                node,
                demand,
                0
            )
            required_flow += demand

        elif demand < 0:
            add_edge(
                graph,
                node,
                super_sink,
                -demand,
                0
            )

    min_cost_flow(
        graph,
        super_source,
        super_sink,
        required_flow
    )

    # 10.5. Doc nhan duoc chon
    results = []

    for item, edges in zip(
        records, candidate_edges
    ):
        selected = [
            (label, probability, fallback)
            for label, probability, edge, fallback
            in edges
            if edge[2] == 0
        ]

        if len(selected) != 1:
            raise RuntimeError(
                "Loi xac dinh nhan toi uu"
            )

        label, probability, fallback = selected[0]
        changed = label != item["label"]

        if fallback:
            status = "REVIEW"
            reason = (
                "DUNG_PHUONG_AN_TRONG_DU_PHONG"
            )

        elif changed:
            status = "REVIEW"
            reason = (
                "THAY_NHAN_DO_RANG_BUOC_TOAN_BAN"
            )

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
                item["confidence"], 6
            ),
            "original_status": item["status"],
            "optimized_label": label,
            "optimized_probability": round(
                probability, 6
            ),
            "optimized_status": status,
            "changed": int(changed),
            "reason": reason,
        })

    # 10.6. Xac nhan lai rang buoc
    violations, _ = verify_results(
        results,
        strict_pawns=strict_pawns,
        require_generals=require_generals
    )

    if violations:
        raise RuntimeError(
            "Ket qua toi uu khong hop le: "
            + "; ".join(violations[:5])
        )

    return results


# 11. KIEM TRA KET QUA TOI UU
def verify_results(
    results,
    strict_pawns=False,
    require_generals=True
):
    counts = Counter()
    limits = get_label_limits()
    violations = []
    seen = set()

    if len(results) != ROWS * COLS:
        violations.append(
            f"Chi co {len(results)}/{ROWS * COLS} o"
        )

    for item in results:
        label = item["optimized_label"]
        row = int(item["row"])
        col = int(item["col"])

        if (
            not 0 <= row < ROWS
            or not 0 <= col < COLS
        ):
            violations.append(
                f"Toa do sai: {row}, {col}"
            )
            continue

        if (row, col) in seen:
            violations.append(
                f"Trung toa do: {row}, {col}"
            )

        seen.add((row, col))

        if label not in limits:
            violations.append(
                f"Nhan khong hop le: {label}"
            )
            continue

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

    if require_generals:
        for general in GENERAL_LABELS:
            if counts[general] != 1:
                violations.append(
                    f"{general}: {counts[general]}/1"
                )

    return violations, counts


# 12. LUU KET QUA CSV
def save_results(path, results):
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
        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_FIELDS
        )

        writer.writeheader()
        writer.writerows(results)


# 13. IN BAO CAO
def print_report(
    results, counts, violations, path
):
    changed = [
        item
        for item in results
        if item["changed"] == 1
    ]

    review = [
        item
        for item in results
        if item["optimized_status"]
        in ("UNSURE", "REVIEW")
    ]

    fallback = [
        item
        for item in results
        if item["reason"]
        == "DUNG_PHUONG_AN_TRONG_DU_PHONG"
    ]

    raw_pieces = sum(
        item["original_label"] != EMPTY_LABEL
        for item in results
    )

    print("=" * 55)
    print("TOI UU NHAN DIEN BAN CO TUONG")
    print("=" * 55)

    print("Tong vi tri:", len(results))
    print("So quan CNN:", raw_pieces)
    print("So quan sau toi uu:", sum(counts.values()))
    print("Tuong do:", counts["tuong_do"])
    print("Tuong den:", counts["tuong_den"])
    print("Xe do:", counts["xe_do"])
    print("Xe den:", counts["xe_den"])
    print("So o thay nhan:", len(changed))
    print("So o can xem lai:", len(review))
    print("So o dung du phong:", len(fallback))
    print("So vi pham:", len(violations))

    print("\nCAC VI TRI THAY NHAN")

    if not changed:
        print("Khong co vi tri thay nhan")

    for item in changed:
        print(
            f"r{item['row']:02d}_c{item['col']:02d}: "
            f"{item['original_label']} -> "
            f"{item['optimized_label']} "
            f"({item['optimized_probability'] * 100:.1f}%)"
        )

    print("\nKET QUA KIEM TRA")

    if violations:
        for violation in violations:
            print("VI PHAM:", violation)
    else:
        print("Khong vi pham rang buoc")

    print("\nDA LUU:", path)
    print(
        "Luu y: Ket qua toi uu can duoc "
        "doi chieu voi ban co that."
    )


# 14. CHUONG TRINH CHINH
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

    parser.add_argument(
        "--allow-missing-generals",
        action="store_true"
    )

    args = parser.parse_args()

    require_generals = (
        not args.allow_missing_generals
    )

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
            strict_pawns=args.strict_pawns,
            require_generals=require_generals
        )

        violations, counts = verify_results(
            results,
            strict_pawns=args.strict_pawns,
            require_generals=require_generals
        )

        if violations:
            raise RuntimeError(
                "; ".join(violations)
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
        raise SystemExit(1)


# 15. CHAY CHUONG TRINH
if __name__ == "__main__":
    main()
