
# 1. IMPORT THU VIEN
import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms


# 2. CAU HINH
BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "runs" / "resnet18" / "best_model.pt"
CONFIG_PATH = BASE / "configs" / "board_calibrated.json"
OUTPUT_DIR = BASE / "runs" / "predictions"

THRESHOLD = 0.90
ROWS = 10
COLS = 9
SCALE = 2.0
MARGIN = 80

CPU_THREADS = int(
    os.environ.get(
        "BOARD_CPU_THREADS",
        str(min(4, os.cpu_count() or 1))
    )
)

BATCH_SIZE = int(
    os.environ.get("BOARD_BATCH_SIZE", "90")
)

if CPU_THREADS < 1:
    raise ValueError("BOARD_CPU_THREADS phai >= 1")

if BATCH_SIZE < 1:
    raise ValueError("BOARD_BATCH_SIZE phai >= 1")


# 3. KY HIEU QUAN CO
SYMBOLS = {
    "trong": ".",
    "tuong_do": "TD",
    "si_do": "SD",
    "tuong_voi_do": "TVD",
    "ma_do": "MD",
    "xe_do": "XD",
    "phao_do": "PD",
    "tot_do": "TTD",
    "tuong_den": "TB",
    "si_den": "SB",
    "tuong_voi_den": "TVB",
    "ma_den": "MB",
    "xe_den": "XB",
    "phao_den": "PB",
    "tot_den": "TTB"
}


# 4. KHOI TAO RESNET18
class BoardPredictor:

    def __init__(self):
        start = time.perf_counter()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cpu")
        torch.set_num_threads(CPU_THREADS)

        # Nap checkpoint da huan luyen
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True
        )

        self.classes = checkpoint["classes"]
        self.image_size = checkpoint["image_size"]

        # Tao mo hinh ResNet18
        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(
            self.model.fc.in_features,
            len(self.classes)
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        # Giu nguyen tien xu ly cua mo hinh
        self.transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Doc cau hinh toa do mm
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            config = json.load(f)

        self.dx = float(config["spacing_x_mm"])
        self.dy = float(config["spacing_y_mm"])

        if self.dx <= 0 or self.dy <= 0:
            raise ValueError(
                "Khoang cach giao diem khong hop le"
            )

        elapsed = time.perf_counter() - start

        print("\nDA NAP RESNET18 VAO RAM", flush=True)
        print(f"Device: {self.device}", flush=True)
        print(f"CPU threads: {CPU_THREADS}", flush=True)
        print(f"So lop: {len(self.classes)}", flush=True)
        print(f"Thoi gian nap: {elapsed:.2f} giay", flush=True)


    # 5. DOC VA TIEN XU LY 90 ANH
    def load_images(self, board_id):
        crop_dir = (
            BASE / "data" / "crops_final"
            / f"board_v{board_id}"
        )

        # Tao mang NumPy cho 90 anh RGB
        images = np.empty(
            (
                ROWS * COLS,
                self.image_size,
                self.image_size,
                3
            ),
            dtype=np.uint8
        )

        # Doc anh theo thu tu hang va cot
        for row in range(ROWS):
            for col in range(COLS):
                path = crop_dir / f"r{row:02d}_c{col:02d}.png"

                if not path.is_file():
                    raise FileNotFoundError(path)

                with Image.open(path) as img:
                    rgb = img.convert("RGB")
                    rgb = self.transform.transforms[0](rgb)
                    images[row * COLS + col] = np.asarray(rgb)

        # Chuyen 90 anh sang Tensor NCHW
        batch = torch.from_numpy(images).permute(0, 3, 1, 2)
        batch = batch.to(
            dtype=torch.get_default_dtype()
        ).div_(255.0)

        # Chuan hoa toan bo batch theo ImageNet
        mean = batch.new_tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        std = batch.new_tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        batch.sub_(mean).div_(std)

        return batch.contiguous()


    # 6. NHAN DIEN VA LAY TOP 3
    def predict_images(self, images):
        confidence_list = []
        prediction_list = []
        top3_list = []

        # Chay inference khong tinh gradient
        with torch.inference_mode():
            for start in range(0, len(images), BATCH_SIZE):
                batch = images[
                    start:start + BATCH_SIZE
                ].to(self.device)

                output = self.model(batch)
                probabilities = torch.softmax(output, dim=1)

                scores, indices = torch.topk(
                    probabilities,
                    k=min(3, len(self.classes)),
                    dim=1
                )

                batch_scores = scores.cpu().tolist()
                batch_indices = indices.cpu().tolist()

                for row_scores, row_indices in zip(
                    batch_scores,
                    batch_indices
                ):
                    confidence_list.append(row_scores[0])
                    prediction_list.append(row_indices[0])

                    candidates = [
                        (self.classes[class_id], float(score))
                        for class_id, score in zip(
                            row_indices,
                            row_scores
                        )
                    ]

                    top3_list.append(candidates)

        return confidence_list, prediction_list, top3_list


    # 7. TAO KET QUA BAN CO
    def build_results(self, confidence_list, prediction_list):
        board = []
        results = []

        for row in range(ROWS):
            board_row = []

            for col in range(COLS):
                index = row * COLS + col

                label = self.classes[prediction_list[index]]
                score = confidence_list[index]

                x_mm = col * self.dx
                y_mm = row * self.dy

                if score < THRESHOLD:
                    status = "UNSURE"
                    symbol = "?"
                else:
                    status = "OK"
                    symbol = SYMBOLS[label]

                board_row.append(symbol)

                results.append({
                    "row": row,
                    "col": col,
                    "x_mm": round(x_mm, 3),
                    "y_mm": round(y_mm, 3),
                    "label": label,
                    "confidence": round(score, 4),
                    "status": status
                })

            board.append(board_row)

        return board, results


    # 8. LUU CSV
    def save_csv(self, board_id, results):
        csv_path = OUTPUT_DIR / f"board_v{board_id}.csv"

        fields = [
            "row",
            "col",
            "x_mm",
            "y_mm",
            "label",
            "confidence",
            "status"
        ]

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)

        return csv_path


    # 9. LUU TOP 3
    def save_top3_csv(self, board_id, results, top3_list):
        path = OUTPUT_DIR / f"board_v{board_id}_top3.csv"

        fields = [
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
            "top3_prob"
        ]

        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()

            for item, predictions in zip(results, top3_list):
                record = {
                    "row": item["row"],
                    "col": item["col"],
                    "label": item["label"],
                    "confidence": item["confidence"],
                    "status": item["status"]
                }

                for rank, (label, prob) in enumerate(
                    predictions,
                    start=1
                ):
                    record[f"top{rank}_label"] = label
                    record[f"top{rank}_prob"] = round(prob, 6)

                writer.writerow(record)

        return path


    # 10. VE ANH KET QUA
    def save_annotated(self, board_id, results):
        warp_path = (
            BASE / "runs" / "geometry_check"
            / f"board_v{board_id}" / "warped.png"
        )

        image = cv2.imread(str(warp_path))

        if image is None:
            raise FileNotFoundError(warp_path)

        for item in results:
            row = item["row"]
            col = item["col"]
            label = item["label"]
            score = item["confidence"]
            status = item["status"]

            x = round(MARGIN + col * self.dx * SCALE)
            y = round(MARGIN + row * self.dy * SCALE)

            # Danh dau o co do tin cay thap
            if status == "UNSURE":
                cv2.circle(
                    image,
                    (x, y),
                    25,
                    (0, 165, 255),
                    2
                )

                cv2.putText(
                    image,
                    "?",
                    (x - 10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 165, 255),
                    2
                )
                continue

            # Ve dau cham cho o trong
            if label == "trong":
                cv2.circle(
                    image,
                    (x, y),
                    3,
                    (150, 150, 150),
                    -1
                )
                continue

            # Chon mau theo phe do hoac den
            color = (
                (0, 0, 255)
                if label.endswith("_do")
                else (0, 0, 0)
            )

            cv2.circle(
                image,
                (x, y),
                23,
                color,
                2
            )

            cv2.putText(
                image,
                SYMBOLS[label],
                (x - 17, y - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                image,
                f"{score * 100:.0f}%",
                (x - 17, y + 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA
            )

        image_path = OUTPUT_DIR / f"board_v{board_id}_annotated.png"

        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError("Khong luu duoc anh annotated")

        return image_path


    # 11. NHAN DIEN TOAN BO BAN CO
    def predict_board(self, board_id):
        start_total = time.perf_counter()

        # Do thoi gian doc va tien xu ly anh
        start = time.perf_counter()
        images = self.load_images(board_id)
        load_time = time.perf_counter() - start

        # Do thoi gian inference ResNet18
        start = time.perf_counter()
        confidence, predicted_ids, top3_list = (
            self.predict_images(images)
        )
        cnn_time = time.perf_counter() - start

        # Tao ma tran va ket qua nhan dien
        board, results = self.build_results(
            confidence,
            predicted_ids
        )

        # Luu anh CSV va Top 3
        image_path = self.save_annotated(board_id, results)
        top3_path = self.save_top3_csv(
            board_id,
            results,
            top3_list
        )
        csv_path = self.save_csv(board_id, results)

        total_time = time.perf_counter() - start_total

        unsure = [
            item for item in results
            if item["status"] == "UNSURE"
        ]

        # In ma tran ban co
        print(f"\nBOARD: {board_id}", flush=True)
        print("MA TRAN BAN CO 10 X 9")
        print(
            "    " +
            "".join(f"{col:^5}" for col in range(COLS))
        )

        for row_index, row in enumerate(board):
            print(
                f"{row_index:2d}  " +
                "".join(f"{symbol:^5}" for symbol in row)
            )

        # In cac vi tri co do tin cay thap
        print("\nKIEM TRA DO TIN CAY")
        print("Tong vi tri:", len(results))
        print("Vi tri OK:", len(results) - len(unsure))
        print("Vi tri UNSURE:", len(unsure))

        for item in unsure:
            print(
                f"r{item['row']:02d}_c{item['col']:02d}",
                item["label"],
                f"{item['confidence'] * 100:.1f}%"
            )

        # In toa do bon goc theo mm
        print("\nKIEM TRA TOA DO MM")

        for row, col in [
            (0, 0),
            (0, 8),
            (9, 0),
            (9, 8)
        ]:
            print(
                f"r{row:02d}_c{col:02d}: "
                f"X={col * self.dx:.2f} mm, "
                f"Y={row * self.dy:.2f} mm"
            )

        # In thoi gian xu ly
        print("\nTHOI GIAN XU LY")
        print(f"Doc 90 anh: {load_time:.2f} giay")
        print(f"ResNet18: {cnn_time:.2f} giay")
        print(f"Tong CNN: {total_time:.2f} giay")

        # In duong dan file ket qua
        print("\nDA LUU:", csv_path)
        print("Top 3:", top3_path)
        print("Anh ket qua:", image_path)

        # In Top 3 cua cac o UNSURE
        print("\nTOP 3 TAI CAC VI TRI UNSURE")

        for item, candidates in zip(results, top3_list):
            if item["status"] != "UNSURE":
                continue

            position = f"r{item['row']:02d}_c{item['col']:02d}"

            options = " | ".join(
                f"{label}: {prob * 100:.1f}%"
                for label, prob in candidates
            )

            print(f"{position} -> {options}")

        return {
            "board": board,
            "results": results,
            "csv_path": csv_path,
            "top3_path": top3_path,
            "image_path": image_path,
            "unsure_count": len(unsure),
            "elapsed": total_time
        }


# 12. CHAY CHUONG TRINH
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--board",
        type=int,
        default=76
    )

    args = parser.parse_args()

    predictor = BoardPredictor()
    predictor.predict_board(args.board)


if __name__ == "__main__":
    main()
