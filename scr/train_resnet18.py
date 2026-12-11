
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE / "data" / "dataset"
SPLIT_DIR = BASE / "data" / "splits"
OUTPUT_DIR = BASE / "runs" / "resnet18"

# 2. DANH SACH 15 LOP
CLASSES = [
    "trong",
    "tuong_do",
    "si_do",
    "tuong_voi_do",
    "ma_do",
    "xe_do",
    "phao_do",
    "tot_do",
    "tuong_den",
    "si_den",
    "tuong_voi_den",
    "ma_den",
    "xe_den",
    "phao_den",
    "tot_den"
]

CLASS_TO_ID = {
    name: i
    for i, name in enumerate(CLASSES)
}

# 3. CAU HINH
parser = argparse.ArgumentParser()

parser.add_argument(
    "--epochs",
    type=int,
    default=20
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=32
)

parser.add_argument(
    "--lr",
    type=float,
    default=0.0001
)

parser.add_argument(
    "--pretrained",
    action="store_true"
)

args = parser.parse_args()

if args.epochs < 1 or args.batch_size < 1:
    raise ValueError("Epochs va batch-size phai >= 1")

IMAGE_SIZE = 224
SEED = 42

# 4. CO DINH RANDOM
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("DEVICE:", DEVICE)
print("SO LOP:", len(CLASSES))

# 5. DOC CSV DA CHIA
def read_split(name):
    path = SPLIT_DIR / f"{name}.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Chua co {path}. Hay chay split_dataset.py truoc."
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(
            f"Tap {name} khong co anh"
        )

    required = {
        "source_id",
        "crop",
        "label",
        "file"
    }

    if not required.issubset(rows[0]):
        raise RuntimeError(
            f"CSV {name} thieu cot"
        )

    for row in rows:
        label = row["label"]

        if label not in CLASS_TO_ID:
            raise RuntimeError(
                f"Nhan khong hop le: {label}"
            )

        image_path = (
            DATASET_DIR
            / label
            / row["file"]
        )

        if not image_path.is_file():
            raise FileNotFoundError(
                image_path
            )

    return rows

train_rows = read_split("train")
val_rows = read_split("val")
test_rows = read_split("test")

# 6. KIEM TRA KHONG TRUNG BOARD
def get_boards(rows):
    return {
        row["source_id"]
        for row in rows
    }

train_boards = get_boards(train_rows)
val_boards = get_boards(val_rows)
test_boards = get_boards(test_rows)

if (
    train_boards & val_boards
    or train_boards & test_boards
    or val_boards & test_boards
):
    raise RuntimeError(
        "LOI: Board bi trung giua Train/Val/Test!"
    )

print()
print("TRAIN:", len(train_rows), "anh")
print("VAL  :", len(val_rows), "anh")
print("TEST :", len(test_rows), "anh")

# 7. BIEN DOI ANH
train_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),
    transforms.RandomRotation(5),
    transforms.ColorJitter(
        brightness=0.12,
        contrast=0.12
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 8. DATASET
class XiangqiDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        path = (
            DATASET_DIR
            / row["label"]
            / row["file"]
        )

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        label_id = CLASS_TO_ID[row["label"]]

        return image, label_id

train_dataset = XiangqiDataset(
    train_rows,
    train_transform
)

val_dataset = XiangqiDataset(
    val_rows,
    eval_transform
)

test_dataset = XiangqiDataset(
    test_rows,
    eval_transform
)

# 9. CAN BANG DU LIEU TRAIN
train_labels = [
    CLASS_TO_ID[row["label"]]
    for row in train_rows
]

counts = Counter(train_labels)

missing = [
    CLASSES[i]
    for i in range(len(CLASSES))
    if counts[i] == 0
]

if missing:
    raise RuntimeError(
        f"Tap Train thieu lop: {missing}"
    )

sample_weights = [
    1.0 / counts[label_id]
    for label_id in train_labels
]

sampler = WeightedRandomSampler(
    weights=torch.tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(sample_weights),
    replacement=True
)

# 10. DATALOADER
train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0
)

# 11. KHOI TAO RESNET18
if args.pretrained:
    print("Dang nap ResNet18 pretrained...")
    weights = models.ResNet18_Weights.DEFAULT
else:
    weights = None

model = models.resnet18(
    weights=weights
)

model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASSES)
)

model = model.to(DEVICE)

# 12. LOSS VA OPTIMIZER
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.lr,
    weight_decay=0.0001
)

# 13. TINH MACRO F1
def macro_f1_score(y_true, y_pred):
    scores = []

    for class_id in range(len(CLASSES)):
        tp = sum(
            t == class_id and p == class_id
            for t, p in zip(y_true, y_pred)
        )

        fp = sum(
            t != class_id and p == class_id
            for t, p in zip(y_true, y_pred)
        )

        fn = sum(
            t == class_id and p != class_id
            for t, p in zip(y_true, y_pred)
        )

        denominator = 2 * tp + fp + fn

        score = (
            2 * tp / denominator
            if denominator > 0
            else 0.0
        )

        scores.append(score)

    return sum(scores) / len(scores)

# 14. CHAY MOT EPOCH
def run_epoch(loader, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_images = 0

    all_true = []
    all_pred = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_images += batch_size

        all_true.extend(
            labels.cpu().tolist()
        )

        all_pred.extend(
            predictions.cpu().tolist()
        )

    return {
        "loss": total_loss / total_images,
        "accuracy": total_correct / total_images,
        "macro_f1": macro_f1_score(
            all_true,
            all_pred
        ),
        "true": all_true,
        "pred": all_pred
    }

# 15. HUAN LUYEN
best_f1 = -1.0
best_epoch = 0
history = []

model_path = OUTPUT_DIR / "best_model.pt"

print()
print("BAT DAU HUAN LUYEN RESNET18")
print()

for epoch in range(1, args.epochs + 1):
    train_result = run_epoch(
        train_loader,
        training=True
    )

    val_result = run_epoch(
        val_loader,
        training=False
    )

    record = {
        "epoch": epoch,
        "train_loss": train_result["loss"],
        "train_accuracy": train_result["accuracy"],
        "train_macro_f1": train_result["macro_f1"],
        "val_loss": val_result["loss"],
        "val_accuracy": val_result["accuracy"],
        "val_macro_f1": val_result["macro_f1"]
    }

    history.append(record)

    print(
        f"Epoch {epoch:02d}/{args.epochs} | "
        f"Train Acc: {train_result['accuracy']:.4f} | "
        f"Val Acc: {val_result['accuracy']:.4f} | "
        f"Val F1: {val_result['macro_f1']:.4f}"
    )

    # 16. LUU MODEL CO VAL MACRO F1 TOT NHAT
    if val_result["macro_f1"] > best_f1:
        best_f1 = val_result["macro_f1"]
        best_epoch = epoch

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "epoch": epoch,
                "val_macro_f1": best_f1
            },
            model_path
        )

        print("  -> Da luu best_model.pt")

# 17. NAP MODEL TOT NHAT
print()
print("DANH GIA TREN TAP TEST")

try:
    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

model.load_state_dict(
    checkpoint["model_state_dict"]
)

test_result = run_epoch(
    test_loader,
    training=False
)

# 18. DO CHINH XAC TUNG LOP
per_class = {}

for class_id, class_name in enumerate(CLASSES):
    true_count = sum(
        label == class_id
        for label in test_result["true"]
    )

    correct_count = sum(
        true == class_id and pred == class_id
        for true, pred in zip(
            test_result["true"],
            test_result["pred"]
        )
    )

    recall = (
        correct_count / true_count
        if true_count > 0
        else 0.0
    )

    per_class[class_name] = {
        "count": true_count,
        "correct": correct_count,
        "recall": recall
    }

# 19. LUU METRICS
metrics = {
    "classes": CLASSES,
    "train_images": len(train_rows),
    "val_images": len(val_rows),
    "test_images": len(test_rows),
    "train_boards": len(train_boards),
    "val_boards": len(val_boards),
    "test_boards": len(test_boards),
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_f1,
    "test_accuracy": test_result["accuracy"],
    "test_macro_f1": test_result["macro_f1"],
    "per_class": per_class,
    "history": history
}

metrics_path = OUTPUT_DIR / "metrics.json"

with metrics_path.open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metrics,
        f,
        ensure_ascii=False,
        indent=2
    )

# 20. IN KET QUA
print()
print("KET QUA CUOI CUNG")
print("Best epoch:", best_epoch)

print(
    f"Test Accuracy: "
    f"{test_result['accuracy']:.4f}"
)

print(
    f"Test Macro F1: "
    f"{test_result['macro_f1']:.4f}"
)

print()
print("RECALL TUNG LOP")

for label, value in per_class.items():
    print(
        f"{label:16s} "
        f"{value['recall']:.4f} "
        f"({value['correct']}/{value['count']})"
    )

print()
print("Model:", model_path)
print("Metrics:", metrics_path)
print("HOAN THANH")
