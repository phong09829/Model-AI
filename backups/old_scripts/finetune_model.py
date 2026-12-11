
import argparse
import csv
import torch
import torch.nn as nn

from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ==================================
# 1. CAU HINH
# ==================================
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data/splits"
MODEL_DIR = BASE / "models"

OLD_MODEL = MODEL_DIR / "resnet18_full_best.pth"

BEST_MODEL = MODEL_DIR / "resnet18_finetuned_best.pth"
LATEST_MODEL = MODEL_DIR / "resnet18_finetuned_latest.pth"
TRIAL_MODEL = MODEL_DIR / "resnet18_finetuned_trial.pth"

HISTORY_FILE = MODEL_DIR / "finetuning_history.csv"

EPOCHS = 10
BATCH_SIZE = 8
NUM_CLASSES = 15

LR_LAYER4 = 0.00001
LR_FC = 0.0001

torch.manual_seed(42)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--full",
    action="store_true",
    help="Huan luyen toan bo dataset"
)
args = parser.parse_args()

FULL_TRAINING = args.full

if FULL_TRAINING:
    MAX_TRAIN_BATCHES = None
    MAX_VAL_BATCHES = None
else:
    MAX_TRAIN_BATCHES = 10
    MAX_VAL_BATCHES = 10

print("=== CHE DO ===")
print(
    "HUAN LUYEN DAY DU"
    if FULL_TRAINING
    else "CHAY THU 10 BATCH"
)

# ==================================
# 2. CHUAN HOA ANH
# ==================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=transform
)

val_data = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=transform
)

if len(train_data.classes) != NUM_CLASSES:
    raise RuntimeError("Dataset khong du 15 lop!")

if train_data.class_to_idx != val_data.class_to_idx:
    raise RuntimeError("Nhan Train va Val khong khop!")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=not FULL_TRAINING,
    num_workers=0,
    generator=torch.Generator().manual_seed(42)
)

# ==================================
# 3. DOC CHECKPOINT EPOCH 3
# ==================================
if not OLD_MODEL.exists():
    raise FileNotFoundError(
        f"Khong tim thay: {OLD_MODEL}"
    )

checkpoint = torch.load(
    OLD_MODEL,
    map_location="cpu",
    weights_only=True
)

if checkpoint["class_to_idx"] != train_data.class_to_idx:
    raise RuntimeError("Thu tu 15 lop khong khop!")

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

# ==================================
# 4. MO KHOA LAYER4 VA FC
# ==================================
for param in model.parameters():
    param.requires_grad = False

for param in model.layer4.parameters():
    param.requires_grad = True

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to("cpu")

# ==================================
# 5. LOSS VA OPTIMIZER
# ==================================
counts = torch.bincount(
    torch.tensor(train_data.targets),
    minlength=NUM_CLASSES
).float()

weights = torch.sqrt(
    counts.sum() / counts
)

weights = weights / weights.mean()

criterion = nn.CrossEntropyLoss(
    weight=weights
)

optimizer = torch.optim.Adam([
    {
        "params": model.layer4.parameters(),
        "lr": LR_LAYER4
    },
    {
        "params": model.fc.parameters(),
        "lr": LR_FC
    }
])

# ==================================
# 6. KHOI PHUC NEU DA CHAY DAY DU
# ==================================
start_epoch = 0
best_f1 = -1.0
history = []

if FULL_TRAINING and LATEST_MODEL.exists():
    saved = torch.load(
        LATEST_MODEL,
        map_location="cpu",
        weights_only=True
    )

    if saved["class_to_idx"] != train_data.class_to_idx:
        raise RuntimeError("Thu tu nhan da thay doi!")

    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])

    start_epoch = saved["epoch"]
    best_f1 = saved["best_f1"]
    history = saved["history"]

    print("Tiep tuc tu epoch:", start_epoch + 1)

print("Checkpoint goc epoch:", checkpoint["epoch"])
print("Train:", len(train_data))
print("Validation:", len(val_data))
print("Thiet bi: CPU")

# ==================================
# 7. VONG LAP HUAN LUYEN
# ==================================
for epoch in range(start_epoch, EPOCHS):

    # Khong cap nhat BatchNorm running statistics
    model.eval()

    model.layer4.train()
    model.fc.train()

    for module in model.layer4.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()

    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    for batch_id, (images, labels) in enumerate(
        train_loader, start=1
    ):
        if MAX_TRAIN_BATCHES is not None:
            if batch_id > MAX_TRAIN_BATCHES:
                break

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        n = labels.size(0)

        train_loss_sum += loss.item() * n
        train_correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        train_total += n

        if batch_id % 40 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"- Batch {batch_id}/{len(train_loader)}",
                flush=True
            )

    # ==================================
    # 8. DANH GIA VALIDATION
    # ==================================
    model.eval()

    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0

    # Confusion Matrix 15 x 15
    cm = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.long
    )

    with torch.inference_mode():
        for batch_id, (images, labels) in enumerate(
            val_loader, start=1
        ):
            if MAX_VAL_BATCHES is not None:
                if batch_id > MAX_VAL_BATCHES:
                    break

            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            n = labels.size(0)

            val_loss_sum += loss.item() * n
            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += n

            for true_id, pred_id in zip(
                labels.tolist(),
                predictions.tolist()
            ):
                cm[true_id, pred_id] += 1

    # ==================================
    # 9. TINH ACCURACY, RECALL VA F1
    # ==================================
    train_loss = train_loss_sum / train_total
    val_loss = val_loss_sum / val_total

    train_acc = 100 * train_correct / train_total
    val_acc = 100 * val_correct / val_total

    tp = cm.diag().float()
    support = cm.sum(dim=1).float()
    predicted = cm.sum(dim=0).float()

    precision = tp / predicted.clamp(min=1)
    recall = tp / support.clamp(min=1)

    f1 = (
        2 * precision * recall
        / (precision + recall).clamp(min=1e-12)
    )

    macro_recall = recall.mean().item() * 100
    macro_f1 = f1.mean().item() * 100

    print(f"\n=== EPOCH {epoch + 1}/{EPOCHS} ===")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.2f}%")
    print(f"Val Macro Recall: {macro_recall:.2f}%")
    print(f"Val Macro F1: {macro_f1:.2f}%")
    print(f"Da doc Train: {train_total}")
    print(f"Da doc Val: {val_total}")

    # In Recall cua cac lop can quan tam
    print("\n=== LOP CAN THEO DOI ===")

    for name in [
        "do_tuong",
        "den_xe",
        "do_phao",
        "den_tuong_voi",
        "do_xe"
    ]:
        idx = train_data.class_to_idx[name]
        print(
            f"{name:<18}: "
            f"{recall[idx].item() * 100:.1f}%"
        )

    # ==================================
    # 10. LUU MO HINH
    # ==================================
    if not FULL_TRAINING:
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_data.class_to_idx,
            "epoch": epoch + 1,
            "val_macro_f1": macro_f1,
            "trial": True
        }, TRIAL_MODEL)

        print("Da luu checkpoint thu nghiem!")
        continue

    history.append([
        epoch + 1,
        train_loss,
        train_acc,
        val_loss,
        val_acc,
        macro_recall,
        macro_f1
    ])

    # Best model theo Macro F1
    if macro_f1 > best_f1:
        best_f1 = macro_f1

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_data.class_to_idx,
            "epoch": epoch + 1,
            "val_accuracy": val_acc,
            "val_macro_recall": macro_recall,
            "val_macro_f1": macro_f1
        }, BEST_MODEL)

        print("Da luu fine-tuned best model!")

    # Checkpoint de tiep tuc
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_to_idx": train_data.class_to_idx,
        "epoch": epoch + 1,
        "best_f1": best_f1,
        "history": history
    }, LATEST_MODEL)

    # Lich su huan luyen
    with open(
        HISTORY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "val_macro_recall",
            "val_macro_f1"
        ])
        writer.writerows(history)

    print("Da luu checkpoint epoch:", epoch + 1)

print("\nHoan thanh!")
print(
    "Che do:",
    "Day du" if FULL_TRAINING else "Chay thu"
)
