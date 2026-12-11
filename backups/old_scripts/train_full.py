
import csv
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Duong dan
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data/splits"
MODEL_DIR = BASE / "models"

BEST_PATH = MODEL_DIR / "resnet18_full_best.pth"
LATEST_PATH = MODEL_DIR / "resnet18_full_latest.pth"
HISTORY_PATH = MODEL_DIR / "training_full_history.csv"

# Cau hinh
EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_CLASSES = 15

torch.manual_seed(42)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Chuan hoa anh
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Doc Train va Validation
train_data = datasets.ImageFolder(
    DATA_DIR / "train", transform=transform
)
val_data = datasets.ImageFolder(
    DATA_DIR / "val", transform=transform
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
    shuffle=False,
    num_workers=0
)

# Tao mo hinh ResNet18
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Khoa phan trich dac trung
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(
    model.fc.in_features, NUM_CLASSES
)
model = model.to("cpu")

# Tinh trong so lop
counts = torch.bincount(
    torch.tensor(train_data.targets),
    minlength=NUM_CLASSES
).float()

weights = torch.sqrt(counts.sum() / counts)
weights = weights / weights.mean()

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# Tiep tuc neu da co checkpoint
start_epoch = 0
best_recall = -1.0
history = []

if LATEST_PATH.exists():
    checkpoint = torch.load(
        LATEST_PATH,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["class_to_idx"] != train_data.class_to_idx:
        raise RuntimeError("Danh sach lop da thay doi!")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"]
    best_recall = checkpoint["best_recall"]
    history = checkpoint["history"]

    print("Tiep tuc tu epoch:", start_epoch + 1)

print("Train:", len(train_data))
print("Val:", len(val_data))
print("So lop:", NUM_CLASSES)
print("Thiet bi: CPU")

# Vong lap huan luyen
for epoch in range(start_epoch, EPOCHS):

    # Chi huan luyen lop fc
    model.eval()
    model.fc.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for batch_index, (images, labels) in enumerate(
        train_loader, start=1
    ):
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        n = labels.size(0)
        train_loss += loss.item() * n
        train_correct += (
            outputs.argmax(1) == labels
        ).sum().item()
        train_total += n

        if batch_index % 40 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} - "
                f"Batch {batch_index}/{len(train_loader)}",
                flush=True
            )

    # Danh gia toan bo Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    class_correct = torch.zeros(
        NUM_CLASSES, dtype=torch.long
    )
    class_total = torch.zeros(
        NUM_CLASSES, dtype=torch.long
    )

    with torch.inference_mode():
        for images, labels in val_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(1)

            n = labels.size(0)
            val_loss += loss.item() * n
            val_correct += (
                predictions == labels
            ).sum().item()
            val_total += n

            for c in range(NUM_CLASSES):
                mask = labels == c
                class_total[c] += mask.sum().item()
                class_correct[c] += (
                    predictions[mask] == labels[mask]
                ).sum().item()

    # Tinh chi so
    train_loss /= train_total
    val_loss /= val_total

    train_acc = 100 * train_correct / train_total
    val_acc = 100 * val_correct / val_total

    recalls = class_correct.float() / class_total.clamp(min=1)
    macro_recall = 100 * recalls.mean().item()

    print(f"\n=== EPOCH {epoch + 1}/{EPOCHS} ===")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.2f}%")
    print(f"Val Macro Recall: {macro_recall:.2f}%")

    # In do chinh xac tung lop
    print("\n=== RECALL TUNG LOP ===")

    for name, index in train_data.class_to_idx.items():
        correct = class_correct[index].item()
        total = class_total[index].item()
        recall = 100 * correct / max(total, 1)

        print(f"{name:<18}: {correct}/{total} ({recall:.1f}%)")

    history.append([
        epoch + 1,
        train_loss,
        train_acc,
        val_loss,
        val_acc,
        macro_recall
    ])

    # Luu mo hinh tot nhat theo Macro Recall
    if macro_recall > best_recall:
        best_recall = macro_recall

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_data.class_to_idx,
            "epoch": epoch + 1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_recall": macro_recall
        }, BEST_PATH)

        print("Da luu mo hinh tot nhat!")

    # Luu checkpoint de tiep tuc
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_to_idx": train_data.class_to_idx,
        "epoch": epoch + 1,
        "best_recall": best_recall,
        "history": history
    }, LATEST_PATH)

    # Luu lich su
    with open(
        HISTORY_PATH, "w",
        newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "val_macro_recall"
        ])
        writer.writerows(history)

    print("Da luu checkpoint epoch:", epoch + 1)

print("\nHoan thanh huan luyen!")
print("Best model:", BEST_PATH)
