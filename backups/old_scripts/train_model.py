
import csv
import json
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Duong dan
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data/splits"
MODEL_DIR = BASE / "models"

# Cau hinh
EPOCHS = 2
BATCH_SIZE = 8
LEARNING_RATE = 0.001

# Chay thu ngan tren CPU
MAX_TRAIN_BATCHES = 20
MAX_VAL_BATCHES = 10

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

# Doc du lieu
train_data = datasets.ImageFolder(
    DATA_DIR / "train", transform=transform
)
val_data = datasets.ImageFolder(
    DATA_DIR / "val", transform=transform
)

if train_data.class_to_idx != val_data.class_to_idx:
    raise RuntimeError("Nhan Train va Val khong khop!")

if len(train_data.classes) != 15:
    raise RuntimeError("Dataset phai co 15 lop!")

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0,
    generator=torch.Generator().manual_seed(42)
)

# Tao mo hinh
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Chi huan luyen lop cuoi
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 15)
model = model.to("cpu")

# Can bang trong so lop
counts = torch.bincount(
    torch.tensor(train_data.targets),
    minlength=15
).float()

weights = torch.sqrt(counts.sum() / counts)
weights = weights / weights.mean()

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# Luu bang ten lop
with open(
    MODEL_DIR / "class_to_idx.json",
    "w", encoding="utf-8"
) as f:
    json.dump(
        train_data.class_to_idx, f,
        ensure_ascii=False, indent=4
    )

best_loss = float("inf")
history = []

# Huan luyen
for epoch in range(EPOCHS):
    # Giu backbone o che do eval
    model.eval()
    model.fc.train()

    train_loss = 0
    train_correct = 0
    train_total = 0

    for i, (images, labels) in enumerate(train_loader):
        if MAX_TRAIN_BATCHES is not None:
            if i >= MAX_TRAIN_BATCHES:
                break

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        n = labels.size(0)
        train_loss += loss.item() * n
        train_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        train_total += n

    # Danh gia Validation
    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.inference_mode():
        for i, (images, labels) in enumerate(val_loader):
            if MAX_VAL_BATCHES is not None:
                if i >= MAX_VAL_BATCHES:
                    break

            outputs = model(images)
            loss = criterion(outputs, labels)

            n = labels.size(0)
            val_loss += loss.item() * n
            val_correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            val_total += n

    train_loss /= train_total
    val_loss /= val_total

    train_acc = 100 * train_correct / train_total
    val_acc = 100 * val_correct / val_total

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.2f}%")
    print(f"Da doc Train: {train_total} anh")
    print(f"Da doc Val: {val_total} anh")

    history.append([
        epoch + 1, train_loss, train_acc,
        val_loss, val_acc
    ])

    # Luu mo hinh co Val Loss thap nhat
    if val_loss < best_loss:
        best_loss = val_loss

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_data.class_to_idx,
            "epoch": epoch + 1,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        }, MODEL_DIR / "resnet18_best.pth")

        print("Da luu mo hinh tot nhat!")

# Luu lich su huan luyen
with open(
    MODEL_DIR / "training_history.csv",
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch", "train_loss", "train_accuracy",
        "val_loss", "val_accuracy"
    ])
    writer.writerows(history)

print("\nHoan thanh huan luyen thu!")
print("Mo hinh:", MODEL_DIR / "resnet18_best.pth")
