
import json
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Duong dan
BASE = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE / "data/splits/train"
MODEL_DIR = BASE / "models"

BATCH_SIZE = 4
LEARNING_RATE = 0.001
NUM_CLASSES = 15

torch.manual_seed(42)

# Chuan hoa anh
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Doc du lieu
train_data = datasets.ImageFolder(
    TRAIN_DIR, transform=transform
)

if len(train_data.classes) != NUM_CLASSES:
    raise RuntimeError("Dataset khong du 15 lop!")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Tao ResNet18 pretrained
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Khoa cac lop da hoc
for param in model.parameters():
    param.requires_grad = False

# Thay lop cuoi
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

# Loss va optimizer
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# Luu thu tu nhan
MODEL_DIR.mkdir(parents=True, exist_ok=True)

with open(
    MODEL_DIR / "class_to_idx.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        train_data.class_to_idx,
        f,
        ensure_ascii=False,
        indent=4
    )

# Thu 1 buoc hoc
images, labels = next(iter(train_loader))

model.eval()

# Chi lop cuoi duoc hoc
outputs = model(images)
loss = criterion(outputs, labels)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("=== CAU HINH HUAN LUYEN ===")
print("Thiet bi: CPU")
print("So lop:", NUM_CLASSES)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Optimizer: Adam")
print("Loss: Weighted CrossEntropyLoss")

print("\n=== KIEM TRA ===")
print("Dau vao:", images.shape)
print("Dau ra:", outputs.shape)
print("Loss:", round(loss.item(), 4))

print("\nDa luu: models/class_to_idx.json")
print("Thu 1 buoc hoc thanh cong!")
