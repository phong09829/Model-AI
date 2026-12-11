
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Duong dan
BASE = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE / "data/splits/train"

# Chuan hoa anh
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Doc dataset
train_data = datasets.ImageFolder(
    TRAIN_DIR, transform=transform
)

if len(train_data.classes) != 15:
    raise RuntimeError("Dataset phai co 15 lop!")

loader = DataLoader(
    train_data,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

# Tai ResNet18 da hoc ImageNet
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Thay lop cuoi thanh 15 lop
features = model.fc.in_features
model.fc = nn.Linear(features, 15)

# Chay thu tren CPU
model = model.to("cpu")
model.eval()

images, labels = next(iter(loader))

with torch.no_grad():
    outputs = model(images)

print("=== MO HINH RESNET18 ===")
print("So lop:", len(train_data.classes))
print("Dau vao:", images.shape)
print("Dau ra:", outputs.shape)
print("Lop cuoi:", model.fc)

print("\n=== NHAN CUA DATASET ===")
for name, index in train_data.class_to_idx.items():
    print(index, ":", name)

print("\nKiem tra ResNet18 thanh cong!")
