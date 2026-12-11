
import torch
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Duong dan
BASE = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE / "data/splits"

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
    SPLIT_DIR / "train", transform=transform
)

val_data = datasets.ImageFolder(
    SPLIT_DIR / "val", transform=transform
)

test_data = datasets.ImageFolder(
    SPLIT_DIR / "test", transform=transform
)

# Kiem tra nhan
if not (
    train_data.class_to_idx
    == val_data.class_to_idx
    == test_data.class_to_idx
):
    raise RuntimeError("Nhan giua 3 tap khong khop!")

# Tao DataLoader
train_loader = DataLoader(
    train_data,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

# Thong ke
print("=== SO LUONG ANH ===")
print("Train:", len(train_data))
print("Val:", len(val_data))
print("Test:", len(test_data))

print("\n=== DANH SACH LOP ===")
for name, index in train_data.class_to_idx.items():
    print(index, ":", name)

# Kiem tra 1 batch
images, labels = next(iter(train_loader))

print("\n=== KIEM TRA BATCH ===")
print("Anh:", images.shape)
print("Nhan:", labels.shape)
print("Kieu du lieu:", images.dtype)

print("\nDataLoader hoat dong thanh cong!")
