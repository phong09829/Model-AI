
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

# 1. DUONG DAN
BASE = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE / "runs/resnet18/best_model.pt"
IMAGE_PATH = BASE / "data/crops_final/board_v28/r03_c02.png"

# 2. NAP MO HINH DA TRAIN
device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]
image_size = checkpoint["image_size"]

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# 3. XU LY ANH GIONG LUC TEST
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

image = Image.open(IMAGE_PATH).convert("RGB")
image = transform(image)
image = image.unsqueeze(0).to(device)

# 4. DU DOAN BANG RESNET18
with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)[0]

# 5. LAY 3 KET QUA CAO NHAT
values, indices = torch.topk(probabilities, 3)

print("Anh:", IMAGE_PATH.name)
print("Ket qua du doan:")

for i in range(3):
    label = classes[indices[i].item()]
    confidence = values[i].item() * 100

    print(f"{i + 1}. {label}: {confidence:.2f}%")
