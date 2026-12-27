# Kiem tra hai cach tien xu ly anh ResNet18

from pathlib import Path
import torch
from PIL import Image

from predict_board_optimized import BoardPredictor

BASE = Path(__file__).resolve().parents[1]
CROP_DIR = BASE / "data" / "crops_final" / "board_v9000"

POSITIONS = ["r03_c00", "r03_c02"]

predictor = BoardPredictor()

for position in POSITIONS:
    path = CROP_DIR / f"{position}.png"

    if not path.is_file():
        print("Khong tim thay:", path)
        continue

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        tensor_standard = predictor.transform(rgb).unsqueeze(0)

    # Lay Tensor tu pipeline toi uu hien tai
    all_images = predictor.load_images(9000)

    row = int(position[1:3])
    col = int(position[5:7])

    tensor_optimized = all_images[row * 9 + col].unsqueeze(0)

    difference = (
        tensor_standard - tensor_optimized
    ).abs().max().item()

    with torch.inference_mode():
        output_standard = predictor.model(tensor_standard)
        output_optimized = predictor.model(tensor_optimized)

        prob_standard = torch.softmax(output_standard, dim=1)[0]
        prob_optimized = torch.softmax(output_optimized, dim=1)[0]

    scores, indices = torch.topk(prob_optimized, 3)

    print(f"\nVI TRI: {position}")
    print(f"Sai khac Tensor: {difference:.8f}")
    print(
        "Sai khac xac suat:",
        (prob_standard - prob_optimized).abs().max().item()
    )

    for score, index in zip(scores, indices):
        print(
            predictor.classes[index.item()],
            f"{score.item() * 100:.2f}%"
        )