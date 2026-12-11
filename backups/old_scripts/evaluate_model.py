
import csv
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =============================
# 1. DUONG DAN
# =============================
BASE = Path(__file__).resolve().parent.parent

VAL_DIR = BASE / "data/splits/val"
MODEL_PATH = BASE / "models/resnet18_full_best.pth"
OUTPUT_DIR = BASE / "runs/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
DEVICE = torch.device("cpu")

# =============================
# 2. DOC DU LIEU VALIDATION
# =============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_data = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = val_data.classes
num_classes = len(class_names)

# =============================
# 3. TAI MO HINH DA HUAN LUYEN
# =============================
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if checkpoint["class_to_idx"] != val_data.class_to_idx:
    raise RuntimeError(
        "Thu tu nhan khong khop voi checkpoint!"
    )

model = models.resnet18(weights=None)

model.fc = torch.nn.Linear(
    model.fc.in_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("=== THONG TIN MO HINH ===")
print("Checkpoint epoch:", checkpoint["epoch"])
print("So lop:", num_classes)
print("So anh Validation:", len(val_data))
print("Thiet bi:", DEVICE)

# =============================
# 4. DU DOAN TOAN BO VALIDATION
# =============================
y_true = []
y_pred = []
wrong_images = []

sample_index = 0

with torch.inference_mode():
    for batch_index, (images, labels) in enumerate(
        val_loader, start=1
    ):
        outputs = model(images.to(DEVICE))

        probabilities = torch.softmax(
            outputs, dim=1
        )

        confidence, predictions = (
            probabilities.max(dim=1)
        )

        labels_list = labels.tolist()
        predictions_list = predictions.cpu().tolist()
        confidence_list = confidence.cpu().tolist()

        for true_id, pred_id, conf in zip(
            labels_list,
            predictions_list,
            confidence_list
        ):
            image_path, _ = val_data.samples[
                sample_index
            ]
            sample_index += 1

            y_true.append(true_id)
            y_pred.append(pred_id)

            if true_id != pred_id:
                wrong_images.append({
                    "path": image_path,
                    "true": class_names[true_id],
                    "pred": class_names[pred_id],
                    "confidence": conf
                })

        if batch_index % 20 == 0:
            print(
                f"Da danh gia {sample_index}/"
                f"{len(val_data)} anh",
                flush=True
            )

# =============================
# 5. TINH CAC CHI SO
# =============================
accuracy = accuracy_score(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(num_classes))
)

print("\n=== KET QUA VALIDATION ===")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(
    "Macro Precision:",
    f"{report['macro avg']['precision'] * 100:.2f}%"
)
print(
    "Macro Recall:",
    f"{report['macro avg']['recall'] * 100:.2f}%"
)
print(
    "Macro F1:",
    f"{report['macro avg']['f1-score'] * 100:.2f}%"
)
print("So anh sai:", len(wrong_images))

# =============================
# 6. BAO CAO TUNG LOP
# =============================
print("\n=== PRECISION / RECALL / F1 ===")

with open(
    OUTPUT_DIR / "classification_report.csv",
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "class",
        "precision",
        "recall",
        "f1_score",
        "support"
    ])

    for name in class_names:
        values = report[name]

        precision = values["precision"]
        recall = values["recall"]
        f1 = values["f1-score"]
        support = int(values["support"])

        print(
            f"{name:<18} "
            f"P={precision * 100:5.1f}% "
            f"R={recall * 100:5.1f}% "
            f"F1={f1 * 100:5.1f}%"
        )

        writer.writerow([
            name,
            round(precision, 4),
            round(recall, 4),
            round(f1, 4),
            support
        ])

    for name in ["macro avg", "weighted avg"]:
        values = report[name]
        writer.writerow([
            name,
            round(values["precision"], 4),
            round(values["recall"], 4),
            round(values["f1-score"], 4),
            int(values["support"])
        ])

# =============================
# 7. LUU CONFUSION MATRIX CSV
# =============================
with open(
    OUTPUT_DIR / "confusion_matrix.csv",
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow(["true/pred"] + class_names)

    for i, row in enumerate(cm):
        writer.writerow([
            class_names[i]
        ] + row.tolist())

# =============================
# 8. VE CONFUSION MATRIX
# =============================
fig, ax = plt.subplots(figsize=(14, 12))

im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(num_classes))
ax.set_yticks(range(num_classes))

ax.set_xticklabels(
    class_names,
    rotation=90,
    fontsize=8
)
ax.set_yticklabels(
    class_names,
    fontsize=8
)

ax.set_xlabel("AI du doan")
ax.set_ylabel("Nhan thuc te")
ax.set_title(
    "Confusion Matrix - ResNet18 Validation"
)

for i in range(num_classes):
    for j in range(num_classes):
        value = cm[i, j]

        if value > 0:
            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white"
                    if value > cm.max() / 2
                    else "black"
                )
            )

fig.colorbar(im, ax=ax)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=180
)

plt.close(fig)

# =============================
# 9. LUU DANH SACH ANH SAI
# =============================
wrong_images.sort(
    key=lambda x: x["confidence"],
    reverse=True
)

with open(
    OUTPUT_DIR / "wrong_predictions.csv",
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "image_path",
        "true_class",
        "predicted_class",
        "confidence"
    ])

    for item in wrong_images:
        writer.writerow([
            item["path"],
            item["true"],
            item["pred"],
            round(item["confidence"], 4)
        ])

# =============================
# 10. VE 16 ANH DU DOAN SAI
# =============================
fig, axes = plt.subplots(
    4, 4, figsize=(13, 14)
)

axes = axes.flatten()

for ax in axes:
    ax.axis("off")

for ax, item in zip(axes, wrong_images[:16]):
    with Image.open(item["path"]) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(
        f"That: {item['true']}\n"
        f"AI: {item['pred']}\n"
        f"Tin cay: {item['confidence']:.1%}",
        fontsize=9,
        color="darkred"
    )

fig.suptitle(
    "16 anh du doan sai co do tin cay cao",
    fontsize=14
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "wrong_predictions.png",
    dpi=150
)

plt.close(fig)

# =============================
# 11. IN CAC CAP NHAM LAN NHIEU
# =============================
confusions = []

for i in range(num_classes):
    for j in range(num_classes):
        if i != j and cm[i, j] > 0:
            confusions.append((
                int(cm[i, j]),
                class_names[i],
                class_names[j]
            ))

confusions.sort(reverse=True)

print("\n=== TOP 10 NHAM LAN ===")

for count, true_name, pred_name in confusions[:10]:
    print(
        f"{true_name} -> {pred_name}: "
        f"{count} anh"
    )

print("\n=== HOAN THANH DANH GIA ===")
print("Ket qua luu tai:", OUTPUT_DIR)
