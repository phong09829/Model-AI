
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

# 1. CAU HINH
BASE = Path(__file__).resolve().parent.parent
TEST_DIR = BASE / "data/splits/test"
MODEL_PATH = BASE / "models/resnet18_finetuned_best.pth"
OUT_DIR = BASE / "runs/test_evaluation"

BATCH_SIZE = 16
NUM_CLASSES = 15
DEVICE = torch.device("cpu")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. DOC DU LIEU TEST
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_data = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

if len(test_data.classes) != NUM_CLASSES:
    raise RuntimeError("Dataset phai co 15 lop!")

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = test_data.classes
y_true = test_data.targets

# 3. TAI MO HINH
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Khong tim thay model: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if checkpoint["class_to_idx"] != test_data.class_to_idx:
    raise RuntimeError("Thu tu nhan khong khop!")

model = models.resnet18(weights=None)

model.fc = torch.nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("=== THONG TIN TEST ===")
print("Checkpoint epoch:", checkpoint["epoch"])
print("So lop:", NUM_CLASSES)
print("So anh Test:", len(test_data))
print("Thiet bi:", DEVICE)

# 4. DU DOAN TOAN BO TEST
y_pred = []
confidences = []

with torch.inference_mode():
    for batch_id, (images, labels) in enumerate(
        test_loader, start=1
    ):
        outputs = model(images.to(DEVICE))
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = probabilities.max(dim=1)

        y_pred.extend(predicted.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())

        if batch_id % 20 == 0:
            count = min(
                batch_id * BATCH_SIZE,
                len(test_data)
            )
            print(
                f"Da danh gia {count}/{len(test_data)} anh",
                flush=True
            )

# 5. TINH CHI SO
accuracy = accuracy_score(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

macro_precision = report["macro avg"]["precision"]
macro_recall = report["macro avg"]["recall"]
macro_f1 = report["macro avg"]["f1-score"]

correct_count = int((cm.diagonal()).sum())
wrong_count = len(test_data) - correct_count

print("\n=== KET QUA TEST ===")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro Precision: {macro_precision * 100:.2f}%")
print(f"Macro Recall: {macro_recall * 100:.2f}%")
print(f"Macro F1: {macro_f1 * 100:.2f}%")
print("So anh dung:", correct_count)
print("So anh sai:", wrong_count)

# 6. LUU FILE CSV
def save_csv(filename, header, rows):
    with open(
        OUT_DIR / filename,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

save_csv(
    "test_summary.csv",
    [
        "checkpoint_epoch",
        "total_images",
        "correct_images",
        "wrong_images",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ],
    [[
        checkpoint["epoch"],
        len(test_data),
        correct_count,
        wrong_count,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1
    ]]
)

# 7. BAO CAO TUNG LOP
print("\n=== PRECISION / RECALL / F1 TUNG LOP ===")

class_rows = []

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
        f"F1={f1 * 100:5.1f}% "
        f"({support} anh)"
    )

    class_rows.append([
        name,
        precision,
        recall,
        f1,
        support
    ])

for name in ["macro avg", "weighted avg"]:
    values = report[name]
    class_rows.append([
        name,
        values["precision"],
        values["recall"],
        values["f1-score"],
        int(values["support"])
    ])

save_csv(
    "classification_report.csv",
    ["class", "precision", "recall", "f1", "support"],
    class_rows
)

# 8. LUU CONFUSION MATRIX
save_csv(
    "confusion_matrix.csv",
    ["true/pred"] + class_names,
    [
        [class_names[i]] + cm[i].tolist()
        for i in range(NUM_CLASSES)
    ]
)

fig, ax = plt.subplots(figsize=(14, 12))
image = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))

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
ax.set_title("Confusion Matrix - ResNet18 Test")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        value = int(cm[i, j])

        if value > 0:
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white"
                    if value > cm.max() / 2
                    else "black"
                )
            )

fig.colorbar(image, ax=ax)
fig.tight_layout()
fig.savefig(
    OUT_DIR / "confusion_matrix.png",
    dpi=180
)
plt.close(fig)

# 9. LUU DU DOAN TUNG ANH
prediction_rows = []
wrong_images = []

for i, (path, true_id) in enumerate(test_data.samples):
    true_name = class_names[true_id]
    pred_name = class_names[y_pred[i]]
    confidence = confidences[i]

    is_correct = true_id == y_pred[i]

    prediction_rows.append([
        str(path),
        true_name,
        pred_name,
        confidence,
        int(is_correct)
    ])

    if not is_correct:
        wrong_images.append([
            str(path),
            true_name,
            pred_name,
            confidence
        ])

save_csv(
    "predictions.csv",
    [
        "image_path",
        "true_class",
        "predicted_class",
        "confidence",
        "correct"
    ],
    prediction_rows
)

wrong_images.sort(
    key=lambda item: item[3],
    reverse=True
)

save_csv(
    "wrong_predictions.csv",
    [
        "image_path",
        "true_class",
        "predicted_class",
        "confidence"
    ],
    wrong_images
)

# 10. VE ANH DU DOAN SAI
fig, axes = plt.subplots(
    4, 4,
    figsize=(13, 14)
)

for ax in axes.flat:
    ax.axis("off")

for ax, item in zip(axes.flat, wrong_images[:16]):
    path, true_name, pred_name, confidence = item

    with Image.open(path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(
        f"That: {true_name}\n"
        f"AI: {pred_name}\n"
        f"Tin cay: {confidence:.1%}",
        fontsize=9,
        color="darkred"
    )

fig.suptitle(
    "Anh du doan sai - Test",
    fontsize=14
)
fig.tight_layout()
fig.savefig(
    OUT_DIR / "wrong_predictions.png",
    dpi=150
)
plt.close(fig)

# 11. THONG KE NHAM LAN
confusions = []

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if i != j and cm[i, j] > 0:
            confusions.append([
                int(cm[i, j]),
                class_names[i],
                class_names[j]
            ])

confusions.sort(reverse=True)

print("\n=== NHAM LAN TREN TEST ===")

if not confusions:
    print("Khong co anh du doan sai!")

for count, true_name, pred_name in confusions[:10]:
    print(
        f"{true_name} -> {pred_name}: {count} anh"
    )

# 12. HOAN THANH
print("\n=== HOAN THANH DANH GIA TEST ===")
print("Ket qua luu tai:", OUT_DIR)
