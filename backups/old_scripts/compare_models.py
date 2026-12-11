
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
VAL_DIR = BASE / "data/splits/val"
MODEL_DIR = BASE / "models"
OUT_DIR = BASE / "runs/model_comparison"

OLD_PATH = MODEL_DIR / "resnet18_full_best.pth"
NEW_PATH = MODEL_DIR / "resnet18_finetuned_best.pth"

BATCH_SIZE = 16
NUM_CLASSES = 15
DEVICE = torch.device("cpu")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. DOC DU LIEU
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

if len(val_data.classes) != NUM_CLASSES:
    raise RuntimeError("Dataset phai co 15 lop!")

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = val_data.classes
y_true = val_data.targets

# 3. TAI MO HINH
def load_model(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Khong tim thay mo hinh: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint["class_to_idx"] != val_data.class_to_idx:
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

    return model, checkpoint["epoch"]

# 4. DU DOAN
def predict(model, name):
    predictions = []
    confidences = []

    with torch.inference_mode():
        for i, (images, _) in enumerate(
            val_loader, start=1
        ):
            outputs = model(images.to(DEVICE))
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = probabilities.max(dim=1)

            predictions.extend(predicted.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())

            if i % 20 == 0:
                count = min(
                    i * BATCH_SIZE,
                    len(val_data)
                )

                print(
                    f"{name}: {count}/{len(val_data)} anh",
                    flush=True
                )

    return predictions, confidences

# 5. DANH GIA
def evaluate(predictions):
    accuracy = accuracy_score(
        y_true,
        predictions
    )

    report = classification_report(
        y_true,
        predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=list(range(NUM_CLASSES))
    )

    return accuracy, report, matrix

# 6. LUU CSV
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

# 7. VE CONFUSION MATRIX
def draw_matrix(matrix, filename, title):
    fig, ax = plt.subplots(figsize=(14, 12))

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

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
    ax.set_title(title)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            value = int(matrix[i, j])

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
                        if value > matrix.max() / 2
                        else "black"
                    )
                )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        OUT_DIR / filename,
        dpi=180
    )

    plt.close(fig)

# 8. VE ANH DU DOAN SAI
def draw_wrong_images(errors):
    fig, axes = plt.subplots(
        4, 4,
        figsize=(13, 14)
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, item in zip(axes.flat, errors[:16]):
        path, true_name, pred_name, confidence = item[:4]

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
        "Anh du doan sai - Fine-tuned",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "remaining_errors.png",
        dpi=150
    )

    plt.close(fig)

# 9. TAI VA DU DOAN HAI MO HINH
old_model, old_epoch = load_model(OLD_PATH)
new_model, new_epoch = load_model(NEW_PATH)

print("=== THONG TIN ===")
print("Validation:", len(val_data))
print("So lop:", NUM_CLASSES)
print("Thiet bi:", DEVICE)
print("Model cu epoch:", old_epoch)
print("Model moi epoch:", new_epoch)

old_pred, old_conf = predict(
    old_model,
    "Model cu"
)

new_pred, new_conf = predict(
    new_model,
    "Model moi"
)

old_acc, old_report, old_cm = evaluate(old_pred)
new_acc, new_report, new_cm = evaluate(new_pred)

# 10. SO SANH KET QUA TONG
print("\n=== SO SANH HAI MODEL ===")

summary_rows = []

for name, accuracy, report in [
    ("old", old_acc, old_report),
    ("finetuned", new_acc, new_report)
]:
    precision = report["macro avg"]["precision"]
    recall = report["macro avg"]["recall"]
    f1 = report["macro avg"]["f1-score"]

    print(f"\n{name.upper()}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro Precision: {precision * 100:.2f}%")
    print(f"Macro Recall: {recall * 100:.2f}%")
    print(f"Macro F1: {f1 * 100:.2f}%")

    summary_rows.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

save_csv(
    "model_summary.csv",
    [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ],
    summary_rows
)

# 11. SO SANH F1 TUNG LOP
print("\n=== F1 TUNG LOP ===")

class_rows = []

for name in class_names:
    old = old_report[name]
    new = new_report[name]

    old_f1 = old["f1-score"]
    new_f1 = new["f1-score"]
    change = (new_f1 - old_f1) * 100

    print(
        f"{name:<18}: "
        f"{old_f1 * 100:.1f}% -> "
        f"{new_f1 * 100:.1f}% "
        f"({change:+.1f} diem %)"
    )

    class_rows.append([
        name,
        int(new["support"]),
        old["precision"],
        new["precision"],
        old["recall"],
        new["recall"],
        old_f1,
        new_f1,
        new_f1 - old_f1
    ])

save_csv(
    "class_comparison.csv",
    [
        "class",
        "support",
        "old_precision",
        "new_precision",
        "old_recall",
        "new_recall",
        "old_f1",
        "new_f1",
        "f1_change"
    ],
    class_rows
)

# 12. SO SANH DU DOAN TUNG ANH
both_correct = 0
fixed_errors = 0
new_errors = 0
both_wrong = 0

prediction_rows = []
remaining_errors = []

for i, (path, true_id) in enumerate(val_data.samples):
    old_ok = old_pred[i] == true_id
    new_ok = new_pred[i] == true_id

    if old_ok and new_ok:
        both_correct += 1

    elif not old_ok and new_ok:
        fixed_errors += 1

    elif old_ok and not new_ok:
        new_errors += 1

    else:
        both_wrong += 1

    true_name = class_names[true_id]
    old_name = class_names[old_pred[i]]
    new_name = class_names[new_pred[i]]

    prediction_rows.append([
        str(path),
        true_name,
        old_name,
        new_name,
        int(old_ok),
        int(new_ok),
        old_conf[i],
        new_conf[i]
    ])

    if not new_ok:
        remaining_errors.append([
            str(path),
            true_name,
            new_name,
            new_conf[i],
            old_name,
            int(old_ok)
        ])

save_csv(
    "predictions_comparison.csv",
    [
        "image_path",
        "true_class",
        "old_prediction",
        "new_prediction",
        "old_correct",
        "new_correct",
        "old_confidence",
        "new_confidence"
    ],
    prediction_rows
)

remaining_errors.sort(
    key=lambda item: item[3],
    reverse=True
)

save_csv(
    "remaining_errors.csv",
    [
        "image_path",
        "true_class",
        "new_prediction",
        "new_confidence",
        "old_prediction",
        "old_correct"
    ],
    remaining_errors
)

# 13. LUU HINH ANH
draw_matrix(
    old_cm,
    "confusion_matrix_old.png",
    "ResNet18 cu - Validation"
)

draw_matrix(
    new_cm,
    "confusion_matrix_finetuned.png",
    "ResNet18 Fine-tuned - Validation"
)

draw_wrong_images(remaining_errors)

# 14. THONG KE LOI NHAN DIEN
print("\n=== SO SANH LOI TUNG ANH ===")
print("Ca hai dung:", both_correct)
print("Model moi sua duoc:", fixed_errors)
print("Model moi phat sinh loi:", new_errors)
print("Ca hai deu sai:", both_wrong)
print("Model moi con sai:", len(remaining_errors))

confusions = []

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if i != j and new_cm[i, j] > 0:
            confusions.append([
                int(new_cm[i, j]),
                class_names[i],
                class_names[j]
            ])

confusions.sort(reverse=True)

print("\n=== NHAM LAN CON LAI ===")

for count, true_name, pred_name in confusions[:10]:
    print(
        f"{true_name} -> {pred_name}: {count} anh"
    )

# 15. HOAN THANH
print("\n=== HOAN THANH ===")
print("Ket qua luu tai:", OUT_DIR)
