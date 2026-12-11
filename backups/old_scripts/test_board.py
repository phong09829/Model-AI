
import cv2
import json
import numpy as np
from pathlib import Path

# Duong dan
BASE = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE / "data/raw/board_v2.png"
CONFIG_PATH = BASE / "configs/board.json"
OUTPUT_DIR = BASE / "runs/board_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise FileNotFoundError(f"Khong tim thay anh: {IMAGE_PATH}")

result = image.copy()

# Khoi tao ArUco
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector = cv2.aruco.ArucoDetector(dictionary, params)

# Thu nhan dien tren anh xam va CLAHE
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

variants = [
    ("gray", gray),
    ("clahe", clahe.apply(gray))
]

best_corners = []
best_ids = None

for name, img in variants:
    corners, ids, _ = detector.detectMarkers(img)
    count = 0 if ids is None else len(ids)

    print(f"{name}: {count} marker")

    if count > (0 if best_ids is None else len(best_ids)):
        best_corners = corners
        best_ids = ids

# Doc cau hinh da hieu chuan
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

marker_corners_mm = config.get("marker_corners_mm")

if not marker_corners_mm:
    raise RuntimeError("Chua hieu chuan ban co!")

world_points = []
image_points = []
used_ids = []

# Lay toa do cac marker
if best_ids is not None:
    print("Marker tim thay:", best_ids.flatten().tolist())
    cv2.aruco.drawDetectedMarkers(result, best_corners, best_ids)

    for corners, marker_id in zip(best_corners, best_ids.flatten()):
        marker_id = str(int(marker_id))

        if marker_id not in marker_corners_mm:
            continue

        world_corners = np.array(
            marker_corners_mm[marker_id], dtype=np.float32
        )

        if world_corners.shape != (4, 2):
            continue

        world_points.extend(world_corners)
        image_points.extend(corners.reshape(4, 2))
        used_ids.append(marker_id)
else:
    print("Khong tim thay marker!")

print("Marker su dung:", used_ids)

# Tinh homography va ve luoi
if len(used_ids) >= 3:
    world = np.array(world_points, dtype=np.float32)
    pixels = np.array(image_points, dtype=np.float32)

    H, mask = cv2.findHomography(world, pixels, cv2.RANSAC, 3.0)

    if H is not None and mask is not None:
        inliers = mask.ravel().astype(bool)

        projected = cv2.perspectiveTransform(
            world.reshape(-1, 1, 2), H
        ).reshape(-1, 2)

        errors = np.linalg.norm(projected - pixels, axis=1)

        print(f"So goc dung: {inliers.sum()}/{len(inliers)}")

        if inliers.any():
            print(f"Sai so TB: {errors[inliers].mean():.2f} px")

        if inliers.sum() >= 9:
            dx = float(config["spacing_x_mm"])
            dy = float(config["spacing_y_mm"])

            grid = np.array(
                [[col * dx, row * dy]
                 for row in range(10)
                 for col in range(9)],
                dtype=np.float32
            ).reshape(-1, 1, 2)

            grid_pixels = cv2.perspectiveTransform(grid, H)

            for point in grid_pixels:
                x, y = np.rint(point[0]).astype(int)
                cv2.circle(result, (int(x), int(y)), 4, (0, 255, 0), -1)

            # Danh dau huong ban co
            x0, y0 = np.rint(grid_pixels[0, 0]).astype(int)
            x1, y1 = np.rint(grid_pixels[-1, 0]).astype(int)

            cv2.putText(result, "(0,0)", (int(x0) + 8, int(y0) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cv2.putText(result, "(8,9)", (int(x1) + 8, int(y1) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            print("Da ve 90 giao diem!")
        else:
            print("Khong du diem phu hop de ve luoi.")
    else:
        print("Khong tinh duoc homography!")
else:
    print("Can it nhat 3 marker de ve luoi.")

# Luu va hien thi ket qua
output_path = OUTPUT_DIR / "annotated.png"
cv2.imwrite(str(output_path), result)

print("Da luu:", output_path)

cv2.imshow("MODEL-AI - Board Detection", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
