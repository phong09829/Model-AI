
import cv2
from pathlib import Path
from datetime import datetime

CAMERA_INDEX = 1
BACKEND = cv2.CAP_MSMF


cap = cv2.VideoCapture(CAMERA_INDEX, BACKEND)

if not cap.isOpened():
    print("Khong mo duoc camera!")
    exit()

folder = Path("data/raw")
folder.mkdir(parents=True, exist_ok=True)

print("Nhan S de chup anh, Q de thoat")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Khong doc duoc anh!")
        break

    cv2.imshow("MODEL-AI - DroidCam", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        name = datetime.now().strftime("day04_%Y%m%d_%H%M%S.png")
        path = folder / name
        cv2.imwrite(str(path), frame)
        print("Da luu:", path)

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
