
import cv2
from pathlib import Path

# Thu muc luu marker
folder = Path("assets/markers")
folder.mkdir(parents=True, exist_ok=True)

# Bo marker ArUco 4x4
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

# Tao marker ID 0, 1, 2, 3
for marker_id in range(4):
    marker = cv2.aruco.generateImageMarker(
        dictionary, marker_id, 400
    )

    path = folder / f"marker_{marker_id}.png"
    cv2.imwrite(str(path), marker)

    print("Da tao:", path)

print("Hoan thanh!")
