import cv2
import numpy as np
import os

plate_folder = "plates"
char_folder = "characters"
os.makedirs(char_folder, exist_ok=True)

char_id = 0
target_size = 40  # Increase from 20x20 to 40x40

for filename in os.listdir(plate_folder):
    if not filename.lower().endswith((".jpg", ".png")):
        continue

    plate_img = cv2.imread(os.path.join(plate_folder, filename))
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold for better contrast
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find contours of characters
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Sort contours left-to-right
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[0])

    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        if w*h < 100:  # filter very small noise
            continue

        # Add padding around the character
        pad = 5
        x_start = max(x - pad, 0)
        y_start = max(y - pad, 0)
        x_end = min(x + w + pad, thresh.shape[1])
        y_end = min(y + h + pad, thresh.shape[0])

        char_img = thresh[y_start:y_end, x_start:x_end]

        # Resize to larger square while preserving aspect ratio
        h_ratio = char_img.shape[0] / char_img.shape[1]
        if h_ratio > 1:
            new_h = target_size
            new_w = int(target_size / h_ratio)
        else:
            new_w = target_size
            new_h = int(target_size * h_ratio)
        char_img = cv2.resize(char_img, (new_w, new_h))

        # Make square canvas and center the character
        square_img = np.ones((target_size, target_size), dtype=np.uint8) * 0  # black background
        start_x = (target_size - new_w) // 2
        start_y = (target_size - new_h) // 2
        square_img[start_y:start_y+new_h, start_x:start_x+new_w] = char_img

        cv2.imwrite(f"{char_folder}/char_{char_id}.jpg", square_img)
        char_id += 1

print(f"Saved {char_id} character images in '{char_folder}' folder.")
