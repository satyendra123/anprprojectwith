import cv2
import numpy as np
import os

DATASET_PATH = "characters"

samples = []
responses = []

# Loop through each folder (label)
for label in os.listdir(DATASET_PATH):
    folder = os.path.join(DATASET_PATH, label)
    
    if not os.path.isdir(folder):
        continue

    print(f"Reading label: {label}")

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print("Failed to read:", img_path)
            continue

        img = cv2.resize(img, (40, 40))

        _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)

        img_flatten = img.flatten().astype(np.float32)

        samples.append(img_flatten)
        responses.append(ord(label))

samples = np.array(samples, dtype=np.float32)
responses = np.array(responses, dtype=np.float32)

print("Samples shape:", samples.shape)
print("Responses shape:", responses.shape)

knn = cv2.ml.KNearest_create()
knn.train(samples, cv2.ml.ROW_SAMPLE, responses)

# Save trained data (optional)
np.save("knn_samples.npy", samples)
np.save("knn_responses.npy", responses)
print("✅ KNN training completed and data saved")
