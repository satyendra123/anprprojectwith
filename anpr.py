'''
import cv2
import re
import time
from ultralytics import YOLO
from paddleocr import PaddleOCR
from datetime import datetime
from collections import Counter

# ---------------- LOAD MODELS ----------------
model = YOLO('number_plate.pt')
ocr = PaddleOCR(use_textline_orientation=False, lang='en')

cap = cv2.VideoCapture('vehiclenumberplate.mp4')

# ---------------- TEXT HELPERS ----------------
def clean_text(text):
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)
    return text

# ---------------- IOU FUNCTION ----------------
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

# ---------------- CUSTOM NMS ----------------
def apply_nms(boxes, scores, iou_threshold=0.5):
    boxes = boxes.copy()
    scores = scores.copy()
    final_boxes = []

    while boxes:
        best_idx = scores.index(max(scores))
        best_box = boxes[best_idx]
        final_boxes.append(best_box)

        remove_idxs = []
        for i, box in enumerate(boxes):
            if i == best_idx:
                continue
            if iou(best_box, box) > iou_threshold:
                remove_idxs.append(i)

        for idx in sorted(remove_idxs + [best_idx], reverse=True):
            boxes.pop(idx)
            scores.pop(idx)

    return final_boxes

# ---------------- VOTING ----------------
plate_buffer = []
start_time = time.time()

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 500))
    results = model.predict(frame, conf=0.4, iou=0.4, verbose=False)

    # --------- Collect boxes and confidence ---------
    boxes = []
    scores = []

    for b, conf in zip(results[0].boxes.xyxy, results[0].boxes.conf):
        x1, y1, x2, y2 = map(int, b)
        boxes.append([x1, y1, x2, y2])
        scores.append(float(conf))

    # --------- Apply NMS ---------
    filtered_boxes = apply_nms(boxes, scores)

    # --------- Process filtered boxes ---------
    for (x1, y1, x2, y2) in filtered_boxes:

        pad = 10
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(frame.shape[1], x2 + pad)
        y2 = min(frame.shape[0], y2 + pad)

        plate_crop = frame[y1:y2, x1:x2]

        # Preprocessing for PaddleOCR
        plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2)
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        plate_crop = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        result = ocr.ocr(plate_crop, cls=False)

        # ---- SAFE CHECK ----
        if result is not None and len(result) > 0 and result[0] is not None and len(result[0]) > 0:
            text = result[0][0][1][0]
            text = clean_text(text)

            if len(text) >= 6:
                plate_buffer.append(text)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # ---------------- VOTE EVERY 3 SECONDS ----------------
    if time.time() - start_time > 3:
        if plate_buffer:
            final_plate = Counter(plate_buffer).most_common(1)[0][0]

            dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open("car_plate_data.txt", "a") as f:
                f.write(f"{final_plate}\t{dt}\n")
            print("FINAL PLATE:", final_plate)

        plate_buffer = []
        start_time = time.time()

    cv2.imshow("ANPR Live", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
'''

'''
import cv2
import numpy as np
import os
import time
import re
from ultralytics import YOLO
from paddleocr import PaddleOCR
from datetime import datetime
from collections import Counter
import requests

STATE_CODES = {
    "AP": "Andhra Pradesh","AR": "Arunachal Pradesh","AS": "Assam","BR": "Bihar",
    "CG": "Chhattisgarh","GA": "Goa","GJ": "Gujarat","HR": "Haryana",
    "HP": "Himachal Pradesh","JK": "Jammu & Kashmir","JH": "Jharkhand",
    "KA": "Karnataka","KL": "Kerala","MP": "Madhya Pradesh","MH": "Maharashtra",
    "MN": "Manipur","ML": "Meghalaya","MZ": "Mizoram","NL": "Nagaland",
    "OD": "Odisha","PB": "Punjab","RJ": "Rajasthan","SK": "Sikkim",
    "TN": "Tamil Nadu","TG": "Telangana","TR": "Tripura","UP": "Uttar Pradesh",
    "UT": "Uttarakhand","WB": "West Bengal","DL": "Delhi","CH": "Chandigarh",
    "AN": "Andaman & Nicobar","DN": "Dadra & Nagar Haveli","DD": "Daman & Diu",
    "LD": "Lakshadweep","PY": "Puducherry"
}

# ---------------- LOAD MODELS ----------------
yolo_model = YOLO('number_plate.pt')
ocr_model = PaddleOCR(use_textline_orientation=False, lang='en')

# ---------------- LOAD KNN ----------------
samples = np.load("knn_samples.npy")
responses = np.load("knn_responses.npy")

knn = cv2.ml.KNearest_create()
knn.train(samples, cv2.ml.ROW_SAMPLE, responses)

# ---------------- FRAME QUALITY FOR GENAI ----------------
def frame_quality_score(frame, plate_box):
    x1, y1, x2, y2 = plate_box

    plate_area = (x2 - x1) * (y2 - y1)
    frame_area = frame.shape[0] * frame.shape[1]
    area_score = plate_area / frame_area

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    return area_score * 1000 + sharpness * 0.001

# ---------------- API CALL ----------------

def analyze_vehicle_via_api(frame, plate):
    _, buf = cv2.imencode(".jpg", frame)

    res = requests.post(
        "http://127.0.0.1:5000/analyze",
        files={"image": ("frame.jpg", buf.tobytes(), "image/jpeg")},
        data={"plate": plate},
        timeout=60
    )

    return res.json()["result"]

# ---------------- KNN CHAR ----------------
def recognize_char_knn(char_img):
    char_img = cv2.resize(char_img, (40, 40))
    _, char_img = cv2.threshold(char_img, 128, 255, cv2.THRESH_BINARY)
    char_flat = char_img.flatten().astype(np.float32)
    _, result, _, _ = knn.findNearest(char_flat.reshape(1, -1), k=3)
    return chr(int(result[0][0]))

def clean_text(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if len(text) >= 2 and text[:2] not in STATE_CODES:
        return ""
    return text[:10]

# ---------------- IOU + NMS ----------------
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def apply_nms(boxes, scores, iou_thresh=0.5):
    boxes = boxes.copy()
    scores = scores.copy()
    final_boxes = []
    while boxes:
        best_idx = scores.index(max(scores))
        best_box = boxes[best_idx]
        final_boxes.append(best_box)
        remove_idxs = [i for i, box in enumerate(boxes) if i != best_idx and iou(best_box, box) > iou_thresh]
        for idx in sorted(remove_idxs + [best_idx], reverse=True):
            boxes.pop(idx)
            scores.pop(idx)
    return final_boxes

# ---------------- MAIN LOOP ----------------
cap = cv2.VideoCapture('mycarplate.mp4')

plate_buffer = []
start_time = time.time()

best_frame_for_ai = None
best_conf_score = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 500))
    results = yolo_model.predict(frame, conf=0.4, iou=0.4, verbose=False)

    boxes, scores = [], []
    for b, conf in zip(results[0].boxes.xyxy, results[0].boxes.conf):
        x1, y1, x2, y2 = map(int, b)
        boxes.append([x1, y1, x2, y2])
        scores.append(float(conf))

    filtered_boxes = apply_nms(boxes, scores)

    for (x1, y1, x2, y2) in filtered_boxes:
        pad = 10
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)

        plate_crop = frame[y1:y2, x1:x2]
        ocr_result = ocr_model.ocr(plate_crop, cls=False)

        plate_text = ""
        for line in ocr_result:
            for box, (char, score) in line:
                x_min = int(min([pt[0] for pt in box]))
                y_min = int(min([pt[1] for pt in box]))
                x_max = int(max([pt[0] for pt in box]))
                y_max = int(max([pt[1] for pt in box]))
                char_img = cv2.cvtColor(plate_crop[y_min:y_max, x_min:x_max], cv2.COLOR_BGR2GRAY)

                if score < 0.5:
                    char = recognize_char_knn(char_img)
                plate_text += char

        plate_text = clean_text(plate_text)

        if len(plate_text) >= 6:
            plate_buffer.append(plate_text)

            # -------- BEST FRAME SELECTION FOR GENAI --------
            quality = frame_quality_score(frame, (x1, y1, x2, y2))
            if quality > best_conf_score:
                best_conf_score = quality
                best_frame_for_ai = frame.copy()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, plate_text, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # -------- Voting every 3 seconds --------
    if time.time() - start_time > 3:
        if plate_buffer:
            final_plate = Counter(plate_buffer).most_common(1)[0][0]
            dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            print("FINAL PLATE:", final_plate)

            #if best_frame_for_ai is not None:
                #result = analyze_vehicle_via_api(best_frame_for_ai, final_plate)
                #print(result)

                #with open("vehicle_full_data.txt", "a") as f:
                    #f.write(f"{result['plate_verified']}\t{result['vehicle_color']}\t{result['vehicle_type']}\t{result['brand_model']}\t{result['confidence']}\t{result['notes']}\n\n")


            with open("car_plate_data.txt", "a") as f:
                f.write(f"{final_plate}\t{dt}\n")

        plate_buffer = []
        best_frame_for_ai = None
        best_conf_score = 0
        start_time = time.time()

    cv2.imshow("ANPR Live", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

'''