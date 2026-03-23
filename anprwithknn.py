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

cap = cv2.VideoCapture('new_vehicle.mp4')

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