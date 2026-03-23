import cv2
import numpy as np
import time
import re
from ultralytics import YOLO
from datetime import datetime
from collections import Counter

# ---------------- STATE CODES ----------------
STATE_CODES = {
    "AP":"Andhra Pradesh","AR":"Arunachal Pradesh","AS":"Assam","BR":"Bihar",
    "CG":"Chhattisgarh","GA":"Goa","GJ":"Gujarat","HR":"Haryana",
    "HP":"Himachal Pradesh","JK":"Jammu & Kashmir","JH":"Jharkhand",
    "KA":"Karnataka","KL":"Kerala","MP":"Madhya Pradesh","MH":"Maharashtra",
    "MN":"Manipur","ML":"Meghalaya","MZ":"Mizoram","NL":"Nagaland",
    "OD":"Odisha","PB":"Punjab","RJ":"Rajasthan","SK":"Sikkim",
    "TN":"Tamil Nadu","TG":"Telangana","TR":"Tripura","UP":"Uttar Pradesh",
    "UT":"Uttarakhand","WB":"West Bengal","DL":"Delhi","CH":"Chandigarh",
    "AN":"Andaman & Nicobar","DN":"Dadra & Nagar Haveli","DD":"Daman & Diu",
    "LD":"Lakshadweep","PY":"Puducherry"
}

# ---------------- LOAD YOLO ----------------
yolo_model = YOLO('number_plate.pt')

# ---------------- LOAD SVM ----------------
svm = cv2.ml.SVM_load('char_svm.dat')
label = ['0','1','2','3','4','5','6','7','8','9',
         'A','B','C','D','E','F','G','H','J','K','L',
         'M','N','P','Q','R','S','T','U','V','X','Y','Z']

# ---------------- HOG + DESKEW ----------------
SZ = 20
bin_n = 16
affine_flags = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR

def deskew(img):
    m = cv2.moments(img)
    if abs(m['mu02']) < 1e-2:
        return img.copy()
    skew = m['mu11']/m['mu02']
    M = np.float32([[1, skew, -0.5*SZ*skew], [0, 1, 0]])
    return cv2.warpAffine(img, M, (SZ, SZ), flags=affine_flags)

def hog(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    bins = np.int32(bin_n*ang/(2*np.pi))
    bin_cells = bins[:10,:10], bins[10:,:10], bins[:10,10:], bins[10:,10:]
    mag_cells = mag[:10,:10], mag[10:,:10], mag[:10,10:], mag[10:,10:]
    hists = [np.bincount(b.ravel(), m.ravel(), bin_n)
             for b, m in zip(bin_cells, mag_cells)]
    return np.hstack(hists)

# ---------------- PREPROCESS PLATE (CRITICAL FIX) ----------------
def preprocess_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 5
    )

    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    return thresh

# ---------------- CLEAN TEXT ----------------
def clean_text(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if len(text) >= 2 and text[:2] not in STATE_CODES:
        return ""
    return text[:10]

# ---------------- SVM PLATE RECOGNITION ----------------
def recognize_plate_svm(plate_crop):
    thresh = preprocess_plate(plate_crop)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    chars = []
    boxes = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        if h < 20 or w < 5:
            continue
        if w/h < 0.1 or w/h > 1.2:
            continue

        char = thresh[y:y+h, x:x+w]
        char = cv2.resize(char, (20,20))
        char = deskew(char)

        feature = hog(char)
        chars.append(feature)
        boxes.append((x,y,w,h))

    if not chars:
        return ""

    boxes, chars = zip(*sorted(zip(boxes, chars),
                               key=lambda b: b[0][0]))

    chars = np.float32(chars).reshape(-1,64)
    result = svm.predict(chars)[1].ravel()

    plate_text = ''.join([label[int(r)] for r in result])
    return plate_text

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
        remove_idxs = [i for i, box in enumerate(boxes)
                       if i != best_idx and iou(best_box, box) > iou_thresh]
        for idx in sorted(remove_idxs + [best_idx], reverse=True):
            boxes.pop(idx)
            scores.pop(idx)
    return final_boxes

# ---------------- MAIN LOOP ----------------
cap = cv2.VideoCapture('mycarplate.mp4')

plate_buffer = []
start_time = time.time()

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
        x1, y1 = max(0, x1-pad), max(0, y1-pad)
        x2, y2 = min(frame.shape[1], x2+pad), min(frame.shape[0], y2+pad)

        plate_crop = frame[y1:y2, x1:x2]

        plate_text = recognize_plate_svm(plate_crop)
        plate_text = clean_text(plate_text)

        if len(plate_text) >= 6:
            plate_buffer.append(plate_text)

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, plate_text, (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # -------- Voting every 3 seconds --------
    if time.time() - start_time > 3:
        if plate_buffer:
            final_plate = Counter(plate_buffer).most_common(1)[0][0]
            dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            print("FINAL PLATE:", final_plate)

            with open("car_plate_data.txt", "a") as f:
                f.write(f"{final_plate}\t{dt}\n")

        plate_buffer = []
        start_time = time.time()

    cv2.imshow("ANPR Live", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
