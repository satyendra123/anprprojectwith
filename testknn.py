'''
import cv2
import numpy as np

# ---------------- LOAD KNN ----------------
samples = np.load("knn_samples.npy")
responses = np.load("knn_responses.npy")

knn = cv2.ml.KNearest_create()
knn.train(samples, cv2.ml.ROW_SAMPLE, responses)

def recognize_char_knn(char_img):
    char_img = cv2.resize(char_img, (40, 40))
    _, char_img = cv2.threshold(char_img, 128, 255, cv2.THRESH_BINARY)
    char_flat = char_img.flatten().astype(np.float32)
    _, result, _, _ = knn.findNearest(char_flat.reshape(1, -1), k=3)
    return chr(int(result[0][0]))

# ---------------- PREPROCESS (TEXT BAND ONLY) ----------------
def preprocess_plate(plate):
    plate = cv2.resize(plate, (300, 80))
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    gray = gray[int(h*0.25):int(h*0.75), :]

    gray = cv2.equalizeHist(gray)

    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # ---- THE MAGIC STEP ----
    # Vertical erosion to split touching characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 5))
    th = cv2.erode(th, kernel, iterations=1)

    return th


# ---------------- SEGMENT CHARACTERS ----------------
def segment_characters(thresh):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    chars = []

    H, W = thresh.shape

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Character filter (very important)
        if h > H * 0.5 and 10 < w < 60:
            char = thresh[y:y+h, x:x+w]
            chars.append((x, char))

    chars = sorted(chars, key=lambda c: c[0])
    return [c[1] for c in chars]

# ---------------- TEST ----------------
plate = cv2.imread("plate_test.jpg")

th = preprocess_plate(plate)
cv2.imshow("Threshold", th)

chars = segment_characters(th)

plate_text = ""
for i, ch in enumerate(chars):
    pred = recognize_char_knn(ch)
    plate_text += pred

    cv2.imshow(f"char_{i}", ch)
    print(f"Char {i}: {pred}")

print("\nPredicted Plate:", plate_text)

cv2.waitKey(0)
cv2.destroyAllWindows()

'''

# train_char_svm.py
import cv2
import numpy as np
import os

SZ = 20
bin_n = 16

def deskew(img):
    m = cv2.moments(img)
    if abs(m['mu02']) < 1e-2:
        return img.copy()
    skew = m['mu11']/m['mu02']
    M = np.float32([[1, skew, -0.5*SZ*skew], [0, 1, 0]])
    return cv2.warpAffine(img, M, (SZ, SZ))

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

dataset = "char_dataset"
labels = sorted(os.listdir(dataset))

samples = []
responses = []

for label in labels:
    folder = os.path.join(dataset, label)
    for file in os.listdir(folder):
        if not file.endswith(".jpg"):
            continue

        img = cv2.imread(os.path.join(folder, file), 0)
        img = cv2.resize(img, (20,20))
        _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)

        img = deskew(img)
        h = hog(img)

        samples.append(h)
        responses.append(labels.index(label))

samples = np.float32(samples)
responses = np.array(responses)

svm = cv2.ml.SVM_create()
svm.setKernel(cv2.ml.SVM_LINEAR)
svm.setType(cv2.ml.SVM_C_SVC)
svm.setC(2.5)
svm.train(samples, cv2.ml.ROW_SAMPLE, responses)
svm.save("char_svm.dat")

print("SVM training completed")
