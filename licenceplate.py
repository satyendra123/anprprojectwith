import cv2
from ultralytics import YOLO
import os  # <-- for folder operations

# Make sure the plates folder exists
os.makedirs("plates", exist_ok=True)

# Load YOLO model
model = YOLO("number_plate.pt")

# Open video
cap = cv2.VideoCapture("vehiclenumberplate.mp4")
plate_id = 0  # to save images

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run YOLO detection
    results = model(frame)
    
    for r in results:
        boxes = r.boxes.xyxy  # x1, y1, x2, y2
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            plate_img = frame[y1:y2, x1:x2]
            
            # Save license plate images
            cv2.imwrite(f"plates/plate_{plate_id}.jpg", plate_img)
            plate_id += 1

cap.release()
cv2.destroyAllWindows()
