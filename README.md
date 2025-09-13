# object-detection-project
from ultralytics import YOLO
import cv2
import cvzone

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height

# Load YOLO model
model = YOLO('yolov8n.pt')  # You can change this to yolov8s.pt, yolov8m.pt, etc.

while True:
    success, img = cap.read()
    if not success:
        break

    # Run YOLO detection
    results = model(img, stream=True)

    # Draw detections
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
            conf = float(box.conf[0])  # Confidence
            cls = int(box.cls[0])  # Class ID

            # Draw box with cvzone
            cvzone.cornerRect(img, (x1, y1, x2 - x1, y2 - y1), l=9)
            cvzone.putTextRect(img, f'{model.names[cls]} {conf:.2f}', (x1, y1 - 10), scale=0.8)

    # Show frame
    cv2.imshow("YOLO Webcam", img)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
