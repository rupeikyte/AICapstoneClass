import cv2
import ultralytics

from ultralytics import YOLO

ultralytics.checks()

cap = cv2.VideoCapture(0)
model = YOLO("last.pt")

while True:
    ret, img = cap.read()
    if not ret:
        break
    # ADD A PASS TO THE MODEL
    results = model(img, stream=True)
    # DISPLAY THE RESULT
    for result in results:
        annotated_img = result.plot()
        cv2.imshow("Webcam", annotated_img)
        x = cv2.waitKey(10)
    if x != -1:
        ch = chr(x)
        print(x, chr(x))
        if ch == 'q':
            break

cap.release()