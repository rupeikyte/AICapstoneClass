"""
Camera.py integrates a trained YOLO26 model with a local devide camera (numbered 0).
The majority of this code has been created by Prof. Susan Fox
Adapted by Ruta, Rama and Timna on 2026-12-09.
"""  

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
    # passes in the model
    results = model(img, stream=True)
    # displays the result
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