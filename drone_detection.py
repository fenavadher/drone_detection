# ==============================================
# Project Name: Drone Navigator's Telemetry System
# Author: Your Name
# Model Used: YOLOv8n
# ==============================================

import cv2
import numpy as np
import time
from ultralytics import YOLO

# -------------------------------
# Load YOLOv8 Nano Model
# -------------------------------
model = YOLO("yolov8n.pt")

# -------------------------------
# Confidence Threshold
# -------------------------------
CONF_THRESHOLD = 0.6


# -------------------------------
# Function: Process Drone Feed
# -------------------------------
def process_drone_feed(source=0):
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Error opening video source")
        return

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for better FPS
        frame = cv2.resize(frame, (640, 640))

        # Run YOLO Inference
        results = model(frame)

        # Get detection results
        boxes = results[0].boxes

        if boxes is not None:

            # Convert to numpy for vectorized processing
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy()

            for i in range(len(xyxy)):

                if conf[i] > CONF_THRESHOLD:

                    x1, y1, x2, y2 = map(int, xyxy[i])

                    # Calculate center point
                    center_x = (x1 + x2) / 2
                    frame_width = frame.shape[1]

                    # Middle 20% region
                    left_limit = frame_width * 0.4
                    right_limit = frame_width * 0.6

                    # Target Lock Logic
                    if left_limit < center_x < right_limit:
                        color = (0, 0, 255)   # Red
                        status = "TARGET LOCK"
                    else:
                        color = (0, 255, 0)   # Green
                        status = "SCANNING"

                    # Simulated distance using height
                    box_height = y2 - y1
                    distance = round(1000 / box_height, 2)

                    # Draw Bounding Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Label
                    label = f"{model.names[int(cls[i])]} | {conf[i]:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Distance Display
                    cv2.putText(frame, f"Distance: {distance} m",
                                (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Status Display
                    cv2.putText(frame, status, (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        # FPS Counter
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time = current_time

        cv2.putText(frame, f"FPS: {int(fps)}",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Drone HUD", frame)

        # Break with Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release Resources
    cap.release()
    cv2.destroyAllWindows()


# -------------------------------
# Run Program
# -------------------------------
process_drone_feed(0)
