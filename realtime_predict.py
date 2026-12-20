import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model

MODEL_PATH = "hand_landmarker.task"

# Load model and labels
gesture_model = load_model("gesture_landmark_model.h5")

with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f]

# Initialize MediaPipe HandLandmarker Task
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

print("Starting Webcam... Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    results = detector.detect(mp_image)

    if results.hand_landmarks:
        hand = results.hand_landmarks[0]
        h, w, _ = frame.shape

        # Draw green landmark circles on joints
        for lm in hand:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

        # Normalize relative to wrist (landmark 0)
        base_x = hand[0].x
        base_y = hand[0].y

        lm_list = []
        for lm in hand:
            lm_list.append(lm.x - base_x)
            lm_list.append(lm.y - base_y)

        # Predict gesture class
        lm_array = np.array(lm_list).reshape(1, -1)
        prediction = gesture_model.predict(lm_array, verbose=0)
        class_id = np.argmax(prediction)
        confidence = np.max(prediction)

        gesture = labels[class_id]

        if confidence > 0.5:
            cv2.putText(frame, f"{gesture} ({confidence * 100:.1f}%)", 
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Detecting...", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()