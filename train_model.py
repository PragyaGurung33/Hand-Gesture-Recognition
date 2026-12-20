import os

# 1. SILENCE ALL MEDIAPIPE & TENSORFLOW LOGS/TELEMETRY
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

DATASET_PATH = "leapGestRecog"
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Please place 'hand_landmarker.task' in {os.getcwd()}")

# 2. INITIALIZE DETECTOR
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

X, y = [], []
labels = {}
label_id = 0

print("\n--- Step 1: Gathering dataset images ---")
image_paths = []

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    for gesture in os.listdir(person_path):
        gesture_path = os.path.join(person_path, gesture)
        if not os.path.isdir(gesture_path):
            continue

        if gesture not in labels:
            labels[gesture] = label_id
            label_id += 1

        for img_name in os.listdir(gesture_path):
            img_path = os.path.join(gesture_path, img_name)
            image_paths.append((img_path, labels[gesture]))

print(f"Found {len(image_paths)} total images across {len(labels)} classes.")

print("\n--- Step 2: Extracting 3D Hand Landmarks ---")

# Process images with progress bar
for img_path, label in tqdm(image_paths, desc="Processing Images"):
    img = cv2.imread(img_path)
    if img is None:
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    
    results = detector.detect(mp_image)

    if results.hand_landmarks:
        hand = results.hand_landmarks[0]
        base_x = hand[0].x
        base_y = hand[0].y

        # Relative landmarks normalized to wrist position
        lm_list = []
        for lm in hand:
            lm_list.append(lm.x - base_x)
            lm_list.append(lm.y - base_y)

        X.append(lm_list)
        y.append(label)

X = np.array(X)
y = to_categorical(np.array(y))

print(f"\nSuccessfully extracted landmarks from {len(X)} hands.")

if len(X) == 0:
    print("Error: No hands detected in dataset images! Check dataset path.")
    exit()

# 3. SPLIT & TRAIN
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
)

print("\n--- Step 3: Training Neural Network ---")
model = Sequential([
    Dense(128, activation='relu', input_shape=(42,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=40, batch_size=32, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print(f"\nFinal Landmark Model Accuracy: {acc * 100:.2f}%")

# 4. SAVE MODEL & LABELS
model.save("gesture_landmark_model.h5")

with open("labels.txt", "w") as f:
    for key in sorted(labels, key=labels.get):
        f.write(key + "\n")

print("\nModel saved successfully as 'gesture_model.h5'!")