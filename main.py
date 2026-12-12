
import cv2
import os
import json
import csv
import time
from datetime import datetime
from preprocessing import preprocess_face

# --------------------------------
# 1. Access Logging Configuration
# --------------------------------

LOG_FILE = "access_log.csv"
LOG_COOLDOWN = 5

last_logged = {}

def log_access(person_id, status):

    current_time = time.time()
    log_key = (person_id, status)

    # Prevent duplicate records within 5 seconds
    if log_key in last_logged:
        if current_time - last_logged[log_key] < LOG_COOLDOWN:
            return

    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists or os.path.getsize(LOG_FILE) == 0:
            writer.writerow([
                "Participant ID",
                "Access Status",
                "Date",
                "Time"
            ])

        now = datetime.now()

        writer.writerow([
            person_id,
            status,
            now.strftime("%d-%m-%Y"),
            now.strftime("%H:%M:%S")
        ])

    last_logged[log_key] = current_time

# --------------------------------
# 2. Load Face Detection Model
# --------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Face detector not loaded!")

# --------------------------------
# 3. Load Trained Recognition Model
# --------------------------------

model_file = "models/face_model.yml"
labels_file = "models/labels.json"

if not os.path.exists(model_file):
    raise FileNotFoundError("Face model not found!")

if not os.path.exists(labels_file):
    raise FileNotFoundError("Labels file not found!")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_file)

with open(labels_file, "r") as file:
    label_names = json.load(file)

# --------------------------------
# 4. Start Webcam
# --------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam not available!")

print("Face Recognition System Started")
print("Press Q to Exit")

THRESHOLD = 65

# --------------------------------
# 5. Real-Time Face Recognition
# --------------------------------

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        face_count = len(faces)

        # Project title
        cv2.putText(
            frame,
            "REAL-TIME FACE ACCESS CONTROL",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Date and time
        current_time = datetime.now().strftime(
            "%d-%m-%Y  %H:%M:%S"
        )

        cv2.putText(
            frame,
            current_time,
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2
        )

        # Face count
        cv2.putText(
            frame,
            f"Total Faces: {face_count}",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        if face_count == 0:

            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (15, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # Process detected faces
        for (x, y, w, h) in faces:

            # Extract face
            face = frame[y:y+h, x:x+w]

            # Apply preprocessing
            processed_face = preprocess_face(face)

            # LBPH recognition
            label, confidence = recognizer.predict(
                processed_face
            )

            # Access decision
            if confidence < THRESHOLD:

                person_id = label_names.get(
                    str(label), "Unknown"
                )

                display_text = person_id
                status = "ACCESS GRANTED (DEMO)"
                color = (0, 255, 0)

            else:

                display_text = "Unknown"
                status = "ACCESS DENIED (DEMO)"
                color = (0, 0, 255)

            # Record access decision
            log_access(display_text, status)

            # Face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            # Participant ID
            cv2.putText(
                frame,
                display_text,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            # Access status
            cv2.putText(
                frame,
                status,
                (15, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            # Recognition score
            cv2.putText(
                frame,
                f"LBPH Distance: {confidence:.1f}",
                (15, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

        # Display webcam
        cv2.imshow(
            "Face Access Control System",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    # Release webcam safely
    camera.release()
    cv2.destroyAllWindows()

    print("Face Recognition System Closed")
    print("Access log saved:", os.path.abspath(LOG_FILE))
