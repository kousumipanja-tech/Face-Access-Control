
import cv2
import os
import re
from preprocessing import preprocess_face

# --------------------------------
# 1. Load Face Detection Model
# --------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Could not load Haar Cascade.")

# --------------------------------
# 2. Get Participant ID
# --------------------------------

person_id = input(
    "Enter participant ID (example: user_01): "
).strip()

if not re.fullmatch(r"user_[0-9]+", person_id):
    raise ValueError("Use an ID like user_01.")

# --------------------------------
# 3. Create Participant Folder
# --------------------------------

folder = os.path.join("dataset", person_id)
os.makedirs(folder, exist_ok=True)

# Continue numbering instead of overwriting samples
existing_files = [
    name for name in os.listdir(folder)
    if re.fullmatch(r"[0-9]+\.jpg", name)
]

count = max(
    [int(name[:-4]) for name in existing_files],
    default=-1
) + 1

# --------------------------------
# 4. Start Webcam
# --------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot open webcam.")

print("Press S to save a face sample.")
print("Press Q to finish.")

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame.")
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

        # Display detected faces
        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"Saved samples: {count}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press S to Save | Q to Quit",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Face Enrollment", frame)

        key = cv2.waitKey(1) & 0xFF

        # Save only when exactly one face is detected
        if key == ord('s') and len(faces) == 1:

            x, y, w, h = faces[0]

            # Extract face from original frame
            face = frame[y:y+h, x:x+w]

            # Apply common preprocessing
            processed_face = preprocess_face(face)

            filename = os.path.join(
                folder,
                f"{count}.jpg"
            )

            saved = cv2.imwrite(
                filename,
                processed_face
            )

            if saved:
                print("Sample saved:", filename)
                count += 1
            else:
                print("Could not save sample.")

        elif key == ord('s') and len(faces) != 1:
            print("Please ensure exactly one face is visible.")

        if key == ord('q'):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

print("Enrollment finished.")
print("Total samples:", count)
