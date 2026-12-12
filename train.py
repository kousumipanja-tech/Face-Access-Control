
import cv2
import os
import json
import numpy as np
from preprocessing import preprocess_face

# --------------------------------
# 1. Dataset and Model Paths
# --------------------------------

dataset_path = "dataset"
model_path = "models"

os.makedirs(model_path, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []

label_names = {}
current_label = 0

# --------------------------------
# 2. Read Participant Folders
# --------------------------------

if not os.path.exists(dataset_path):
    raise FileNotFoundError("Dataset folder not found!")

for person_id in sorted(os.listdir(dataset_path)):

    person_folder = os.path.join(
        dataset_path, person_id
    )

    if not os.path.isdir(person_folder):
        continue

    person_images = 0

    # Read participant images
    for filename in sorted(os.listdir(person_folder)):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(
            person_folder, filename
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Skipping invalid image:", image_path)
            continue

        # Apply common preprocessing
        processed_face = preprocess_face(image)

        faces.append(processed_face)
        labels.append(current_label)

        person_images += 1

    # Register participant only if images exist
    if person_images > 0:

        label_names[str(current_label)] = person_id

        print(
            f"{person_id}: {person_images} images loaded"
        )

        current_label += 1

if len(faces) == 0:
    raise RuntimeError(
        "No training images found. Enroll a participant first."
    )

# --------------------------------
# 3. Train LBPH Model
# --------------------------------

recognizer.train(
    faces,
    np.array(labels, dtype=np.int32)
)

# --------------------------------
# 4. Save Trained Model
# --------------------------------

recognizer.save(
    os.path.join(model_path, "face_model.yml")
)

# --------------------------------
# 5. Save Participant Labels
# --------------------------------

with open(
    os.path.join(model_path, "labels.json"),
    "w"
) as file:

    json.dump(label_names, file, indent=4)

# --------------------------------
# 6. Display Training Results
# --------------------------------

print("\nModel training completed!")

print("Total training images:", len(faces))

print("Registered participants:", len(label_names))

print("Participants:", list(label_names.values()))

print("Model saved successfully!")
