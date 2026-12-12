
import cv2

def preprocess_face(face):
    # 1. Convert image to grayscale
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    # 2. Improve lighting using CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)

    # 3. Remove noise using median filter
    denoised = cv2.medianBlur(enhanced, 3)

    # 4. Resize image
    resized = cv2.resize(denoised, (200, 200))

    return resized
