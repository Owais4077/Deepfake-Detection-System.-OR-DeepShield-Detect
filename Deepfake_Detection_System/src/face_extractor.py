import cv2
import os
import requests
from typing import List, Tuple

def get_haarcascade_path() -> str:
    """
    Returns the path to the haarcascade_frontalface_default.xml file.
    Downloads the file if it does not exist.
    """
    cascade_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    if not os.path.exists(cascade_dir):
        os.makedirs(cascade_dir)
        
    cascade_path = os.path.join(cascade_dir, 'haarcascade_frontalface_default.xml')

    if not os.path.exists(cascade_path):
        print("Downloading haarcascade_frontalface_default.xml...")
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        try:
            r = requests.get(url, allow_redirects=True)
            r.raise_for_status()  # Raise an exception for bad status codes
            with open(cascade_path, 'wb') as f:
                f.write(r.content)
            print("Download complete.")
        except requests.exceptions.RequestException as e:
            print(f"Error downloading cascade file: {e}")
            return None

    return cascade_path

def extract_faces(image_path: str) -> List[Tuple[int, int, int, int]]:
    """
    Detects and extracts faces from an image.

    Args:
        image_path: The path to the image file.

    Returns:
        A list of tuples, where each tuple contains the (x, y, w, h) coordinates of a detected face.
        Returns an empty list if no faces are found or if there is an error.
    """
    cascade_path = get_haarcascade_path()
    if not cascade_path or not os.path.exists(cascade_path):
        print("Haarcascade file not found. Please check the path.")
        return []

    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image from {image_path}")
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return faces
    except Exception as e:
        print(f"An error occurred during face detection: {e}")
        return []

if __name__ == '__main__':
    # Example usage:
    # Create a dummy image for testing
    dummy_image_path = "dummy_image.png"
    if not os.path.exists(dummy_image_path):
        import numpy as np
        # Create a black image
        dummy_image = np.zeros((200, 200, 3), dtype=np.uint8)
        # Add a white rectangle to simulate a face
        cv2.rectangle(dummy_image, (50, 50), (150, 150), (255, 255, 255), -1)
        cv2.imwrite(dummy_image_path, dummy_image)

    # Test the face extraction
    detected_faces = extract_faces(dummy_image_path)
    if detected_faces is not None and len(detected_faces) > 0:
        print(f"Detected {len(detected_faces)} faces.")
        # You can also draw rectangles around the detected faces and show the image
        img = cv2.imread(dummy_image_path)
        for (x, y, w, h) in detected_faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.imwrite("detected_faces.png", img)
        print("Saved image with detected faces to detected_faces.png")
    else:
        print("No faces detected or an error occurred.")

    # Clean up the dummy image
    if os.path.exists(dummy_image_path):
        os.remove(dummy_image_path)
