from . import face_extractor
from . import cnn_analyzer
from . import lip_sync_analyzer
from . import audio_analyzer
import os
import cv2

def detect_deepfake(video_path, cnn_model_path='models/cnn_model.h5'):
    """
    Detects deepfakes in a video by combining different analysis methods.

    Args:
        video_path: The path to the video file.
        cnn_model_path: The path to the trained CNN model.

    Returns:
        A dictionary containing the final deepfake score and the individual scores.
    """
    if not os.path.exists(video_path):
        print(f"Video file not found at {video_path}")
        return None

    # --- 1. Face Extraction ---
    # For simplicity, we'll just extract the first face found in the first frame.
    # A more robust implementation would process multiple frames and faces.
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Could not read video frame.")
        return None
        
    faces = face_extractor.extract_faces(frame)
    if not faces:
        print("No faces found in the video.")
        return None
    
    (x, y, w, h) = faces[0]
    face_image = frame[y:y+h, x:x+w]
    face_image_path = "temp_face.jpg"
    cv2.imwrite(face_image_path, face_image)

    # --- 2. CNN Analysis ---
    cnn_score = cnn_analyzer.predict_image(face_image_path, cnn_model_path)
    if cnn_score is None:
        # Handle case where model is not trained
        cnn_score = 0.5 # Neutral score

    # --- 3. Lip Sync Analysis ---
    lip_sync_correlation = lip_sync_analyzer.analyze_lip_sync(video_path)
    if lip_sync_correlation is None:
        lip_sync_correlation = 0 # Neutral score

    # --- 4. Audio Analysis ---
    audio_path = "temp_audio.wav" # This should be created by lip_sync_analyzer
    audio_features = audio_analyzer.analyze_audio_artifacts(audio_path)
    if audio_features is None:
        spectral_rolloff = 0 # Neutral score
    else:
        # Normalize the spectral rolloff (this is a placeholder, a proper normalization
        # would require a baseline from a dataset of real/fake audio)
        spectral_rolloff = audio_features.get("spectral_rolloff", 0) / 10000.0

    # --- 5. Fusion ---
    # Simple weighted average. These weights would need to be tuned.
    weights = {
        "cnn": 0.4,
        "lip_sync": 0.4,
        "audio": 0.2
    }
    
    # The lip-sync correlation is between -1 and 1. We need to map it to a 0-1 range
    # where 1 means more likely to be a deepfake. A low correlation means a mismatch.
    lip_sync_score = 1 - abs(lip_sync_correlation)

    # The cnn_score is already in the 0-1 range (fake = 1)
    
    # The audio score needs to be defined. A lower spectral rolloff is more suspicious.
    # We will just use the normalized value for now.
    audio_score = 1 - spectral_rolloff # simplified

    final_score = (weights["cnn"] * cnn_score +
                   weights["lip_sync"] * lip_sync_score +
                   weights["audio"] * audio_score)

    # Clean up temporary files
    if os.path.exists(face_image_path):
        os.remove(face_image_path)
    if os.path.exists(audio_path):
        os.remove(audio_path)
        
    return {
        "final_score": final_score,
        "cnn_score": cnn_score,
        "lip_sync_score": lip_sync_score,
        "audio_score": audio_score
    }


if __name__ == '__main__':
    # This is an example, it requires a video file.
    # To test, you would need a video file and a trained cnn model.
    print("Detector module created. Ready to be used with a video file.")
    pass
