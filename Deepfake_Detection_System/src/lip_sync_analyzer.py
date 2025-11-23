import dlib
import cv2
import os
from pydub import AudioSegment
import numpy as np
import requests
import bz2
import io
import librosa
from scipy.spatial import distance as dist

def get_shape_predictor_path() -> str:
    """
    Returns the path to the shape_predictor_68_face_landmarks.dat file.
    Downloads the file if it does not exist.
    """
    predictor_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    if not os.path.exists(predictor_dir):
        os.makedirs(predictor_dir)
        
    predictor_path = os.path.join(predictor_dir, 'shape_predictor_68_face_landmarks.dat')

    if not os.path.exists(predictor_path):
        print("Downloading shape_predictor_68_face_landmarks.dat.bz2...")
        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        try:
            r = requests.get(url, allow_redirects=True)
            r.raise_for_status()
            
            # Decompress the file
            with bz2.open(io.BytesIO(r.content)) as bz2_file:
                with open(predictor_path, 'wb') as f:
                    f.write(bz2_file.read())
            print("Download and decompression complete.")
        except (requests.exceptions.RequestException, IOError) as e:
            print(f"Error downloading or decompressing shape predictor file: {e}")
            return None

    return predictor_path

def mouth_aspect_ratio(mouth):
	# compute the euclidean distances between the two sets of
	# vertical mouth landmarks (x, y)-coordinates
	A = dist.euclidean(mouth[2], mouth[10]) # 51, 59
	B = dist.euclidean(mouth[4], mouth[8]) # 53, 57
	# compute the euclidean distance between the horizontal
	# mouth landmark (x, y)-coordinates
	C = dist.euclidean(mouth[0], mouth[6]) # 49, 55
	# compute the mouth aspect ratio
	mar = (A + B) / (2.0 * C)
	# return the mouth aspect ratio
	return mar

def analyze_lip_sync(video_path: str):
    """
    Analyzes the lip sync of a video by extracting facial landmarks and audio.

    Args:
        video_path: The path to the video file.
    """
    if not os.path.exists(video_path):
        print(f"Video file not found at {video_path}")
        return None

    predictor_path = get_shape_predictor_path()
    if not predictor_path or not os.path.exists(predictor_path):
        print("Shape predictor model not found. Please check the path.")
        return None

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)

    # Extract audio from video
    try:
        audio = AudioSegment.from_file(video_path)
        audio_path = "temp_audio.wav"
        audio.export(audio_path, format="wav")
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return None

    # Process video frames
    cap = cv2.VideoCapture(video_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    mar_values = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            landmarks = predictor(gray, face)
            
            mouth_landmarks = []
            for i in range(48, 68):
                mouth_landmarks.append((landmarks.part(i).x, landmarks.part(i).y))
            
            mar = mouth_aspect_ratio(np.array(mouth_landmarks))
            mar_values.append(mar)

    cap.release()
    
    # Analyze audio
    y, sr = librosa.load(audio_path)
    amplitude = np.abs(y)
    
    # Downsample audio amplitude to match video frame rate
    num_frames = len(mar_values)
    if num_frames == 0:
        print("No faces detected in the video.")
        return None
        
    audio_samples_per_frame = len(amplitude) / num_frames
    downsampled_amplitude = []
    for i in range(num_frames):
        start = int(i * audio_samples_per_frame)
        end = int((i + 1) * audio_samples_per_frame)
        downsampled_amplitude.append(np.mean(amplitude[start:end]))
        
    # Calculate correlation
    correlation = np.corrcoef(mar_values, downsampled_amplitude)[0, 1]
    
    # Clean up temporary audio file
    if os.path.exists(audio_path):
        os.remove(audio_path)
        
    return correlation

if __name__ == '__main__':
    # This is an example, it requires a video file.
    # To test, you would need a video file with a face.
    # For now, we will just check if the file can be created.
    print("Lip sync analyzer module created. Ready to be used with a video file.")
    pass
