import face_recognition
import numpy as np

def detect_faces_and_landmarks(rgb_image):
    face_locations = face_recognition.face_locations(rgb_image, model="hog")
    landmarks_list = face_recognition.face_landmarks(rgb_image, face_locations)
    faces = []
    for loc, lm in zip(face_locations, landmarks_list):
        faces.append({'loc': loc, 'landmarks': lm})
    return faces

def is_eye_contact(landmarks, frame_width, threshold=0.15):
    left = np.mean(landmarks.get('left_eye', []), axis=0) if 'left_eye' in landmarks else None
    right = np.mean(landmarks.get('right_eye', []), axis=0) if 'right_eye' in landmarks else None
    if left is None or right is None:
        return False
    eye_center = (left + right) / 2.0
    frac = eye_center[0] / frame_width
    return abs(frac - 0.5) < threshold
