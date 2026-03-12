import cv2
import numpy as np
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("Warning: dlib not available. Face landmark detection will be disabled.")

def get_landmark_model(saved_model="gaze_tracking/trained_models/shape_predictor_68_face_landmarks.dat"):
    if not DLIB_AVAILABLE:
        print("dlib not available - returning None")
        return None
    try:
        predictor = dlib.shape_predictor(saved_model)
        return predictor
    except Exception as e:
        print(f"Error loading dlib model: {e}")
        return None
        return None

def detect_marks(img, predictor, face_rect_coords):
    if not DLIB_AVAILABLE or predictor is None:
        return np.zeros((68, 2), dtype=int)  # Return empty landmarks
    # face_rect_coords is [x, y, x1, y1] from the face detector
    # dlib expects a dlib.rectangle object
    left, top, right, bottom = [int(c) for c in face_rect_coords]
    dlib_rect = dlib.rectangle(left, top, right, bottom)
    
    shape = predictor(img, dlib_rect)
    
    marks = np.zeros((68, 2), dtype=int)
    for i in range(68):
        marks[i] = (shape.part(i).x, shape.part(i).y)
        
    return marks