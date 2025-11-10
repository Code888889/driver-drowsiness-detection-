import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
import winsound

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Function to calculate Eye Aspect Ratio (EAR)
def calculate_ear(eye_landmarks, landmarks, frame):
    eye_coords = [(int(landmarks.landmark[i].x * frame.shape[1]), 
                   int(landmarks.landmark[i].y * frame.shape[0])) for i in eye_landmarks]
    A = dist.euclidean(eye_coords[1], eye_coords[5])
    B = dist.euclidean(eye_coords[2], eye_coords[4])
    C = dist.euclidean(eye_coords[0], eye_coords[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Function to calculate Mouth Aspect Ratio (MAR) for yawn detection
def calculate_mar(mouth_landmarks, landmarks, frame):
    mouth_coords = [(int(landmarks.landmark[i].x * frame.shape[1]), 
                     int(landmarks.landmark[i].y * frame.shape[0])) for i in mouth_landmarks]
    # Vertical distance (mouth height)
    height = dist.euclidean(mouth_coords[2], mouth_coords[3])  # Top (13) to bottom (14)
    # Horizontal distance (mouth width)
    width = dist.euclidean(mouth_coords[0], mouth_coords[1])   # Left (61) to right (291)
    mar = height / width  # Simplified to single height/width ratio
    return mar, height, width  # Return MAR and raw distances for debugging

# Thresholds and constants
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.5  # Start with a moderate value, adjust after testing
CONSECUTIVE_FRAMES = 4

# MediaPipe landmark indices (refined for mouth)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 13, 14]  # Left corner (61), right corner (291), top (13), bottom (14)

# Initialize video capture
cap = cv2.VideoCapture(0)
frame_counter_eyes = 0
frame_counter_mouth = 0
drowsy_eyes = False
yawning = False
sound_played = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Calculate EAR and MAR
            left_ear = calculate_ear(LEFT_EYE, face_landmarks, frame)
            right_ear = calculate_ear(RIGHT_EYE, face_landmarks, frame)
            ear = (left_ear + right_ear) / 2.0
            mar, mouth_height, mouth_width = calculate_mar(MOUTH, face_landmarks, frame)
            
            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1)
            )
            
            # Eye closure detection (no sound)
            if ear < EAR_THRESHOLD:
                frame_counter_eyes += 1
                if frame_counter_eyes >= CONSECUTIVE_FRAMES:
                    drowsy_eyes = True
                    cv2.putText(frame, "EYES CLOSED!", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                frame_counter_eyes = 0
                drowsy_eyes = False
            
            # Yawn detection (with sound)
            if mar > MAR_THRESHOLD:
                frame_counter_mouth += 1
                cv2.putText(frame, f"Yawn Frames: {frame_counter_mouth}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                if frame_counter_mouth >= CONSECUTIVE_FRAMES:
                    yawning = True
                    cv2.putText(frame, "YAWNING ALERT!", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if not sound_played:
                        print(f"Yawn detected! MAR: {mar:.2f}, Height: {mouth_height:.1f}, Width: {mouth_width:.1f}")
                        winsound.Beep(500, 1000)  # 500 Hz, 1 second
                        sound_played = True
            else:
                frame_counter_mouth = 0
                yawning = False
                sound_played = False
                cv2.putText(frame, "No Yawn", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display EAR, MAR, and raw distances
            cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (300, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Mouth H: {mouth_height:.1f}", (300, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            cv2.putText(frame, f"Mouth W: {mouth_width:.1f}", (300, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    cv2.imshow("Drowsiness Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
face_mesh.close()

# Test sound at the end
print("Testing sound at program end...")
winsound.Beep(500, 1000)
