import pickle
import cv2
from utils import get_face_landmarks  # custom function to extract face landmarks

# Define emotion labels (class indices will map to these)
emotions = ['HAPPY', 'SAD', 'SURPRISED']

# Load the trained model from pickle file
with open('./model.p', 'rb') as f:
    model = pickle.load(f)

# Start video capture from webcam (device 0 = default camera)
cap = cv2.VideoCapture(0)

# Read the first frame
ret, frame = cap.read()

# Loop while frames are being captured
while ret:
    # Capture frame from webcam
    ret, frame = cap.read()

    # Extract facial landmarks from the frame
    # draw=True → draws landmarks on the frame
    # static_image_mode=False → optimized for real-time video
    face_landmarks = get_face_landmarks(frame, draw=True, static_image_mode=False)

    # Predict emotion using trained model (expects landmarks as features)
    output = model.predict([face_landmarks])

    # Overlay predicted emotion label on the frame
    cv2.putText(
        frame,
        emotions[int(output[0])],               # convert prediction index to label
        (10, frame.shape[0] - 1),               # position (bottom-left corner)
        cv2.FONT_HERSHEY_SIMPLEX,               # font style
        3,                                      # font scale
        (0, 255, 0),                            # text color (green)
        5                                       # thickness
    )

    # Display the frame with landmarks and prediction
    cv2.imshow('frame', frame)

    # Wait 25 ms → exit loop if 'q' key is pressed
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# Release webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
