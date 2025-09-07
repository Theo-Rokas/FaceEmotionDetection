import os
import cv2
import numpy as np
from utils import get_face_landmarks  # custom function that extracts facial landmarks

# Path to dataset (contains subfolders, one per emotion class)
data_dir = './data'

# List to hold landmark features + labels
output = []

# Loop through emotion categories (folders inside ./data)
for emotion_indx, emotion in enumerate(sorted(os.listdir(data_dir))):
    emotion_path = os.path.join(data_dir, emotion)

    # Loop through each image in the current emotion folder
    for image_path_ in os.listdir(emotion_path):
        image_path = os.path.join(emotion_path, image_path_)

        # Load image using OpenCV
        image = cv2.imread(image_path)

        # Extract landmarks (returns list of landmark points for face)
        face_landmarks = get_face_landmarks(image)

        # Ensure valid face landmarks are detected (1404 features expected)
        if len(face_landmarks) == 1404:
            # Append emotion index as the label
            face_landmarks.append(emotion_indx)

            # Add to output dataset
            output.append(face_landmarks)

# Save dataset to a text file (rows = samples, columns = features + label)
np.savetxt('data.txt', np.asarray(output))
