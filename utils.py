import cv2
import mediapipe as mp


def get_face_landmarks(image, draw=False, static_image_mode=True):
    """
    Extract normalized facial landmarks from an image using MediaPipe FaceMesh.

    Args:
        image (numpy.ndarray): Input image in BGR format.
        draw (bool): Whether to draw landmarks on the image.
        static_image_mode (bool):
            - True = treats input as static image (slower, more accurate).
            - False = optimized for video streams (faster).

    Returns:
        list: Flattened list of normalized landmark coordinates [x, y, z, ...].
              Returns an empty list if no face is detected.
    """

    # Convert BGR image (OpenCV default) to RGB (MediaPipe requirement)
    image_input_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Initialize MediaPipe FaceMesh (single face detection)
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,
        max_num_faces=1,  # detect only one face
        min_detection_confidence=0.5  # minimum confidence threshold
    )

    # Run face landmark detection
    results = face_mesh.process(image_input_rgb)

    # List to store processed landmark coordinates
    image_landmarks = []

    # Check if at least one face was detected
    if results.multi_face_landmarks:

        # Optionally draw landmarks on the input image
        if draw:
            mp_drawing = mp.solutions.drawing_utils
            drawing_spec = mp_drawing.DrawingSpec(thickness=2, circle_radius=1)

            # Draw contour landmarks on the first detected face
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=results.multi_face_landmarks[0],
                connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

        # Extract landmark list for the first face
        ls_single_face = results.multi_face_landmarks[0].landmark

        # Separate into X, Y, Z coordinate lists
        xs_ = [pt.x for pt in ls_single_face]
        ys_ = [pt.y for pt in ls_single_face]
        zs_ = [pt.z for pt in ls_single_face]

        # Normalize coordinates relative to the minimum in each axis
        for j in range(len(xs_)):
            image_landmarks.append(xs_[j] - min(xs_))
            image_landmarks.append(ys_[j] - min(ys_))
            image_landmarks.append(zs_[j] - min(zs_))

    return image_landmarks
