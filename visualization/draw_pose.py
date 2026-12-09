
import cv2
import mediapipe as mp


mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


def draw_pose(frame, pose_landmarks, angles=None):

    annotated = frame.copy()

    if pose_landmarks is not None:

        mp_drawing.draw_landmarks(
            annotated,
            pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=(
                mp_drawing.DrawingSpec(
                    color=(0, 255, 0),
                    thickness=2,
                    circle_radius=3
                )
            ),
            connection_drawing_spec=(
                mp_drawing.DrawingSpec(
                    color=(255, 255, 0),
                    thickness=2
                )
            )
        )

    if angles:
        y_position = 30

        for joint, angle in angles.items():

            if angle is not None:
                text = f"{joint}: {angle:.1f} deg"
            else:
                text = f"{joint}: unavailable"

            cv2.putText(
                annotated,
                text,
                (15, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            y_position += 25

    return annotated
