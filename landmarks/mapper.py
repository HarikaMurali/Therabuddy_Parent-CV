
import mediapipe as mp

from quality.landmark_quality import is_landmark_reliable


mp_pose = mp.solutions.pose


def map_landmarks(pose_landmarks, frame_number, timestamp_ms):
    mapped_landmarks = []

    for index, landmark in enumerate(pose_landmarks.landmark):

        landmark_name = mp_pose.PoseLandmark(index).name.lower()

        mapped_landmarks.append({
            "frame_number": frame_number,
            "timestamp_ms": timestamp_ms,
            "landmark_id": index,
            "landmark_name": landmark_name,
            "x": landmark.x,
            "y": landmark.y,
            "z": landmark.z,
            "visibility": landmark.visibility,
            "reliable": is_landmark_reliable(
                landmark.visibility
            )
        })

    return mapped_landmarks
