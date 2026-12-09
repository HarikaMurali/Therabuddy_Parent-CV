
import argparse
import cv2
import pandas as pd
import json

from datetime import datetime, timezone
from pathlib import Path

from pose.pose_estimator import PoseEstimator
from landmarks.mapper import map_landmarks
from landmarks.smoother import LandmarkSmoother
from features.angles import extract_joint_angles
from visualization.draw_pose import draw_pose


def process_video(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir = Path("data/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Record processing start time
    started_at = datetime.now(timezone.utc).isoformat()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 30.0

    # Video writer
    video_output = output_dir / "annotated_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(video_output),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create annotated output video.")

    estimator = PoseEstimator()
    smoother = LandmarkSmoother(alpha=0.35)

    raw_landmarks = []
    smoothed_landmarks = []
    movement_features = []

    # JSON frame records include frames where pose is not detected too.
    landmark_frames = []
    smoothed_frames = []

    frame_number = 0
    pose_detected_frames = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp_ms = (frame_number / fps) * 1000

            pose_landmarks = estimator.estimate(frame)

            angles = None

            if pose_landmarks:

                pose_detected_frames += 1

                # 1. Map MediaPipe's 33 landmarks
                frame_landmarks = map_landmarks(
                    pose_landmarks,
                    frame_number,
                    timestamp_ms
                )

                raw_landmarks.extend(frame_landmarks)

                # 2. Smooth landmarks
                smooth_frame = smoother.smooth(frame_landmarks)

                smoothed_landmarks.extend(smooth_frame)

                # 3. Calculate joint angles
                angles = extract_joint_angles(smooth_frame)

                movement_features.append({
                    "frame_number": frame_number,
                    "timestamp_ms": timestamp_ms,
                    **angles
                })

                # 4. Raw landmark JSON frame
                landmark_frames.append({
                    "frame_number": frame_number,
                    "timestamp_ms": timestamp_ms,
                    "tracking_status": "tracked",
                    "landmarks": [
                        {
                            "id": item["landmark_id"],
                            "name": item["landmark_name"],
                            "x": item["x"],
                            "y": item["y"],
                            "z": item["z"],
                            "visibility": item["visibility"],
                            "reliable": bool(item["reliable"])
                        }
                        for item in frame_landmarks
                    ]
                })

                # 5. Smoothed landmark JSON frame
                smoothed_frames.append({
                    "frame_number": frame_number,
                    "timestamp_ms": timestamp_ms,
                    "tracking_status": "tracked",
                    "landmarks": [
                        {
                            "id": item["landmark_id"],
                            "name": item["landmark_name"],
                            "x": item["x_smooth"],
                            "y": item["y_smooth"],
                            "z": item["z_smooth"],
                            "visibility": item["visibility"],
                            "reliable": bool(item["reliable"])
                        }
                        for item in smooth_frame
                    ]
                })

            else:

                # No pose detected in this frame.
                smoother.reset()

                landmark_frames.append({
                    "frame_number": frame_number,
                    "timestamp_ms": timestamp_ms,
                    "tracking_status": "not_tracked",
                    "landmarks": []
                })

                smoothed_frames.append({
                    "frame_number": frame_number,
                    "timestamp_ms": timestamp_ms,
                    "tracking_status": "not_tracked",
                    "landmarks": []
                })

            # Draw skeleton and angles
            annotated_frame = draw_pose(
                frame,
                pose_landmarks,
                angles
            )

            writer.write(annotated_frame)

            frame_number += 1

    finally:

        cap.release()
        writer.release()
        estimator.close()

    # ------------------------------------------------
    # 1. EXPORT CSV FILES
    # ------------------------------------------------

    pd.DataFrame(raw_landmarks).to_csv(
        output_dir / "landmarks.csv",
        index=False
    )

    pd.DataFrame(smoothed_landmarks).to_csv(
        output_dir / "smoothed_landmarks.csv",
        index=False
    )

    pd.DataFrame(movement_features).to_csv(
        output_dir / "movement_features.csv",
        index=False
    )

    # ------------------------------------------------
    # 2. EXPORT RAW LANDMARK JSON
    # ------------------------------------------------

    landmark_json = {
        "schema_version": "1.0",
        "model": "mediapipe_pose",
        "landmark_count": 33,
        "coordinate_system": "normalized_image",
        "frames": landmark_frames
    }

    with open(
        output_dir / "landmarks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            landmark_json,
            file,
            indent=2,
            allow_nan=False
        )

    # ------------------------------------------------
    # 3. EXPORT SMOOTHED LANDMARK JSON
    # ------------------------------------------------

    smoothed_json = {
        "schema_version": "1.0",
        "model": "mediapipe_pose",
        "landmark_count": 33,
        "coordinate_system": "normalized_image",
        "smoothing": {
            "method": "exponential_moving_average",
            "alpha": 0.35
        },
        "frames": smoothed_frames
    }

    with open(
        output_dir / "smoothed_landmarks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            smoothed_json,
            file,
            indent=2,
            allow_nan=False
        )

    # ------------------------------------------------
    # 4. CREATE SESSION RESULT JSON
    # ------------------------------------------------

    ended_at = datetime.now(timezone.utc).isoformat()

    landmark_df = pd.DataFrame(raw_landmarks)

    average_visibility = (
        float(landmark_df["visibility"].mean())
        if not landmark_df.empty
        else None
    )

    session_result = {
        "schema_version": "1.0",

        "session_id": None,
        "exercise_id": None,

        "source": {
            "type": "video_file",
            "file_name": video_path.name
        },

        "started_at": started_at,
        "ended_at": ended_at,

        "duration_seconds": round(frame_number / fps, 2),

        "status": "analysis_completed",

        "summary": {
            "frames_processed": frame_number,
            "pose_detected_frames": pose_detected_frames,
            "pose_detection_rate": (
                round(pose_detected_frames / frame_number, 4)
                if frame_number > 0
                else None
            ),
            "landmark_records": len(raw_landmarks),
            "average_visibility": average_visibility,

            # Not implemented yet
            "completed_reps": None,
            "completed_holds": None,
            "total_hold_seconds": None
        },

        "movement_features": movement_features,

        "events": [],

        "tracking_summary": {
            "model": "mediapipe_pose",
            "tracking_available": pose_detected_frames > 0,
            "tracked_frames": pose_detected_frames,
            "not_tracked_frames": frame_number - pose_detected_frames,
            "average_visibility": average_visibility
        },

        "limitations": [
            "Rep counting is not implemented yet.",
            "Hold tracking is not implemented yet.",
            "Exercise-specific rules require therapist-approved parameters.",
            "Joint angles are approximate 2D image-based measurements."
        ]
    }

    with open(
        output_dir / "session_result.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            session_result,
            file,
            indent=2,
            allow_nan=False
        )

    # ------------------------------------------------
    # 5. PROCESSING SUMMARY
    # ------------------------------------------------

    print("\n========== PROCESSING COMPLETED ==========")

    print("Frames processed:", frame_number)
    print("Pose detected frames:", pose_detected_frames)
    print("Raw landmark records:", len(raw_landmarks))
    print("Smoothed landmark records:", len(smoothed_landmarks))
    print("Movement feature records:", len(movement_features))

    print("\nGenerated output files:")

    for filename in [
        "annotated_video.mp4",
        "landmarks.csv",
        "smoothed_landmarks.csv",
        "movement_features.csv",
        "landmarks.json",
        "smoothed_landmarks.json",
        "session_result.json"
    ]:
        print(" -", output_dir / filename)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input video"
    )

    args = parser.parse_args()

    process_video(args.input)
