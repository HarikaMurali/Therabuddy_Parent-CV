
import math


def calculate_angle(point_a, point_b, point_c):
    """Calculate the 2D angle at point_b in degrees."""

    ax, ay = point_a
    bx, by = point_b
    cx, cy = point_c

    ba = (ax - bx, ay - by)
    bc = (cx - bx, cy - by)

    dot = ba[0] * bc[0] + ba[1] * bc[1]

    mag_a = math.hypot(*ba)
    mag_c = math.hypot(*bc)

    if mag_a == 0 or mag_c == 0:
        return None

    cosine = dot / (mag_a * mag_c)
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


def extract_joint_angles(landmarks):
    """Calculate candidate 2D elbow and knee angles."""

    points = {
        item["landmark_name"]: item
        for item in landmarks
        if item["reliable"]
        and item.get("x_smooth") is not None
        and item.get("y_smooth") is not None
    }

    definitions = {
        "left_elbow": (
            "left_shoulder",
            "left_elbow",
            "left_wrist"
        ),
        "right_elbow": (
            "right_shoulder",
            "right_elbow",
            "right_wrist"
        ),
        "left_knee": (
            "left_hip",
            "left_knee",
            "left_ankle"
        ),
        "right_knee": (
            "right_hip",
            "right_knee",
            "right_ankle"
        )
    }

    angles = {}

    for joint, names in definitions.items():

        if not all(name in points for name in names):
            angles[joint] = None
            continue

        coordinates = [
            (
                points[name]["x_smooth"],
                points[name]["y_smooth"]
            )
            for name in names
        ]

        angles[joint] = calculate_angle(*coordinates)

    return angles
    