
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("data/output")

raw = pd.read_csv(OUTPUT_DIR / "landmarks.csv")
smooth = pd.read_csv(OUTPUT_DIR / "smoothed_landmarks.csv")
angles = pd.read_csv(OUTPUT_DIR / "movement_features.csv")

print("\n========== PARENT CV VALIDATION ==========\n")

# 1. Record counts
print("1. RECORD COUNTS")
print("Raw landmarks:", len(raw))
print("Smoothed landmarks:", len(smooth))
print("Movement feature frames:", len(angles))

# 2. Missing values
print("\n2. MISSING VALUES")
print("Raw landmark missing values:")
print(raw.isnull().sum())

# 3. Reliability
print("\n3. LANDMARK RELIABILITY")
print(raw["reliable"].value_counts(dropna=False))

# 4. Coordinate ranges
print("\n4. COORDINATE RANGES")
for column in ["x", "y", "z"]:
    print(
        column,
        "min:", raw[column].min(),
        "max:", raw[column].max()
    )

# 5. Joint angle validation
print("\n5. JOINT ANGLE VALIDATION")

angle_columns = [
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee"
]

for column in angle_columns:
    values = angles[column].dropna()

    print(f"\n{column}")
    print("Available values:", len(values))
    print("Minimum:", values.min() if len(values) else None)
    print("Maximum:", values.max() if len(values) else None)
    print("Average:", values.mean() if len(values) else None)
    print("Outside 0-180 degrees:",
          ((values < 0) | (values > 180)).sum())

# 6. Compare raw and smoothed movement
print("\n6. SMOOTHING COMPARISON")

comparison = raw.merge(
    smooth[
        ["frame_number", "landmark_id",
         "x_smooth", "y_smooth", "z_smooth"]
    ],
    on=["frame_number", "landmark_id"],
    how="inner"
)

for axis, smooth_axis in [
    ("x", "x_smooth"),
    ("y", "y_smooth"),
    ("z", "z_smooth")
]:
    reliable = comparison[
        comparison["reliable"]
        & comparison[smooth_axis].notna()
    ]

    print(
        axis,
        "mean absolute smoothing difference:",
        (reliable[axis] - reliable[smooth_axis]).abs().mean()
    )

print("\n========== VALIDATION FINISHED ==========")
