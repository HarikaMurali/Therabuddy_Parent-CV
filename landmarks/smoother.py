
class LandmarkSmoother:
    """
    Applies EMA smoothing to reliable landmark coordinates.
    Keeps the original x, y, z values unchanged.
    """

    def __init__(self, alpha=0.35):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        self.alpha = alpha
        self.previous = {}

    def smooth(self, landmarks):
        smoothed = []

        for landmark in landmarks:
            item = landmark.copy()
            landmark_id = item["landmark_id"]

            if not item["reliable"]:
                item["x_smooth"] = None
                item["y_smooth"] = None
                item["z_smooth"] = None
                smoothed.append(item)
                continue

            current = (
                item["x"],
                item["y"],
                item["z"]
            )

            if landmark_id in self.previous:
                previous = self.previous[landmark_id]

                result = tuple(
                    self.alpha * current[i]
                    + (1 - self.alpha) * previous[i]
                    for i in range(3)
                )
            else:
                result = current

            item["x_smooth"] = result[0]
            item["y_smooth"] = result[1]
            item["z_smooth"] = result[2]

            self.previous[landmark_id] = result
            smoothed.append(item)

        return smoothed

    def reset(self):
        self.previous.clear()
