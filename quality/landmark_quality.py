
DEFAULT_VISIBILITY_THRESHOLD = 0.5


def is_landmark_reliable(
    visibility: float,
    threshold: float = DEFAULT_VISIBILITY_THRESHOLD
) -> bool:
    """
    Checks whether a landmark has sufficient visibility.

    The threshold is an initial engineering setting,
    not a therapist-approved clinical threshold.
    """
    return visibility >= threshold
