import cv2
import numpy as np
import logging
from .base_liveness import BaseLiveness, LivenessResult

log = logging.getLogger(__name__)


class SimpleLiveness(BaseLiveness):
    """
    Simple heuristic liveness check using Laplacian variance (sharpness).

    Printed/spoofed faces often lack high-frequency texture compared to live faces,
    resulting in lower Laplacian variance. This heuristic is a PLACEHOLDER only and
    has high false-positive/negative rates in real-world conditions.

    WARNING: Do NOT rely on this for security-critical applications.
    Production anti-spoofing requires dedicated models trained on spoof datasets
    (e.g., ChaLearn, NUAA), IR sensors, depth cameras, or certified solutions
    such as Microsoft Azure Face API liveness or commercial SDKs.
    """

    def __init__(self, blur_threshold: float = 100.0):
        self.blur_threshold = blur_threshold

    def check(self, face_bgr) -> LivenessResult:
        try:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if len(face_bgr.shape) == 3 else face_bgr
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            score = min(1.0, laplacian_var / (self.blur_threshold * 2))
            is_live = laplacian_var >= self.blur_threshold
            return LivenessResult(is_live=is_live, score=score)
        except Exception as e:
            log.debug("Liveness check error: %s", e)
            return LivenessResult(is_live=True, score=1.0)
