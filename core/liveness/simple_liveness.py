import cv2
import numpy as np
import logging
from .base_liveness import BaseLiveness, LivenessResult

log = logging.getLogger(__name__)


class SimpleLiveness(BaseLiveness):
    """
    Simple heuristic liveness check using Laplacian variance (sharpness).
    Highly printed/spoofed faces tend to be blurry or lack texture variation.
    This is a PLACEHOLDER - production systems require proper anti-spoofing models.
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
