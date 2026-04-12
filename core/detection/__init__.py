from .base_detector import BaseDetector, Detection
from .haar_detector import HaarDetector


def build_detector(backend: str, config: dict):
    backend = backend.lower()
    if backend == 'haar':
        return HaarDetector(
            cascade_path=config.get('cascade_path'),
            min_size=config.get('min_face_size', 30)
        )
    elif backend == 'yunet':
        from .yunet_detector import YuNetDetector
        return YuNetDetector(
            model_path=config.get('model_path'),
            score_threshold=config.get('min_confidence', 0.6)
        )
    else:
        raise ValueError(f"Unknown detection backend: {backend}")
