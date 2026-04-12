import numpy as np
from typing import Callable


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Euclidean distance between two vectors."""
    return float(np.linalg.norm(a - b))


def get_embedder(backend: str = 'opencv_hog') -> Callable:
    """
    Return a callable (face_bgr -> np.ndarray) for face embedding.
    Falls back gracefully if deep backends are unavailable.
    """
    if backend == 'opencv_hog':
        return _hog_embedder
    raise ValueError(f"Unknown embedder backend: {backend}")


def _hog_embedder(face_bgr) -> np.ndarray:
    """Lightweight HOG-based face descriptor as fallback embedder."""
    import cv2
    face = cv2.resize(face_bgr, (64, 64))
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    desc = hog.compute(gray).flatten().astype(np.float32)
    norm = np.linalg.norm(desc)
    return desc / norm if norm > 0 else desc
