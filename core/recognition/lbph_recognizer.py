import os
import pickle
from typing import List, Optional
import cv2
import numpy as np
from .base_recognizer import BaseRecognizer, RecognitionResult


def _get_lbph_recognizer(radius, neighbors, grid_x, grid_y):
    """Get LBPH recognizer, handling both opencv-python and opencv-contrib-python."""
    if hasattr(cv2, 'face'):
        return cv2.face.LBPHFaceRecognizer_create(
            radius=radius, neighbors=neighbors, grid_x=grid_x, grid_y=grid_y)
    raise ImportError(
        "cv2.face module not found. Install opencv-contrib-python: "
        "pip install opencv-contrib-python"
    )


class LBPHRecognizer(BaseRecognizer):
    def __init__(self, threshold: float = 80.0, unknown_label: str = "Unknown",
                 radius: int = 1, neighbors: int = 8, grid_x: int = 8, grid_y: int = 8):
        self.threshold = threshold
        self.unknown_label = unknown_label
        self._model = _get_lbph_recognizer(radius, neighbors, grid_x, grid_y)
        self._label_map: dict = {}
        self._trained = False

    def train(self, face_images: List, labels: List[str]):
        """Train on list of grayscale face images and string labels."""
        unique_names = sorted(set(labels))
        name_to_id = {n: i for i, n in enumerate(unique_names)}
        self._label_map = {i: n for n, i in name_to_id.items()}

        gray_images = []
        int_labels = []
        for img, lbl in zip(face_images, labels):
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray_images.append(cv2.resize(img, (100, 100)))
            int_labels.append(name_to_id[lbl])

        self._model.train(gray_images, np.array(int_labels))
        self._trained = True

    def predict(self, face_bgr) -> RecognitionResult:
        if not self._trained:
            return RecognitionResult(identity=self.unknown_label, confidence=0.0, is_known=False)
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if len(face_bgr.shape) == 3 else face_bgr
        gray = cv2.resize(gray, (100, 100))
        label_id, dist = self._model.predict(gray)
        # dist is LBPH distance: 0 = perfect match, higher = worse
        confidence = max(0.0, 1.0 - dist / max(1.0, self.threshold * 2))
        is_known = dist < self.threshold
        identity = self._label_map.get(label_id, self.unknown_label) if is_known else self.unknown_label
        return RecognitionResult(identity=identity, confidence=confidence, is_known=is_known)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._model.save(path)
        meta_path = path + '.meta.pkl'
        with open(meta_path, 'wb') as f:
            pickle.dump({'label_map': self._label_map, 'threshold': self.threshold}, f)

    def load(self, path: str):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"LBPH model not found: {path}")
        # opencv >= 4.x uses read(); older versions use load()
        if hasattr(self._model, 'read'):
            self._model.read(path)
        else:
            self._model.load(path)
        meta_path = path + '.meta.pkl'
        if os.path.isfile(meta_path):
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
                self._label_map = meta.get('label_map', {})
                self.threshold = meta.get('threshold', self.threshold)
        self._trained = True
