from typing import List, Optional
import cv2
from .base_detector import BaseDetector, Detection


class HaarDetector(BaseDetector):
    def __init__(self, cascade_path: Optional[str] = None, min_neighbors: int = 5,
                 scale_factor: float = 1.1, min_size: int = 30):
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
        self.min_neighbors = min_neighbors
        self.scale_factor = scale_factor
        self.min_size = min_size

    def detect(self, frame_bgr) -> List[Detection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors, minSize=(self.min_size, self.min_size))
        dets = []
        for (x, y, w, h) in faces:
            dets.append(Detection(x, y, x + w, y + h, score=1.0))
        return dets
