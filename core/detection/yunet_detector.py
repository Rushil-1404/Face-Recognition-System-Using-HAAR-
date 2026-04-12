from typing import List, Optional
import cv2
import numpy as np
from .base_detector import BaseDetector, Detection


class YuNetDetector(BaseDetector):
    """OpenCV YuNet face detector (requires opencv-contrib-python >= 4.5.4 or model file)."""

    def __init__(self, model_path: Optional[str] = None, score_threshold: float = 0.6,
                 nms_threshold: float = 0.3, top_k: int = 5000):
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._detector = None
        self._model_path = model_path
        self._input_size = (300, 300)
        self._init_detector()

    def _init_detector(self):
        try:
            mp = self._model_path or ""
            self._detector = cv2.FaceDetectorYN.create(
                mp if mp else self._get_default_model(),
                "",
                self._input_size,
                self.score_threshold,
                self.nms_threshold,
                self.top_k
            )
        except Exception as e:
            raise RuntimeError(
                f"YuNet not available: {e}. "
                "Install opencv-contrib-python>=4.5.4 and provide model path. "
                "Falling back to Haar is recommended."
            )

    def _get_default_model(self) -> str:
        import os
        # Search common locations for the YuNet ONNX model
        search_dirs = [
            os.getcwd(),
            os.path.join(os.path.expanduser('~'), '.cache', 'face_models'),
            os.path.dirname(os.path.abspath(__file__)),
        ]
        model_name = "face_detection_yunet_2023mar.onnx"
        for d in search_dirs:
            candidate = os.path.join(d, model_name)
            if os.path.isfile(candidate):
                return candidate
        # Return filename only; will fail with clear error from _init_detector
        return model_name

    def detect(self, frame_bgr) -> List[Detection]:
        if self._detector is None:
            return []
        h, w = frame_bgr.shape[:2]
        if (w, h) != self._input_size:
            self._input_size = (w, h)
            self._detector.setInputSize(self._input_size)

        _, faces = self._detector.detect(frame_bgr)
        dets = []
        if faces is None:
            return dets
        for face in faces:
            x1 = int(face[0])
            y1 = int(face[1])
            x2 = int(face[0] + face[2])
            y2 = int(face[1] + face[3])
            score = float(face[14]) if len(face) > 14 else 1.0
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)
            dets.append(Detection(x1, y1, x2, y2, score=score))
        return dets
