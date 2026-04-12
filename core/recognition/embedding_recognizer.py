import os
import pickle
import logging
from typing import List, Dict, Optional
import numpy as np
from .base_recognizer import BaseRecognizer, RecognitionResult

log = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


class EmbeddingRecognizer(BaseRecognizer):
    """Recognizer using face embeddings + cosine similarity."""

    def __init__(self, threshold: float = 0.65, unknown_label: str = "Unknown",
                 embeddings_path: Optional[str] = None):
        self.threshold = threshold
        self.unknown_label = unknown_label
        self._gallery: Dict[str, List[np.ndarray]] = {}
        self._embedder = None
        self._init_embedder()
        if embeddings_path and os.path.isfile(embeddings_path):
            self.load(embeddings_path)

    def _init_embedder(self):
        """Try to initialize a face embedder."""
        try:
            from core.matching.similarity import get_embedder
            self._embedder = get_embedder()
        except Exception as e:
            log.warning("Could not init embedder: %s. Will use raw pixel features.", e)

    def _get_embedding(self, face_bgr) -> np.ndarray:
        """Get face embedding. Falls back to HOG-like features if no deep embedder."""
        if self._embedder is not None:
            try:
                return self._embedder(face_bgr)
            except Exception:
                pass
        import cv2
        face_resized = cv2.resize(face_bgr, (64, 64))
        gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        feat = gray.flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else feat

    def train(self, face_images: List, labels: List[str]):
        """Build gallery from list of face images and string labels."""
        self._gallery = {}
        for img, label in zip(face_images, labels):
            emb = self._get_embedding(img)
            self._gallery.setdefault(label, []).append(emb)

    def predict(self, face_bgr) -> RecognitionResult:
        if not self._gallery:
            return RecognitionResult(identity=self.unknown_label, confidence=0.0, is_known=False)
        query = self._get_embedding(face_bgr)
        best_identity = self.unknown_label
        best_sim = -1.0
        for identity, embeddings in self._gallery.items():
            for ref_emb in embeddings:
                sim = cosine_similarity(query, ref_emb)
                if sim > best_sim:
                    best_sim = sim
                    best_identity = identity
        is_known = best_sim >= self.threshold
        return RecognitionResult(
            identity=best_identity if is_known else self.unknown_label,
            confidence=float(best_sim),
            is_known=is_known
        )

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({'gallery': self._gallery, 'threshold': self.threshold}, f)

    def load(self, path: str):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Embeddings not found: {path}")
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._gallery = data.get('gallery', {})
        self.threshold = data.get('threshold', self.threshold)
