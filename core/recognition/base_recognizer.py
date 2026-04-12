from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class RecognitionResult:
    identity: str
    confidence: float  # Higher is more confident (0-1 normalized where applicable)
    is_known: bool


class BaseRecognizer(ABC):
    @abstractmethod
    def train(self, face_images, labels):
        """Train or update the recognizer."""
        ...

    @abstractmethod
    def predict(self, face_bgr) -> RecognitionResult:
        """Predict identity from a face crop."""
        ...

    @abstractmethod
    def save(self, path: str):
        """Persist the model to disk."""
        ...

    @abstractmethod
    def load(self, path: str):
        """Load model from disk."""
        ...
