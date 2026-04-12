from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

    def as_xywh(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1

    def crop(self, frame):
        """Return cropped face region from frame."""
        return frame[max(0, self.y1):self.y2, max(0, self.x1):self.x2]


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame_bgr) -> List[Detection]:
        ...
