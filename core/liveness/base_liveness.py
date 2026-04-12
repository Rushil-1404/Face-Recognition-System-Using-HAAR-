from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LivenessResult:
    is_live: bool
    score: float  # 0-1, higher = more likely live


class BaseLiveness(ABC):
    @abstractmethod
    def check(self, face_bgr) -> LivenessResult:
        ...
