from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ExpressionResult:
    expression: str   # dominant expression label
    score: float      # confidence 0-1


class BaseExpression(ABC):
    @abstractmethod
    def predict(self, face_bgr) -> ExpressionResult:
        ...
