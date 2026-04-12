import logging
from .base_expression import BaseExpression, ExpressionResult

log = logging.getLogger(__name__)


class FERExpressionAnalyzer(BaseExpression):
    """Expression analysis using the 'fer' library."""

    def __init__(self, mtcnn: bool = False):
        try:
            from fer import FER
            self._detector = FER(mtcnn=mtcnn)
            self._available = True
        except ImportError:
            log.warning("'fer' library not installed. Expression analysis disabled.")
            self._detector = None
            self._available = False

    def predict(self, face_bgr) -> ExpressionResult:
        if not self._available or self._detector is None:
            return ExpressionResult(expression='unknown', score=0.0)
        try:
            import cv2
            face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            result = self._detector.detect_emotions(face_rgb)
            if not result:
                return ExpressionResult(expression='neutral', score=0.0)
            emotions = result[0]['emotions']
            label = max(emotions, key=emotions.get)
            score = float(emotions[label])
            return ExpressionResult(expression=label, score=score)
        except Exception as e:
            log.debug("FER prediction error: %s", e)
            return ExpressionResult(expression='unknown', score=0.0)
