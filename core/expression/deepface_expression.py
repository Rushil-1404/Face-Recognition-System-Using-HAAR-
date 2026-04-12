import logging
from .base_expression import BaseExpression, ExpressionResult

log = logging.getLogger(__name__)


class DeepFaceExpressionAnalyzer(BaseExpression):
    """Expression analysis using DeepFace library."""

    def __init__(self):
        try:
            import deepface  # noqa: F401
            self._available = True
        except ImportError:
            log.warning("'deepface' library not installed. DeepFace expression backend disabled.")
            self._available = False

    def predict(self, face_bgr) -> ExpressionResult:
        if not self._available:
            return ExpressionResult(expression='unknown', score=0.0)
        try:
            from deepface import DeepFace
            result = DeepFace.analyze(
                face_bgr, actions=['emotion'], enforce_detection=False, silent=True
            )
            if isinstance(result, list):
                result = result[0]
            dominant = result.get('dominant_emotion', 'unknown')
            emotion_scores = result.get('emotion', {})
            score = float(emotion_scores.get(dominant, 0.0)) / 100.0
            return ExpressionResult(expression=dominant, score=score)
        except Exception as e:
            log.debug("DeepFace prediction error: %s", e)
            return ExpressionResult(expression='unknown', score=0.0)
