"""Tests for expression analysis module."""
import numpy as np
import pytest

from core.expression.base_expression import ExpressionResult, BaseExpression
from core.expression.fer_expression import FERExpressionAnalyzer
from core.expression.deepface_expression import DeepFaceExpressionAnalyzer
from core.expression import build_expression_analyzer


class TestExpressionResult:
    def test_create(self):
        r = ExpressionResult(expression='happy', score=0.92)
        assert r.expression == 'happy'
        assert r.score == pytest.approx(0.92)


class TestFERExpressionAnalyzer:
    def test_instantiate(self):
        analyzer = FERExpressionAnalyzer()
        assert analyzer is not None

    def test_predict_returns_result(self):
        analyzer = FERExpressionAnalyzer()
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = analyzer.predict(face)
        assert isinstance(result, ExpressionResult)
        assert isinstance(result.expression, str)
        assert 0.0 <= result.score <= 1.0

    def test_predict_small_face(self):
        analyzer = FERExpressionAnalyzer()
        face = np.zeros((10, 10, 3), dtype=np.uint8)
        result = analyzer.predict(face)
        assert isinstance(result, ExpressionResult)


class TestDeepFaceExpressionAnalyzer:
    def test_instantiate(self):
        analyzer = DeepFaceExpressionAnalyzer()
        assert analyzer is not None

    def test_predict_returns_result(self):
        analyzer = DeepFaceExpressionAnalyzer()
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = analyzer.predict(face)
        assert isinstance(result, ExpressionResult)


class TestBuildExpressionAnalyzer:
    def test_build_fer(self):
        analyzer = build_expression_analyzer('fer', {})
        assert isinstance(analyzer, FERExpressionAnalyzer)

    def test_build_deepface(self):
        analyzer = build_expression_analyzer('deepface', {})
        assert isinstance(analyzer, DeepFaceExpressionAnalyzer)

    def test_build_unknown_raises(self):
        with pytest.raises(ValueError):
            build_expression_analyzer('unknown', {})
