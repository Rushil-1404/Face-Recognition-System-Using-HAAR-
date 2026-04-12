"""Tests for face recognition module."""
import numpy as np
import pytest
import cv2

from core.recognition.base_recognizer import RecognitionResult
from core.recognition.lbph_recognizer import LBPHRecognizer
from core.recognition.embedding_recognizer import EmbeddingRecognizer, cosine_similarity


class TestRecognitionResult:
    def test_create(self):
        r = RecognitionResult(identity='Alice', confidence=0.9, is_known=True)
        assert r.identity == 'Alice'
        assert r.is_known is True


class TestLBPHRecognizer:
    def _make_face(self, seed=42, size=(80, 80)):
        rng = np.random.default_rng(seed)
        return rng.integers(0, 255, (*size, 3), dtype=np.uint8)

    def test_predict_untrained(self):
        rec = LBPHRecognizer()
        face = self._make_face()
        result = rec.predict(face)
        assert result.identity == 'Unknown'
        assert result.is_known is False

    def test_train_and_predict(self):
        rec = LBPHRecognizer(threshold=200.0)
        face_a = self._make_face(seed=1)
        rec.train([face_a, face_a], ['Alice', 'Alice'])
        result = rec.predict(face_a)
        assert isinstance(result, RecognitionResult)
        assert result.identity in ('Alice', 'Unknown')

    def test_save_load(self, tmp_path):
        rec = LBPHRecognizer(threshold=200.0)
        face = self._make_face()
        rec.train([face], ['TestPerson'])
        model_path = str(tmp_path / 'model.yml')
        rec.save(model_path)

        rec2 = LBPHRecognizer()
        rec2.load(model_path)
        result = rec2.predict(face)
        assert isinstance(result, RecognitionResult)


class TestEmbeddingRecognizer:
    def _make_face(self, seed=42, size=(80, 80)):
        rng = np.random.default_rng(seed)
        return rng.integers(0, 255, (*size, 3), dtype=np.uint8)

    def test_predict_empty_gallery(self):
        rec = EmbeddingRecognizer()
        face = self._make_face()
        result = rec.predict(face)
        assert result.identity == 'Unknown'
        assert result.is_known is False

    def test_train_and_predict(self):
        rec = EmbeddingRecognizer(threshold=0.0)
        face = self._make_face(seed=1)
        rec.train([face], ['Bob'])
        result = rec.predict(face)
        assert isinstance(result, RecognitionResult)
        assert result.identity == 'Bob'

    def test_save_load(self, tmp_path):
        rec = EmbeddingRecognizer(threshold=0.0)
        face = self._make_face()
        rec.train([face], ['Charlie'])
        path = str(tmp_path / 'emb.pkl')
        rec.save(path)
        rec2 = EmbeddingRecognizer()
        rec2.load(path)
        assert 'Charlie' in rec2._gallery


class TestCosineSimilarity:
    def test_identical(self):
        v = np.array([1.0, 0.0, 0.0])
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-6

    def test_orthogonal(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert abs(cosine_similarity(a, b)) < 1e-6

    def test_zero_vector(self):
        v = np.array([0.0, 0.0])
        assert cosine_similarity(v, v) == 0.0
