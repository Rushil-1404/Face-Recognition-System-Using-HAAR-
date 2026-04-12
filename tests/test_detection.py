"""Tests for face detection module."""
import numpy as np
import pytest
import cv2

from core.detection.base_detector import Detection
from core.detection.haar_detector import HaarDetector
from core.detection import build_detector


class TestDetectionDataClass:
    def test_as_xywh(self):
        d = Detection(10, 20, 110, 120)
        assert d.as_xywh() == (10, 20, 100, 100)

    def test_crop(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[20:120, 10:110] = 128
        d = Detection(10, 20, 110, 120)
        crop = d.crop(frame)
        assert crop.shape == (100, 100, 3)

    def test_score_default(self):
        d = Detection(0, 0, 10, 10)
        assert d.score == 1.0


class TestHaarDetector:
    def test_instantiate_default(self):
        det = HaarDetector()
        assert det is not None

    def test_detect_blank_frame(self):
        det = HaarDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.detect(frame)
        assert isinstance(results, list)
        assert len(results) == 0

    def test_detect_returns_detections(self):
        det = HaarDetector()
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = det.detect(frame)
        assert isinstance(results, list)
        for r in results:
            assert isinstance(r, Detection)
            assert r.x1 >= 0 and r.y1 >= 0
            assert r.x2 > r.x1 and r.y2 > r.y1


class TestBuildDetector:
    def test_build_haar(self):
        det = build_detector('haar', {})
        assert isinstance(det, HaarDetector)

    def test_build_unknown_raises(self):
        with pytest.raises(ValueError):
            build_detector('unknown_backend', {})
