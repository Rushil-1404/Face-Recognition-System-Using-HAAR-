"""Tests for utility modules."""
import time
import pytest
import numpy as np
import cv2

from app.utils.fps import FPSCounter
from app.utils.drawing import draw_face_overlay, draw_fps


class TestFPSCounter:
    def test_initial_tick(self):
        fps = FPSCounter()
        result = fps.tick()
        assert isinstance(result, float)
        assert result > 0

    def test_smoothing(self):
        fps = FPSCounter(smoothing=5)
        for _ in range(10):
            fps.tick()
            time.sleep(0.01)
        result = fps.tick()
        assert 10 < result < 1000


class TestDrawing:
    def _blank_frame(self, h=480, w=640):
        return np.zeros((h, w, 3), dtype=np.uint8)

    def test_draw_face_overlay_basic(self):
        frame = self._blank_frame()
        draw_face_overlay(frame, 10, 10, 100, 100, identity='Alice', confidence=0.95)
        assert frame.sum() > 0

    def test_draw_face_overlay_unknown(self):
        frame = self._blank_frame()
        draw_face_overlay(frame, 10, 10, 100, 100, identity='Unknown')
        assert frame.sum() > 0

    def test_draw_face_overlay_with_expression(self):
        frame = self._blank_frame()
        draw_face_overlay(frame, 10, 10, 100, 100,
                          identity='Bob', confidence=0.8,
                          expression='happy', expression_score=0.7,
                          show_expression=True)
        assert frame.sum() > 0

    def test_draw_fps(self):
        frame = self._blank_frame()
        draw_fps(frame, 30.0)
        assert frame.sum() > 0
