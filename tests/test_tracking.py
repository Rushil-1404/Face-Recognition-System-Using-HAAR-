"""Tests for centroid tracker."""
import pytest
import numpy as np
from core.tracking.centroid_tracker import CentroidTracker


class TestCentroidTracker:
    def test_register_single(self):
        tracker = CentroidTracker()
        result = tracker.update([(10, 20, 50, 60)])
        assert len(result) == 1

    def test_track_across_frames(self):
        tracker = CentroidTracker(max_disappeared=5)
        r1 = tracker.update([(10, 10, 50, 50)])
        assert len(r1) == 1
        id1 = list(r1.keys())[0]
        r2 = tracker.update([(12, 12, 52, 52)])
        assert len(r2) == 1
        id2 = list(r2.keys())[0]
        assert id1 == id2

    def test_disappear_deregister(self):
        tracker = CentroidTracker(max_disappeared=2)
        tracker.update([(10, 10, 50, 50)])
        tracker.update([])
        tracker.update([])
        result = tracker.update([])
        assert len(result) == 0

    def test_multiple_faces(self):
        tracker = CentroidTracker()
        result = tracker.update([(0, 0, 50, 50), (100, 100, 150, 150)])
        assert len(result) == 2

    def test_empty_update(self):
        tracker = CentroidTracker()
        result = tracker.update([])
        assert len(result) == 0
