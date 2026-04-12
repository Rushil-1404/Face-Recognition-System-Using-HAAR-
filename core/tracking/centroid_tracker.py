import logging
from collections import OrderedDict
from typing import Dict, List, Tuple
import numpy as np

log = logging.getLogger(__name__)


class CentroidTracker:
    """
    Lightweight centroid-based object tracker.
    Assigns persistent IDs to detected faces across frames.
    """

    def __init__(self, max_disappeared: int = 30):
        self.next_id = 0
        self.objects: OrderedDict = OrderedDict()   # id -> centroid
        self.disappeared: OrderedDict = OrderedDict()  # id -> frames_missing
        self.max_disappeared = max_disappeared
        self.bboxes: Dict[int, Tuple[int, int, int, int]] = {}  # id -> (x1,y1,x2,y2)

    def register(self, centroid: np.ndarray, bbox: Tuple[int, int, int, int]) -> int:
        obj_id = self.next_id
        self.objects[obj_id] = centroid
        self.disappeared[obj_id] = 0
        self.bboxes[obj_id] = bbox
        self.next_id += 1
        return obj_id

    def deregister(self, obj_id: int):
        del self.objects[obj_id]
        del self.disappeared[obj_id]
        self.bboxes.pop(obj_id, None)

    def update(self, detections: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[int, int, int, int]]:
        """
        Update tracker with new detections (x1,y1,x2,y2).
        Returns dict: object_id -> (x1,y1,x2,y2)
        """
        if not detections:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return dict(self.bboxes)

        input_centroids = np.array([
            [(x1 + x2) // 2, (y1 + y2) // 2] for (x1, y1, x2, y2) in detections
        ], dtype=np.float32)

        if not self.objects:
            for i, det in enumerate(detections):
                self.register(input_centroids[i], det)
        else:
            obj_ids = list(self.objects.keys())
            obj_centroids = np.array(list(self.objects.values()), dtype=np.float32)

            # Compute pairwise distances
            D = np.linalg.norm(obj_centroids[:, np.newaxis] - input_centroids[np.newaxis, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                obj_id = obj_ids[row]
                self.objects[obj_id] = input_centroids[col]
                self.disappeared[obj_id] = 0
                self.bboxes[obj_id] = detections[col]
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols

            for row in unused_rows:
                obj_id = obj_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)

            for col in unused_cols:
                self.register(input_centroids[col], detections[col])

        return dict(self.bboxes)
