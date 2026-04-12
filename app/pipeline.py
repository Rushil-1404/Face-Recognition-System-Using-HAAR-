import logging
from typing import Dict, Optional, Tuple, Any
import numpy as np

from core.detection import build_detector, Detection
from core.recognition import build_recognizer, RecognitionResult
from core.expression import build_expression_analyzer, ExpressionResult
from core.tracking.centroid_tracker import CentroidTracker
from app.utils.drawing import draw_face_overlay, draw_fps
from app.utils.fps import FPSCounter

log = logging.getLogger(__name__)


class FaceAnalyticsPipeline:
    def __init__(self, config: dict):
        self.config = config
        self._fps = FPSCounter()
        self._cache: Dict[int, Dict[str, Any]] = {}

        det_cfg = config.get('detection', {})
        self.detector = build_detector(det_cfg.get('backend', 'haar'), det_cfg)

        rec_cfg = config.get('recognition', {})
        self.recognizer = build_recognizer(rec_cfg.get('backend', 'lbph'), rec_cfg)
        self._recognizer_trained = False

        expr_cfg = config.get('expression', {})
        self.expression_enabled = expr_cfg.get('enabled', True)
        self.expression_analyzer = None
        if self.expression_enabled:
            try:
                self.expression_analyzer = build_expression_analyzer(
                    expr_cfg.get('backend', 'fer'), expr_cfg)
            except Exception as e:
                log.warning("Expression analyzer init failed: %s", e)

        self.liveness_checker = None
        lv_cfg = config.get('liveness', {})
        if lv_cfg.get('enabled', False):
            try:
                from core.liveness import build_liveness_checker
                self.liveness_checker = build_liveness_checker(
                    lv_cfg.get('backend', 'simple'), lv_cfg)
            except Exception as e:
                log.warning("Liveness checker init failed: %s", e)

        track_cfg = config.get('tracking', {})
        self.tracking_enabled = track_cfg.get('enabled', True)
        self.tracker = CentroidTracker(
            max_disappeared=track_cfg.get('max_disappeared', 30)
        ) if self.tracking_enabled else None

        self.event_logger = None
        log_cfg = config.get('logging', {})
        if log_cfg.get('save_events', False):
            try:
                from app.utils.logger import EventLogger
                self.event_logger = EventLogger(log_cfg.get('file', 'data/events.csv'))
            except Exception as e:
                log.warning("Event logger init failed: %s", e)

        self.display_cfg = config.get('display', {})
        # Expression cache age threshold (run expression every N frames per tracked face)
        self._expr_cache_max_age = 5
        self._frame_results = []

    def process_frame(self, frame):
        """Process a single frame and return annotated frame."""
        fps = self._fps.tick()
        detections = self.detector.detect(frame)
        self._frame_results = []

        bboxes = [(d.x1, d.y1, d.x2, d.y2) for d in detections]
        track_map: Dict[int, Tuple[int, int, int, int]] = {}

        if self.tracking_enabled and self.tracker:
            track_map = self.tracker.update(bboxes)
        else:
            track_map = {i: bb for i, bb in enumerate(bboxes)}

        for track_id, (x1, y1, x2, y2) in track_map.items():
            face_crop = frame[max(0, y1):y2, max(0, x1):x2]
            if face_crop.size == 0:
                continue

            rec_result = RecognitionResult(identity='Unknown', confidence=0.0, is_known=False)
            if self._recognizer_trained:
                try:
                    rec_result = self.recognizer.predict(face_crop)
                except Exception as e:
                    log.debug("Recognition error: %s", e)

            expr_result = ExpressionResult(expression='', score=0.0)
            if self.expression_analyzer and self.expression_enabled:
                cached = self._cache.get(track_id, {})
                if 'expression' not in cached or cached.get('expr_age', 0) >= self._expr_cache_max_age:
                    try:
                        expr_result = self.expression_analyzer.predict(face_crop)
                        if track_id not in self._cache:
                            self._cache[track_id] = {}
                        self._cache[track_id]['expression'] = expr_result
                        self._cache[track_id]['expr_age'] = 0
                    except Exception as e:
                        log.debug("Expression error: %s", e)
                else:
                    expr_result = cached.get('expression', expr_result)
                    self._cache[track_id]['expr_age'] = cached.get('expr_age', 0) + 1

            liveness_result = None
            if self.liveness_checker:
                try:
                    lv = self.liveness_checker.check(face_crop)
                    liveness_result = lv.is_live
                except Exception as e:
                    log.debug("Liveness error: %s", e)

            draw_face_overlay(
                frame, x1, y1, x2, y2,
                identity=rec_result.identity,
                confidence=rec_result.confidence,
                expression=expr_result.expression,
                expression_score=expr_result.score,
                liveness=liveness_result,
                show_confidence=self.display_cfg.get('show_confidence', True),
                show_expression=self.display_cfg.get('show_expression', True),
                show_liveness=self.display_cfg.get('show_liveness', False),
            )

            result = {
                'track_id': track_id,
                'bbox': (x1, y1, x2, y2),
                'identity': rec_result.identity,
                'confidence': rec_result.confidence,
                'expression': expr_result.expression,
                'expression_score': expr_result.score,
                'liveness': liveness_result,
            }
            self._frame_results.append(result)

            if self.event_logger and rec_result.is_known:
                try:
                    self.event_logger.log(
                        identity=rec_result.identity,
                        confidence=rec_result.confidence,
                        expression=expr_result.expression,
                        expression_score=expr_result.score,
                        liveness=liveness_result,
                    )
                except Exception as e:
                    log.debug("Event log error: %s", e)

        if self.display_cfg.get('show_fps', True):
            draw_fps(frame, fps)

        return frame

    def set_recognizer_trained(self, trained: bool = True):
        self._recognizer_trained = trained

    def get_frame_results(self):
        return list(self._frame_results)

    def cleanup(self):
        if self.event_logger:
            self.event_logger.close()
