import cv2
import numpy as np
from typing import Optional

COLORS = {
    'known': (0, 220, 0),
    'unknown': (0, 100, 255),
    'box': (0, 255, 0),
    'expression': (255, 200, 0),
    'liveness_ok': (0, 255, 100),
    'liveness_fail': (0, 50, 255),
    'fps': (200, 200, 200),
}


def draw_face_overlay(
    frame,
    x1: int, y1: int, x2: int, y2: int,
    identity: str = "",
    confidence: float = 0.0,
    expression: str = "",
    expression_score: float = 0.0,
    liveness: Optional[bool] = None,
    show_confidence: bool = True,
    show_expression: bool = True,
    show_liveness: bool = False,
):
    color = COLORS['known'] if identity and identity.lower() != 'unknown' else COLORS['unknown']
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    labels = []
    if identity:
        lbl = identity
        if show_confidence and confidence > 0:
            lbl += f" {confidence:.2f}"
        labels.append((lbl, color))

    if show_expression and expression:
        expr_lbl = expression
        if expression_score > 0:
            expr_lbl += f" {expression_score:.2f}"
        labels.append((expr_lbl, COLORS['expression']))

    if show_liveness and liveness is not None:
        lv_lbl = "LIVE" if liveness else "SPOOF"
        lv_color = COLORS['liveness_ok'] if liveness else COLORS['liveness_fail']
        labels.append((lv_lbl, lv_color))

    for i, (lbl, lbl_color) in enumerate(labels):
        y_off = max(0, y1 - 10 - i * 22)
        cv2.putText(frame, lbl, (x1, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, lbl_color, 2)


def draw_fps(frame, fps: float):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['fps'], 2)
