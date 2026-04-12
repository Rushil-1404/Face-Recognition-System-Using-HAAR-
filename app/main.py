#!/usr/bin/env python3
"""
Face Analytics Application - Main Entrypoint

Usage:
  python -m app.main                              # default config, webcam
  python -m app.main --config configs/fast.yaml  # fast preset
  python -m app.main --src input.mp4             # process video file
  python -m app.main --backend-det yunet         # override detection backend
"""
import argparse
import logging
import os
import sys

import cv2


def setup_logging(level: str = 'INFO'):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def parse_args():
    p = argparse.ArgumentParser(description='Face Analytics App')
    p.add_argument('--config', default=None, help='Path to YAML config override file')
    p.add_argument('--src', default=None, help='Camera source (default from config). Use 0 for webcam')
    p.add_argument('--save', default='', help='Optional output video path')
    p.add_argument('--backend-det', default=None, dest='backend_det',
                   help='Detection backend: haar|yunet')
    p.add_argument('--backend-rec', default=None, dest='backend_rec',
                   help='Recognition backend: lbph|embedding')
    p.add_argument('--backend-expr', default=None, dest='backend_expr',
                   help='Expression backend: fer|deepface')
    p.add_argument('--no-expression', action='store_true', help='Disable expression analysis')
    p.add_argument('--liveness', action='store_true', help='Enable liveness check')
    p.add_argument('--log-level', default='INFO', help='Logging level')
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    log = logging.getLogger(__name__)

    from app.config import load_config
    overrides = {}
    if args.backend_det:
        overrides.setdefault('detection', {})['backend'] = args.backend_det
    if args.backend_rec:
        overrides.setdefault('recognition', {})['backend'] = args.backend_rec
    if args.backend_expr:
        overrides.setdefault('expression', {})['backend'] = args.backend_expr
    if args.no_expression:
        overrides.setdefault('expression', {})['enabled'] = False
    if args.liveness:
        overrides.setdefault('liveness', {})['enabled'] = True

    config = load_config(args.config, overrides if overrides else None)

    cam_cfg = config.get('camera', {})
    src_raw = args.src if args.src is not None else str(cam_cfg.get('source', 0))
    try:
        src = int(src_raw)
    except (ValueError, TypeError):
        src = src_raw

    from app.pipeline import FaceAnalyticsPipeline
    pipeline = FaceAnalyticsPipeline(config)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        log.error("Cannot open video source: %s", src)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get('width', 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get('height', 720))

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(args.save, fourcc, fps_out, (w, h))
        log.info("Saving output to: %s", args.save)

    det_backend = config.get('detection', {}).get('backend', 'haar')
    log.info("Starting face analytics pipeline (detection: %s)", det_backend)
    log.info("Press ESC or Q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.info("End of stream.")
                break

            frame = pipeline.process_frame(frame)

            if writer:
                writer.write(frame)

            cv2.imshow('Face Analytics', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        pipeline.cleanup()
        log.info("Done.")


if __name__ == '__main__':
    main()
