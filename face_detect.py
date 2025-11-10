#!/usr/bin/env python3
"""
face_detect.py
Unified Face Detection demo + evaluator.

Backends:
  - haar: OpenCV Haar cascade (CPU fast)
  - dlib: dlib CNN model (robust; slower on CPU) -- requires mmod_human_face_detector.dat
  - mediapipe: MediaPipe FaceDetector (fast/light) -- requires mediapipe

Commands:
  - video: run on webcam/video file; draw boxes; optional save
  - eval:  run evaluation on a directory of images with GT .txt files, OR WIDER FACE split

Examples:
  # Webcam, Haar
  python face_detect.py video --backend haar

  # Video file with dlib CNN (upsample=1) and save output
  python face_detect.py video --backend dlib --src input.mp4 --model mmod_human_face_detector.dat --upsample 1 --save out_dlib.mp4

  # MediaPipe on a video
  python face_detect.py video --backend mediapipe --src input.mp4 --save out_mediapipe.mp4

  # Evaluate on a simple folder with per-image GT files (image.jpg + image.txt with 'x y w h' per line)
  python face_detect.py eval --backend haar --eval_dir ./samples --iou 0.5

  # Evaluate on WIDER FACE validation set using the official gt file
  python face_detect.py eval --backend dlib --wider_gt /path/to/wider_face_val_bbx_gt.txt --images_root /path/to/WIDER_val/images --model mmod_human_face_detector.dat
"""
import argparse, os, sys, time, glob
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import cv2 

# Optional deps
try:
    import dlib  # type: ignore
except Exception:
    dlib = None  # noqa: F401

try:
    import mediapipe as mp  # type: ignore
except Exception:
    mp = None  # noqa: F401

# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

    def as_xywh(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1


# -----------------------------
# Utilities
# -----------------------------

def iou(boxA: Tuple[int,int,int,int], boxB: Tuple[int,int,int,int]) -> float:
    """Intersection-over-Union between two boxes (x1,y1,x2,y2)."""
    (xA1, yA1, xA2, yA2) = boxA
    (xB1, yB1, xB2, yB2) = boxB
    interX1 = max(xA1, xB1); interY1 = max(yA1, yB1)
    interX2 = min(xA2, xB2); interY2 = min(yA2, yB2)
    interW = max(0, interX2 - interX1)
    interH = max(0, interY2 - interY1)
    inter = interW * interH
    areaA = max(0, xA2 - xA1) * max(0, yA2 - yA1)
    areaB = max(0, xB2 - xB1) * max(0, yB2 - yB1)
    denom = float(areaA + areaB - inter + 1e-9)
    return inter / denom


def nms(dets: List[Detection], iou_thresh: float = 0.5) -> List[Detection]:
    """Greedy Non-Max Suppression by score."""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    keep = []
    while dets:
        cur = dets.pop(0)
        keep.append(cur)
        dets = [d for d in dets if iou((cur.x1,cur.y1,cur.x2,cur.y2), (d.x1,d.y1,d.x2,d.y2)) < iou_thresh]
    return keep


def draw_boxes(frame, detections: List[Detection], label: str):
    for d in detections:
        cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), (0, 255, 0), 2)
        txt = f"{label} {d.score:.2f}" if d.score is not None else label
        cv2.putText(frame, txt, (d.x1, max(0, d.y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)


# -----------------------------
# Backends
# -----------------------------

class HaarBackend:
    def __init__(self, cascade_path: Optional[str] = None):
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade at: {cascade_path}")

    def detect(self, frame_bgr) -> List[Detection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        dets = []
        for (x, y, w, h) in faces:
            dets.append(Detection(x, y, x + w, y + h, score=1.0))
        return dets


class DlibCNNBackend:
    def __init__(self, model_path: str, upsample: int = 0):
        if dlib is None:
            raise ImportError("dlib not installed. Please install dlib to use this backend.")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Missing model: {model_path}")
        self.detector = dlib.cnn_face_detection_model_v1(model_path)
        self.upsample = int(upsample)

    def detect(self, frame_bgr) -> List[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        dets = self.detector(rgb, self.upsample)
        out = []
        for d in dets:
            r = d.rect
            conf = getattr(d, "confidence", 1.0)
            out.append(Detection(r.left(), r.top(), r.right(), r.bottom(), score=float(conf)))
        return out


class MediaPipeBackend:
    def __init__(self, min_conf: float = 0.5, model_selection: int = 0):
        if mp is None:
            raise ImportError("mediapipe not installed. Please install mediapipe to use this backend.")
        self.min_conf = float(min_conf)
        self.model_selection = int(model_selection)
        self._mp_fd = mp.solutions.face_detection
        self._detector = self._mp_fd.FaceDetection(model_selection=self.model_selection,
                                                   min_detection_confidence=self.min_conf)

    def detect(self, frame_bgr) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._detector.process(rgb)
        dets = []
        if res.detections:
            for det in res.detections:
                # Convert relative bbox to pixel coords
                bbox = det.location_data.relative_bounding_box
                x1 = int(bbox.xmin * w); y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w); y2 = int((bbox.ymin + bbox.height) * h)
                score = float(det.score[0]) if det.score else 1.0
                # clamp
                x1 = max(0, x1); y1 = max(0, y1); x2 = min(w-1, x2); y2 = min(h-1, y2)
                dets.append(Detection(x1, y1, x2, y2, score=score))
        return dets


def build_backend(name: str, args):
    name = name.lower()
    if name == "haar":
        return HaarBackend(getattr(args, "cascade", None))
    elif name == "dlib":
        return DlibCNNBackend(model_path=args.model, upsample=args.upsample)
    elif name == "mediapipe":
        return MediaPipeBackend(min_conf=args.conf, model_selection=args.model_selection)
    else:
        raise ValueError(f"Unknown backend: {name}")


# -----------------------------
# VIDEO COMMAND
# -----------------------------

def run_video(args):
    backend = build_backend(args.backend, args)

    # Source: webcam index or path
    src = 0 if str(args.src) == "0" else args.src
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.src}")

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(args.save, fourcc, fps_out, (w, h))

    t0, frames = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        dets = backend.detect(frame)
        if args.nms > 0:
            dets = nms(dets, args.nms)

        frames += 1
        fps = frames / max(1e-6, (time.time() - t0))
        draw_boxes(frame, dets, label=args.backend.upper())
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)

        if writer:
            writer.write(frame)
        cv2.imshow(f"Face Detection ({args.backend})", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


# -----------------------------
# EVAL COMMAND
# -----------------------------

def match_detections_to_gt(dets: List[Detection], gts: List[Tuple[int,int,int,int]], iou_thresh: float):
    """Greedy matching: sort detections by score, match to best IoU GT not yet matched."""
    dets_sorted = sorted(dets, key=lambda d: d.score, reverse=True)
    gt_used = [False] * len(gts)
    tp, fp, fn = 0, 0, 0
    ious = []

    for d in dets_sorted:
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if gt_used[j]:
                continue
            i = iou((d.x1,d.y1,d.x2,d.y2), gt)
            if i > best_iou:
                best_iou, best_j = i, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            gt_used[best_j] = True
            ious.append(best_iou)
        else:
            fp += 1
    fn = len(gts) - sum(gt_used)
    return tp, fp, fn, ious


def load_simple_gt(txt_path: str) -> List[Tuple[int,int,int,int]]:
    """Load per-image GT as lines: x y w h (pixels)."""
    gts = []
    if not os.path.isfile(txt_path):
        return gts
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4: 
                continue
            x, y, w, h = map(float, parts[:4])
            x1, y1 = int(round(x)), int(round(y))
            x2, y2 = int(round(x + w)), int(round(y + h))
            gts.append((x1, y1, x2, y2))
    return gts


def parse_wider_gt(gt_file: str) -> Dict[str, List[Tuple[int,int,int,int]]]:
    """
    Parse WIDER FACE gt file (e.g., wider_face_val_bbx_gt.txt).
    Format per image:
      <relative/image/path.jpg>
      <num_faces>
      x y w h blur expression illumination invalid occlusion pose ...
      x y w h ...
    Returns dict: rel_path -> list of (x1,y1,x2,y2)
    """
    mapping: Dict[str, List[Tuple[int,int,int,int]]] = {}
    with open(gt_file, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    i = 0
    while i < len(lines):
        rel_path = lines[i]; i += 1
        if i >= len(lines): break
        try:
            n = int(lines[i]); i += 1
        except ValueError:
            # Some splits include -1 etc.; skip malformed
            i += 1
            continue
        boxes = []
        for _ in range(n):
            if i >= len(lines): break
            parts = lines[i].split()
            i += 1
            if len(parts) < 4: 
                continue
            x, y, w, h = map(float, parts[:4])
            x1, y1 = int(round(x)), int(round(y))
            x2, y2 = int(round(x + w)), int(round(y + h))
            boxes.append((x1, y1, x2, y2))
        mapping[rel_path] = boxes
    return mapping


def evaluate_dataset(args):
    backend = build_backend(args.backend, args)

    total_tp = total_fp = total_fn = 0
    all_ious = []
    total_images = 0

    if args.wider_gt and args.images_root:
        gt_map = parse_wider_gt(args.wider_gt)
        for rel_path, gts in gt_map.items():
            img_path = os.path.join(args.images_root, rel_path)
            if not os.path.isfile(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            dets = backend.detect(img)
            if args.nms > 0:
                dets = nms(dets, args.nms)
            # Filter by confidence if requested
            if args.conf is not None:
                dets = [d for d in dets if d.score >= args.conf]
            tp, fp, fn, ious = match_detections_to_gt(dets, gts, args.iou)
            total_tp += tp; total_fp += fp; total_fn += fn
            all_ious += ious
            total_images += 1

            if args.write_vis_dir:
                os.makedirs(args.write_vis_dir, exist_ok=True)
                vis = img.copy()
                draw_boxes(vis, dets, args.backend.upper())
                for (x1,y1,x2,y2) in gts:
                    cv2.rectangle(vis, (x1,y1), (x2,y2), (0,0,255), 2)  # GT in red
                out_path = os.path.join(args.write_vis_dir, os.path.basename(rel_path))
                cv2.imwrite(out_path, vis)

    elif args.eval_dir:
        # Simple per-image GT format in a folder
        img_exts = {".jpg",".jpeg",".png",".bmp"}
        for img_path in sorted(glob.glob(os.path.join(args.eval_dir, "*"))):
            if os.path.splitext(img_path)[1].lower() not in img_exts:
                continue
            base = os.path.splitext(os.path.basename(img_path))[0]
            gt_path = os.path.join(args.eval_dir, base + ".txt")
            gts = load_simple_gt(gt_path)

            img = cv2.imread(img_path)
            if img is None:
                continue
            dets = backend.detect(img)
            if args.nms > 0:
                dets = nms(dets, args.nms)
            if args.conf is not None:
                dets = [d for d in dets if d.score >= args.conf]
            tp, fp, fn, ious = match_detections_to_gt(dets, gts, args.iou)
            total_tp += tp; total_fp += fp; total_fn += fn
            all_ious += ious
            total_images += 1

            if args.write_vis_dir:
                os.makedirs(args.write_vis_dir, exist_ok=True)
                vis = img.copy()
                draw_boxes(vis, dets, args.backend.upper())
                for (x1,y1,x2,y2) in gts:
                    cv2.rectangle(vis, (x1,y1), (x2,y2), (0,0,255), 2)  # GT in red
                    cv2.putText(vis, "GT", (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                out_path = os.path.join(args.write_vis_dir, base + "_vis.jpg")
                cv2.imwrite(out_path, vis)
    else:
        raise ValueError("Provide --eval_dir or (--wider_gt and --images_root)")

    precision = total_tp / max(1, (total_tp + total_fp))
    recall    = total_tp / max(1, (total_tp + total_fn))
    f1        = (2*precision*recall) / max(1e-9, (precision + recall))
    mean_iou  = (sum(all_ious)/len(all_ious)) if all_ious else 0.0

    print("==== Evaluation ====")
    print(f"Images:    {total_images}")
    print(f"TP / FP / FN: {total_tp} / {total_fp} / {total_fn}")
    print(f"IoU@{args.iou:.2f}: Precision={precision:.4f}  Recall={recall:.4f}  F1={f1:.4f}")
    print(f"Mean IoU (matched): {mean_iou:.4f}")


# -----------------------------
# CLI
# -----------------------------

def main():
    p = argparse.ArgumentParser(description="Unified Face Detection (video + eval)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Common options template
    def add_common(sp):
        sp.add_argument("--backend", choices=["haar","dlib","mediapipe"], required=True)
        sp.add_argument("--nms", type=float, default=0.4, help="NMS IoU threshold (0 to disable)")
        sp.add_argument("--conf", type=float, default=None, help="Min confidence (where supported)")
        # dlib
        sp.add_argument("--model", type=str, default="", help="Path to dlib CNN model (.dat)")
        sp.add_argument("--upsample", type=int, default=0, help="dlib: number of upsample pyramids")
        # mediapipe
        sp.add_argument("--model_selection", type=int, default=0, help="mediapipe: 0 or 1")

        # haar
        sp.add_argument("--cascade", type=str, default=None, help="(optional) path to haarcascade xml")

    sp_vid = sub.add_parser("video", help="Run live/video detection")
    add_common(sp_vid)
    sp_vid.add_argument("--src", default="0", help="0 for webcam, or path to video file")
    sp_vid.add_argument("--save", default="", help="Optional output video path")
    sp_vid.set_defaults(func=run_video)

    sp_eval = sub.add_parser("eval", help="Evaluate on dataset")
    add_common(sp_eval)
    sp_eval.add_argument("--eval_dir", type=str, default="", help="Folder with images and per-image .txt GT")
    sp_eval.add_argument("--wider_gt", type=str, default="", help="Path to wider_face_*_bbx_gt.txt")
    sp_eval.add_argument("--images_root", type=str, default="", help="Root to WIDER images")
    sp_eval.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    sp_eval.add_argument("--write_vis_dir", type=str, default="", help="(optional) write visualization jpgs here")
    sp_eval.set_defaults(func=evaluate_dataset)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
