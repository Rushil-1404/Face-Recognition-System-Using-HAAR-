#!/usr/bin/env python3
"""
Build and save face recognition model from enrolled data.

Usage:
  python scripts/build_embeddings.py --backend lbph
  python scripts/build_embeddings.py --backend embedding
"""
import argparse
import glob
import logging
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

log = logging.getLogger(__name__)


def load_dataset(data_dir: str):
    """Load face images from data/raw/<name>/*.jpg structure."""
    images, labels = [], []
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    if not os.path.isdir(data_dir):
        log.error("Data directory not found: %s", data_dir)
        return images, labels

    for person_dir in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person_dir)
        if not os.path.isdir(person_path):
            continue
        count = 0
        for ext in exts:
            for img_path in glob.glob(os.path.join(person_path, ext)):
                img = cv2.imread(img_path)
                if img is not None:
                    images.append(img)
                    labels.append(person_dir)
                    count += 1
        log.info("Loaded %d images for '%s'", count, person_dir)

    return images, labels


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s [%(levelname)s] %(message)s')
    p = argparse.ArgumentParser(description='Build face recognition model from enrolled data')
    p.add_argument('--backend', choices=['lbph', 'embedding'], default='lbph',
                   help='Recognizer backend')
    p.add_argument('--data_dir', default='data/raw', help='Data root directory')
    p.add_argument('--output', default='', help='Output model path')
    p.add_argument('--threshold', type=float, default=None,
                   help='Recognition threshold (backend-specific default used if not given)')
    args = p.parse_args()

    images, labels = load_dataset(args.data_dir)
    if not images:
        log.error("No images found in %s. Please enroll faces first.", args.data_dir)
        sys.exit(1)

    log.info("Loaded %d images for %d identities: %s",
             len(images), len(set(labels)), sorted(set(labels)))

    if args.backend == 'lbph':
        from core.recognition.lbph_recognizer import LBPHRecognizer
        threshold = args.threshold or 80.0
        rec = LBPHRecognizer(threshold=threshold)
        rec.train(images, labels)
        output = args.output or 'data/models/lbph_model.yml'
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        rec.save(output)
        log.info("LBPH model saved to %s", output)

    elif args.backend == 'embedding':
        from core.recognition.embedding_recognizer import EmbeddingRecognizer
        threshold = args.threshold or 0.65
        rec = EmbeddingRecognizer(threshold=threshold)
        rec.train(images, labels)
        output = args.output or 'data/embeddings/embeddings.pkl'
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        rec.save(output)
        log.info("Embeddings saved to %s", output)

    log.info("Done. Run the app with: python -m app.main")


if __name__ == '__main__':
    main()
