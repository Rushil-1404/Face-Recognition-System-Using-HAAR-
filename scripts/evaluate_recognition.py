#!/usr/bin/env python3
"""
Evaluate face recognition accuracy on a labeled dataset.

Usage:
  python scripts/evaluate_recognition.py --data_dir data/raw --backend lbph
"""
import argparse
import glob
import logging
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

log = logging.getLogger(__name__)


def load_dataset(data_dir: str):
    images, labels = [], []
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    if not os.path.isdir(data_dir):
        log.error("Data directory not found: %s", data_dir)
        return images, labels

    for person_dir in sorted(os.listdir(data_dir)):
        person_path = os.path.join(data_dir, person_dir)
        if not os.path.isdir(person_path):
            continue
        for ext in exts:
            for img_path in glob.glob(os.path.join(person_path, ext)):
                img = cv2.imread(img_path)
                if img is not None:
                    images.append(img)
                    labels.append(person_dir)

    return images, labels


def evaluate(recognizer, images, labels):
    correct = 0
    total = len(images)
    for img, true_label in zip(images, labels):
        result = recognizer.predict(img)
        if result.identity == true_label:
            correct += 1
    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s [%(levelname)s] %(message)s')
    p = argparse.ArgumentParser(description='Evaluate face recognition accuracy')
    p.add_argument('--data_dir', default='data/raw', help='Data directory')
    p.add_argument('--backend', choices=['lbph', 'embedding'], default='lbph')
    p.add_argument('--model_path', default='', help='Path to trained model')
    p.add_argument('--threshold', type=float, default=None)
    args = p.parse_args()

    images, labels = load_dataset(args.data_dir)
    if not images:
        log.error("No images found. Enroll faces first.")
        sys.exit(1)

    log.info("Loaded %d images for %d identities", len(images), len(set(labels)))

    if args.backend == 'lbph':
        from core.recognition.lbph_recognizer import LBPHRecognizer
        threshold = args.threshold or 80.0
        rec = LBPHRecognizer(threshold=threshold)
        model_path = args.model_path or 'data/models/lbph_model.yml'
        if os.path.isfile(model_path):
            rec.load(model_path)
        else:
            log.warning("Model not found at %s. Training on full dataset (no split).", model_path)
            rec.train(images, labels)
            rec.set_recognizer_trained = True

    elif args.backend == 'embedding':
        from core.recognition.embedding_recognizer import EmbeddingRecognizer
        threshold = args.threshold or 0.65
        rec = EmbeddingRecognizer(threshold=threshold)
        emb_path = args.model_path or 'data/embeddings/embeddings.pkl'
        if os.path.isfile(emb_path):
            rec.load(emb_path)
        else:
            log.warning("Embeddings not found at %s. Training on full dataset.", emb_path)
            rec.train(images, labels)

    accuracy, correct, total = evaluate(rec, images, labels)
    log.info("Accuracy: %.2f%% (%d/%d correct)", accuracy * 100, correct, total)


if __name__ == '__main__':
    main()
