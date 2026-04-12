#!/usr/bin/env python3
"""
Enroll a person into the face recognition system.

Usage:
  python scripts/enroll_person.py --name "Alice" --source 0
  python scripts/enroll_person.py --name "Bob" --images_dir data/raw/Bob
"""
import argparse
import os
import sys
import time

import cv2


def capture_from_webcam(name: str, source: int, num_samples: int, output_dir: str):
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam {source}")

    os.makedirs(output_dir, exist_ok=True)
    count = 0
    print(f"Capturing {num_samples} face samples for '{name}'. Press ESC to stop early.")

    while count < num_samples:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        display = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(display, f"Captured: {count}/{num_samples}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 200), 2)
        cv2.imshow('Enroll Face', display)

        if len(faces) > 0 and cv2.waitKey(1) & 0xFF != 255:
            x, y, w, h = faces[0]
            face_crop = frame[y:y + h, x:x + w]
            path = os.path.join(output_dir, f"{name}_{count:04d}.jpg")
            cv2.imwrite(path, face_crop)
            count += 1
            time.sleep(0.2)
        elif cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Enrolled {count} samples for '{name}' in {output_dir}")
    return count


def enroll_from_directory(name: str, images_dir: str, output_dir: str):
    import glob
    os.makedirs(output_dir, exist_ok=True)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    count = 0
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(images_dir, ext)))

    for img_path in sorted(files):
        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_crop = img[y:y + h, x:x + w]
            out_path = os.path.join(output_dir, f"{name}_{count:04d}.jpg")
            cv2.imwrite(out_path, face_crop)
            count += 1

    print(f"Enrolled {count} samples for '{name}' from {images_dir}")
    return count


def main():
    p = argparse.ArgumentParser(description='Enroll face samples')
    p.add_argument('--name', required=True, help='Person name')
    p.add_argument('--source', type=int, default=0, help='Webcam index (default 0)')
    p.add_argument('--images_dir', default='', help='Directory of existing images to enroll from')
    p.add_argument('--num_samples', type=int, default=30, help='Number of samples to capture')
    p.add_argument('--output_dir', default='', help='Output directory (default: data/raw/<name>)')
    args = p.parse_args()

    output_dir = args.output_dir or os.path.join('data', 'raw', args.name)

    if args.images_dir:
        enroll_from_directory(args.name, args.images_dir, output_dir)
    else:
        capture_from_webcam(args.name, args.source, args.num_samples, output_dir)


if __name__ == '__main__':
    main()
