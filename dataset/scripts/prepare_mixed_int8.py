#!/usr/bin/env python3
"""Prepare 500 calibration images: at most two real images/day, then COCO.

Source files are retained. Real images use floating-point YOLO person boxes;
a full-frame fallback is recorded when detection fails. Holdout is COCO only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--real', type=Path, default=Path('dataset/det-datasets/real'))
    p.add_argument('--selection', type=Path, default=Path('dataset/det-datasets/choosed/selection.json'))
    p.add_argument('--detector', type=Path, default=Path('weights/yolo26m-pose.pt'))
    p.add_argument('--output', type=Path, default=Path('dataset/int8_mixed_daily2'))
    p.add_argument('--calibration', type=int, default=500)
    p.add_argument('--validation', type=int, default=100)
    p.add_argument('--max-per-day', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.output.exists() or min(args.calibration, args.validation, args.max_per_day) < 1:
        p.error('Use a new output directory and positive sample counts')
    days = {}
    for path in sorted(args.real.iterdir()):
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'):
            continue
        day = path.name[:8]
        if len(day) != 8 or not day.isdigit():
            p.error(f'Expected YYYYMMDD filename prefix: {path.name}')
        days.setdefault(day, []).append(path)
    chosen = []
    for day, paths in sorted(days.items()):
        count = min(len(paths), args.max_per_day)
        indices = [round(i * (len(paths)-1) / (count-1)) for i in range(count)] if count > 1 else [0]
        chosen.extend(paths[index] for index in indices)
    if not chosen:
        p.error('No real images found')
    if len(chosen) > args.calibration:
        chosen = sorted(random.Random(args.seed).sample(chosen, args.calibration))
    import cv2
    from ultralytics import YOLO
    detector = YOLO(str(args.detector))
    real, seen = [], set()
    for path in chosen:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Unreadable image: {path}')
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        h, w = image.shape[:2]
        result = detector.predict(image, conf=0.15, classes=[0], device=0, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        boxes = [box.tolist() for box in boxes if min(box[2]-box[0], box[3]-box[1]) > 20]
        box = max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1])) if boxes else [0, 0, w, h]
        real.append({'path': str(path.absolute()), 'group': path.name[:8], 'scene': 'real_massage',
                     'bbox': box, 'bbox_source': 'yolo26_float' if boxes else 'full_frame_fallback',
                     'sha256': digest, 'intrinsics': None})
    coco = json.loads(args.selection.read_text())['images']
    random.Random(args.seed).shuffle(coco)
    needed = args.calibration-len(real)
    if len(coco) < needed+args.validation:
        p.error('Insufficient COCO images')

    def record(row):
        path = (args.selection.parent/row['file_name']).absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        return {'path': str(path), 'group': f"coco_{row['image_id']}", 'scene': 'coco_person',
                'bbox': max(row['persons'], key=lambda x: x['bbox_area_px'])['bbox_xyxy'],
                'bbox_source': 'coco_annotation', 'intrinsics': None}

    calibration = real + [record(row) for row in coco[:needed]]
    validation = [record(row) for row in coco[needed:needed+args.validation]]
    args.output.mkdir(parents=True)
    for split, rows in [('calibration', calibration), ('validation', validation)]:
        target = args.output/split
        target.mkdir()
        (target/'manifest.json').write_text(json.dumps(rows, indent=2))
    summary = {'real_calibration': len(real), 'coco_calibration': needed, 'calibration': len(calibration),
               'coco_validation': len(validation), 'real_validation': 0,
               'full_frame_fallbacks': [r['path'] for r in real if r['bbox_source']=='full_frame_fallback'],
               'max_per_day': args.max_per_day,
               'real_per_day': {day: sum(r['group'] == day for r in real) for day in days},
               'note': 'Real images capped per day; source files retained. No independent business accuracy estimate.'}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
