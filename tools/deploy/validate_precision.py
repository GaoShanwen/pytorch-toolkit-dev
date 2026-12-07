#!/usr/bin/env python3
"""Compare TensorRT output errors and GPU latency on held-out model inputs."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=('yolo', 'dinov3'), required=True)
    p.add_argument('--reference', type=Path, required=True, help='ONNX reference for YOLO; TRT engine for DINOv3')
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=100)
    args = p.parse_args()
    import cv2
    import numpy as np
    import torch
    from tools.project.runtime import GraphRunner
    from ultralytics.data.augment import LetterBox
    reference = GraphRunner(args.reference, 'onnx' if args.reference.suffix == '.onnx' else 'trt')
    quantized = GraphRunner(args.engine, 'trt')
    records = json.loads(args.data.read_text())
    if args.kind == 'dinov3':
        records = [row for row in records if row['graph'] == 'backbone']
    metrics, times = [], {'reference': [], 'candidate': []}
    for row in records[:args.limit]:
        if args.kind == 'yolo':
            image = cv2.imread(row['path'])
            image = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=image)
            array = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        else:
            with np.load(args.data.parent / row['file']) as data:
                array = data['input'].astype(np.float32)
        tensor = torch.from_numpy(array).cuda()
        outputs = []
        for name, runner in (('reference', reference), ('candidate', quantized)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = runner({runner.inputs[0]: tensor})
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1000)
            outputs.append([value.float().cpu().numpy() for value in result])
        values = []
        for a, b in zip(*outputs):
            if not np.isfinite(b).all():
                raise RuntimeError('Nonfinite candidate outputs')
            delta = a - b
            values.append({'rmse': float(np.sqrt(np.mean(delta ** 2))),
                           'relative_l2': float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(a.ravel()), 1e-12)),
                           'max_abs': float(np.max(np.abs(delta)))})
        metrics.append(values)
    # Same CUDA input, same TRT execution path; excludes image loading and preprocessing.
    benchmark = {}
    for name, runner in (('reference', reference), ('candidate', quantized)):
        for _ in range(10):
            runner({runner.inputs[0]: tensor})
        samples = []
        for _ in range(50):
            torch.cuda.synchronize()
            start = time.perf_counter()
            runner({runner.inputs[0]: tensor})
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
        benchmark[name] = {'median_ms': float(np.median(samples)), 'p95_ms': float(np.percentile(samples, 95))}
    report = {'kind': args.kind, 'samples': len(metrics), 'reference': str(args.reference),
              'engine': str(args.engine), 'engine_bytes': args.engine.stat().st_size,
              'benchmark': benchmark, 'mean_relative_l2': float(np.mean([v['relative_l2'] for m in metrics for v in m])),
              'mean_rmse': float(np.mean([v['rmse'] for m in metrics for v in m])), 'per_sample': metrics,
              'note': 'Raw tensor agreement, not COCO AP or metric 3D accuracy. ONNX reference timing includes host transfers.'}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != 'per_sample'}, indent=2))


if __name__ == '__main__':
    main()
