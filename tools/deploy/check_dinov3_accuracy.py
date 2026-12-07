#!/usr/bin/env python3
"""Diagnose DINOv3 INT8 engine accuracy against the PyTorch reference.

Read-only diagnostic. It does not modify calibration data, the engine, the
exported ONNX, or any runtime/config script.

For every real image the script:
  1. Runs the real SAM 3D Body PyTorch pipeline to capture the exact tensors
     that enter the DINOv3 backbone (body crop, left-hand crop, right-hand
     crop), using the production preprocessing path.
  2. Runs those tensors through the original PyTorch DINOv3 encoder.
  3. Runs the same tensors through the TensorRT engine.
  4. Reports max_abs error, relative L2 error and cosine similarity.
  5. Optionally feeds both feature sets into the *same* SAM PyTorch decoders
     and MHR head to measure the downstream impact.

The PyTorch reference is forced onto the real encoder: TensorRT is disabled
for the reference model, and the PyTorch DINOv3 weights are loaded from the
SAM checkpoint. The reference is never routed through TensorRT.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SAM_REPO = Path(os.environ.get("SAM_3D_BODY_REPO", "/home/gwj/workspace/Fast-SAM-3D-Body"))
if SAM_REPO.is_dir():
    sys.path.insert(0, str(SAM_REPO))

import torch  # noqa: E402  (torch is required for the module-level nn.Module subclass)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, nargs='+', required=True,
                   help='Real images to run (paths).')
    p.add_argument('--engine', type=Path, default=REPO / 'weights/quantized/dinov3_int8_daily2/backbone.engine')
    p.add_argument('--checkpoint', type=Path, default=REPO / 'weights/sam-3d-body-dinov3/model.ckpt')
    p.add_argument('--mhr-assets', type=Path, default=REPO / 'weights/sam-3d-body-dinov3/assets')
    p.add_argument('--output', type=Path, default=REPO / 'output/dinov3_accuracy/dinov3_accuracy.json')
    p.add_argument('--intrinsics', type=float, nargs=4, default=[615.0, 615.0, 320.0, 240.0],
                   help='fx fy cx cy')
    p.add_argument('--batch', type=int, default=3,
                   help='Engine fixed batch (profile opt shape).')
    p.add_argument('--max-images', type=int, default=0, help='0 = all')
    p.add_argument('--downstream', action='store_true',
                   help='Also run the SAM PyTorch decoders with both feature sets.')
    p.add_argument('--downstream-limit', type=int, default=0,
                   help='Run the downstream comparison on at most N images (0 = all). '
                        'The feature comparison always runs on every image.')
    p.add_argument('--no-reference', action='store_true',
                   help='Skip the PyTorch reference (engine only).')
    return p.parse_args()


# --------------------------------------------------------------------------
# Reference / engine execution helpers
# --------------------------------------------------------------------------
class TRTEngine:
    """Minimal TensorRT runner for the DINOv3 backbone engine."""

    def __init__(self, path):
        import numpy as np
        import tensorrt as trt
        import torch
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Cannot deserialize engine {path}')
        self.context = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names if n not in self.inputs]
        self.dtypes = {n: torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(n)))).dtype
                       for n in self.names}
        self.profile_batch = int(self.engine.get_tensor_profile_shape(self.inputs[0], 0)[1][0])

    def __call__(self, tensor):
        """Run one engine invocation for a batch of <= profile batch size."""
        torch = self.torch
        count = tensor.shape[0]
        limit = self.profile_batch
        outputs = []
        for start in range(0, count, limit):
            chunk = tensor[start:start + limit]
            if chunk.shape[0] < limit:
                chunk = torch.cat([chunk, chunk[-1:].expand(limit - chunk.shape[0], *chunk.shape[1:])], 0)
            buffers = {n: chunk.to(device='cuda', dtype=self.dtypes[self.inputs[0]]).contiguous() for n in self.inputs}
            with torch.cuda.device(buffers[self.inputs[0]].device):
                for name, buf in buffers.items():
                    if not self.context.set_input_shape(name, tuple(buf.shape)):
                        raise ValueError(f'Engine profile rejects {name}={tuple(buf.shape)}')
                for name in self.outputs:
                    shape = tuple(self.context.get_tensor_shape(name))
                    buffers[name] = torch.empty(shape, device='cuda', dtype=self.dtypes[name])
                for name, buf in buffers.items():
                    self.context.set_tensor_address(name, buf.data_ptr())
                if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                    raise RuntimeError('TensorRT execution failed')
                torch.cuda.current_stream().synchronize()
            outputs.append([buffers[n][:count] if start == 0 and count <= limit else buffers[n][:chunk.shape[0]]
                            for n in self.outputs])
        if len(outputs) == 1:
            return outputs[0]
        return [torch.cat([o[i] for o in outputs], 0) for i in range(len(self.outputs))]


def metrics(reference, candidate):
    """max_abs, relative L2 and cosine similarity between two feature maps."""
    import torch
    a = reference.float()
    b = candidate.float()
    delta = a - b
    denom = torch.linalg.vector_norm(a.reshape(-1)).clamp_min(1e-12)
    relative_l2 = torch.linalg.vector_norm(delta.reshape(-1)) / denom
    max_abs = delta.abs().max()
    cos = torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).reshape(())
    return {'max_abs': float(max_abs), 'relative_l2': float(relative_l2), 'cosine': float(cos),
            'reference_abs_mean': float(a.abs().mean()), 'reference_absmax': float(a.abs().max()),
            'delta_mean': float(delta.mean()), 'delta_std': float(delta.std())}


# --------------------------------------------------------------------------
# Backbone input capture from the real SAM pipeline
# --------------------------------------------------------------------------
class BackboneCapture:
    """Captures the exact tensors entering the DINOv3 backbone."""

    def __init__(self, model):
        self.model = model
        self.batches = []
        self._handle = model.backbone.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        import torch
        x = None
        if args:
            x = args[0]
        elif kwargs.get('x') is not None:
            x = kwargs['x']
        if x is not None and torch.is_tensor(x):
            # Store the tensor exactly as the backbone receives it (pre-cast).
            self.batches.append(x.detach().float().cpu().clone())

    def close(self):
        self._handle.remove()


def build_sam_model(args):
    """Load the SAM 3D Body model with the genuine PyTorch DINOv3 encoder."""
    os.environ['USE_TRT_BACKBONE'] = '0'   # reference must not silently use TensorRT
    os.environ.pop('TRT_BACKBONE_PATH', None)
    import torch
    from sam_3d_body.build_models import load_sam_3d_body
    mhr_assets = Path(args.mhr_assets)
    mhr_model = mhr_assets / 'mhr_model.pt'
    model, cfg = load_sam_3d_body(str(args.checkpoint), device='cuda',
                                 mhr_path=str(mhr_model) if mhr_model.is_file() else '')
    backend = model.backbone
    if getattr(backend, '_use_tensorrt', False):
        raise RuntimeError('Reference backbone unexpectedly in TensorRT mode')
    if not hasattr(backend, 'encoder'):
        raise RuntimeError('Reference backbone has no PyTorch encoder')
    return model, cfg


def run_capture(model, cfg, image_path, intrinsics):
    """Run the real pipeline once and return the captured backbone inputs."""
    import numpy as np
    import torch
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
    import cv2

    capture = BackboneCapture(model)
    try:
        estimator = SAM3DBodyEstimator(model, cfg)
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f'Unreadable image {image_path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fx, fy, cx, cy = intrinsics
        cam_int = torch.from_numpy(
            np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)).unsqueeze(0)
        estimator.process_one_image(rgb, cam_int=cam_int, inference_type='full')
    finally:
        capture.close()
    return capture.batches


class FeatureSwapBackbone(torch.nn.Module):
    """Wraps the real backbone and returns pre-computed features instead.

    Lets the *identical* SAM PyTorch pipeline run twice - once with the
    reference DINOv3 features, once with the TensorRT engine features - so
    the downstream difference is caused only by the backbone features.
    """

    def __init__(self, module, features):
        super().__init__()
        self.module = module
        self.features = features
        self.patch_size = getattr(module, 'patch_size', 16)
        self.embed_dim = getattr(module, 'embed_dim', 1280)
        self.embed_dims = self.embed_dim
        self._use_tensorrt = False
        self._compiled = False

    def forward(self, x, extra_embed=None):
        assert extra_embed is None, 'TensorRT backbone does not support extra_embed'
        count = x.shape[0]
        features = self.features
        if features.shape[0] != count:
            # Repeat the single captured feature map for the requested batch.
            index = min(count, features.shape[0]) - 1
            features = features[index:index + 1].expand(count, *features.shape[1:])
        return features.to(dtype=x.dtype)

    def get_layer_depth(self, param_name, prefix='encoder.'):
        return 0, 1


def run_pipeline_with_features(model, cfg, image_path, intrinsics, features):
    """Run the complete SAM pipeline with the backbone output replaced.

    Returns the final pose/mesh outputs so the two runs can be compared.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
    import cv2

    original = model.backbone
    model.backbone = FeatureSwapBackbone(original, features)
    captured = {}
    try:
        # Capture the decoder output (3D pose + camera) for both branches.
        import types
        for branch, name in (('body', 'forward_decoder'), ('hand', 'forward_decoder_hand')):
            original_method = getattr(model, name)

            def record(self, image_embeddings, *pos, _branch=branch, _original=original_method, **kw):
                result = _original(image_embeddings, *pos, **kw)
                if _branch not in captured:
                    pose = result[1] if isinstance(result, tuple) else result
                    if isinstance(pose, list):
                        pose = pose[-1]
                    captured[_branch] = {
                        key: value.detach().float().cpu().clone()
                        for key, value in pose.items() if torch.is_tensor(value)
                    }
                return result

            setattr(model, name, types.MethodType(record, model))

        estimator = SAM3DBodyEstimator(model, cfg)
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f'Unreadable image {image_path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fx, fy, cx, cy = intrinsics
        cam_int = torch.from_numpy(
            np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            estimator.process_one_image(rgb, cam_int=cam_int, inference_type='full')
    finally:
        model.backbone = original
    return captured


def compare_feature_sets(reference, candidate, prefix=''):
    """Compare two dictionaries of tensors."""
    import torch
    out = {}
    for key in reference:
        if key not in candidate:
            continue
        a = reference[key]
        b = candidate[key]
        if not torch.is_tensor(a) or not torch.is_tensor(b) or a.shape != b.shape:
            continue
        a = a.float()
        b = b.float()
        delta = a - b
        norm = torch.linalg.vector_norm(a.reshape(-1)).clamp_min(1e-12)
        out[f'{prefix}{key}'] = {
            'shape': list(a.shape),
            'max_abs': float(delta.abs().max()),
            'relative_l2': float(torch.linalg.vector_norm(delta.reshape(-1)) / norm),
            'mean_abs': float(delta.abs().mean()),
            'reference_mean': float(a.mean()),
        }
    return out


def main():
    args = parse_args()
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')

    images = [Path(p) for p in args.images]
    if args.max_images:
        images = images[:args.max_images]

    print(f'[diag] loading SAM 3D Body PyTorch model (reference encoder) ...', flush=True)
    model, cfg = build_sam_model(args)
    dtype = model.backbone_dtype
    print(f'[diag] reference backbone dtype: {dtype}; '
          f'backbone class: {type(model.backbone).__name__}', flush=True)

    engine = TRTEngine(args.engine)
    print(f'[diag] engine: {args.engine}\n[diag] engine profile batch: {engine.profile_batch}, '
          f'inputs={engine.inputs}, outputs={engine.outputs}', flush=True)

    results = []
    downstream_done = 0
    for index, image_path in enumerate(images):
        print(f'\n[diag] === {index + 1}/{len(images)} {image_path} ===', flush=True)
        try:
            captured = run_capture(model, cfg, image_path, args.intrinsics)
        except Exception as exc:  # keep going, record the failure
            import traceback
            print(f'[diag] capture failed: {exc}', flush=True)
            traceback.print_exc()
            results.append({'image': str(image_path), 'error': repr(exc)})
            continue

        # The pipeline runs the backbone on body crops and then on hand crops.
        # Concatenate every captured tensor into one batch for a single run.
        entries = []
        for tensor in captured:
            tensor = tensor.cuda().to(dtype=torch.float32)
            entries.append(tensor)
        if not entries:
            print('[diag] no backbone input captured', flush=True)
            continue
        batch = torch.cat(entries, 0)
        print(f'[diag] captured {len(entries)} backbone call(s), total crops={batch.shape[0]}', flush=True)

        sample = {'image': str(image_path), 'num_crops': int(batch.shape[0])}

        engine_out = engine(batch)
        engine_features = engine_out[0].float()

        if not args.no_reference:
            # The genuine PyTorch DINOv3 encoder, same dtype as production.
            encoder = model.backbone.encoder
            with torch.no_grad():
                reference = encoder.get_intermediate_layers(
                    batch.to(dtype=dtype), n=1, reshape=True, norm=True)[-1].float()
            sample['feature'] = metrics(reference, engine_features)
            sample['feature']['reference_shape'] = list(reference.shape)
            sample['feature']['engine_shape'] = list(engine_features.shape)
            print(f"[diag] feature: max_abs={sample['feature']['max_abs']:.6g} "
                  f"relative_l2={sample['feature']['relative_l2']:.6g} "
                  f"cosine={sample['feature']['cosine']:.8f}", flush=True)

            if args.downstream and (not args.downstream_limit or downstream_done < args.downstream_limit):
                downstream_done += 1
                # Run the identical pipeline twice, swapping only the backbone
                # output: reference features vs engine features.
                try:
                    ref_outputs = run_pipeline_with_features(model, cfg, image_path, args.intrinsics, reference)
                    eng_outputs = run_pipeline_with_features(model, cfg, image_path, args.intrinsics, engine_features)
                    sample['downstream'] = {}
                    for branch in ('body', 'hand'):
                        if branch in ref_outputs and branch in eng_outputs:
                            sample['downstream'][branch] = compare_feature_sets(
                                ref_outputs[branch], eng_outputs[branch], prefix='')
                    print('[diag] downstream deltas:')
                    print(json.dumps(sample['downstream'], indent=2), flush=True)
                except Exception as exc:
                    import traceback
                    print(f'[diag] downstream failed: {exc}', flush=True)
                    traceback.print_exc()
                    sample['downstream_error'] = repr(exc)

        results.append(sample)

    summary = summarize(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'engine': str(args.engine), 'results': results,
                                       'summary': summary}, indent=2))
    print('\n[diag] === SUMMARY ===')
    print(json.dumps(summary, indent=2))
    print(f'[diag] report written to {args.output}')


def summarize(results):
    import numpy as np
    ok = [r for r in results if 'feature' in r]
    if not ok:
        return {'samples': 0, 'note': 'no successful samples'}
    def stat(name):
        values = [r['feature'][name] for r in ok]
        return {'mean': float(np.mean(values)), 'min': float(np.min(values)), 'max': float(np.max(values))}
    return {
        'samples': len(ok),
        'failed': len(results) - len(ok),
        'max_abs': stat('max_abs'),
        'relative_l2': stat('relative_l2'),
        'cosine': stat('cosine'),
    }


if __name__ == '__main__':
    main()
