#!/usr/bin/env python3
"""Build calibrated mixed INT8/FP16 TensorRT 10 engines from existing ONNX.

Uses TensorRT 10 entropy calibration (legacy API); not supported by TensorRT 11.
Calibration caches are specific to model, preprocessing and selected data.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--kind', choices=('yolo', 'dinov3'), required=True)
    p.add_argument('--data', type=Path, required=True, help='Image manifest for YOLO; captured tensor manifest for DINOv3')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workspace-gb', type=float, default=4)
    p.add_argument('--max-samples', type=int, default=500)
    p.add_argument('--precision', choices=('int8', 'fp16'), default='int8')
    p.add_argument('--explicit-qdq', action='store_true', help='Explicit ModelOpt INT8 Q/DQ for DINOv3 linear layers')
    p.add_argument('--exclude-node', action='append', default=[], help='Regex of MatMul names to retain in floating point; repeatable')
    p.add_argument('--batch', type=int, default=3, help='Fixed DINOv3 inference/calibration batch; YOLO keeps exported batch')
    args = p.parse_args()
    if args.batch < 1 or args.max_samples < 1:
        p.error('--batch and --max-samples must be positive')
    if args.explicit_qdq and (args.kind != 'dinov3' or args.precision != 'int8'):
        p.error('--explicit-qdq requires --kind dinov3 --precision int8')
    if args.output.exists() and any(args.output.glob('*.engine')):
        p.error('Output already contains an engine; use a new directory')
    import cv2
    import numpy as np
    import tensorrt as trt
    import torch
    from ultralytics.data.augment import LetterBox
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.model
    if args.explicit_qdq:
        import onnx
        import os
        import subprocess
        # ModelOpt checks LD_LIBRARY_PATH before enabling CUDA calibration.
        # cuDNN is supplied by the existing PyTorch NVIDIA wheel in this env.
        cudnn_dir = Path(torch.__file__).resolve().parent.parent / 'nvidia/cudnn/lib'
        if cudnn_dir.is_dir() and str(cudnn_dir) not in os.environ.get('LD_LIBRARY_PATH', '').split(':'):
            env = os.environ.copy()
            env['LD_LIBRARY_PATH'] = str(cudnn_dir) + ':' + env.get('LD_LIBRARY_PATH', '')
            subprocess.run([sys.executable, *sys.argv], env=env, check=True)
            return
        from modelopt.onnx.quantization import quantize
        from onnxruntime.quantization import CalibrationDataReader

        records = json.loads(args.data.read_text())
        records = [row for row in records if row['graph'] == 'backbone']
        sources = list(dict.fromkeys(row['source'] for row in records))[:args.max_samples]
        selected = set(sources)
        records = [row for row in records if row['source'] in selected]
        if not records:
            raise ValueError('Empty DINOv3 calibration manifest')
        graph = onnx.load(str(args.model), load_external_data=False)
        input_name = graph.graph.input[0].name
        weights = {value.name for value in graph.graph.initializer}
        # Quantize learned projections; retain attention QK/AV, softmax,
        # normalization and RoPE in floating point for numerical stability.
        import re
        nodes = [node.name for node in graph.graph.node
                 if node.op_type == 'MatMul' and node.input[1] in weights
                 and not any(re.search(pattern, node.name) for pattern in args.exclude_node)]
        if not nodes:
            raise ValueError('No constant-weight MatMul nodes found')

        class TensorReader(CalibrationDataReader):
            def __init__(self):
                self.rewind()

            def rewind(self):
                self.iterator = self.batches()

            def batches(self):
                pending = []
                for row in records:
                    with np.load(args.data.parent / row['file']) as data:
                        for sample in data['input']:
                            pending.append(sample[None].copy())
                            if len(pending) == args.batch:
                                yield {input_name: np.concatenate(pending).astype(np.float32)}
                                pending = []
                if pending:
                    pending.extend([pending[-1]] * (args.batch - len(pending)))
                    yield {input_name: np.concatenate(pending).astype(np.float32)}

            def get_next(self):
                return next(self.iterator, None)

            def get_first(self):
                return next(self.batches())

        model_path = args.output / 'backbone_qdq.onnx'
        print(f'Explicit INT8: {len(nodes)} weight MatMul nodes, {len(sources)} calibration images', flush=True)
        quantize(str(args.model.resolve()), quantize_mode='int8',
                 calibration_data_reader=TensorReader(), calibration_method='max',
                 calibration_eps=['cuda:0'], nodes_to_quantize=nodes,
                 op_types_to_quantize=['MatMul'], disable_mha_qdq=True,
                 use_external_data_format=True, output_path=str(model_path.resolve()),
                 # Keep ONNX control-flow types intact; TensorRT's FP16 flag
                 # selects floating-point tactics after parsing the Q/DQ graph.
                 high_precision_dtype='fp32',
                 override_shapes=f'{input_name}:{args.batch}x3x512x512')
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model_path.resolve())):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs != 1:
        raise ValueError('This entry point expects one image input')
    inp = network.get_input(0)
    shape = list(inp.shape)
    if args.kind == 'dinov3':
        shape = [args.batch, 3, 512, 512]
    else:
        shape = [1 if value < 0 else value for value in shape]
        if len(shape) != 4 or min(shape[2:]) <= 1:
            raise ValueError('YOLO requires fixed exported spatial dimensions')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1 << 30)))
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, shape, shape, shape)
    config.add_optimization_profile(profile)
    calibration_profile = builder.create_optimization_profile()
    calibration_profile.set_shape(inp.name, shape, shape, shape)
    config.set_calibration_profile(calibration_profile)
    records = json.loads(args.data.read_text())
    if args.kind == 'dinov3':
        records = [row for row in records if row['graph'] == 'backbone']
    if args.kind == 'dinov3':
        sources = list(dict.fromkeys(row['source'] for row in records))[:args.max_samples]
        records = [row for row in records if row['source'] in set(sources)]
    else:
        records = records[:args.max_samples]
    if not records:
        raise ValueError('Empty calibration manifest')
    stats = {'batches': 0, 'tensors': 0}
    if args.explicit_qdq:
        stats = {'sources': len(sources), 'records': len(records),
                 'tensors': sum(int(np.load(args.data.parent / row['file'])['input'].shape[0])
                                for row in records)}

    class Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.buffer = torch.empty(shape, dtype=torch.float32, device='cuda')
            self.iterator = self.batches()

        def batches(self):
            pending = []
            for sample in self.samples():
                pending.append(sample)
                if len(pending) == shape[0]:
                    yield np.concatenate(pending, axis=0)
                    pending = []
            if pending:
                # Pad only the final incomplete calibration batch.
                pending.extend([pending[-1]] * (shape[0] - len(pending)))
                yield np.concatenate(pending, axis=0)

        def samples(self):
            for row in records:
                if args.kind == 'dinov3':
                    with np.load(args.data.parent / row['file']) as data:
                        array = data['input']
                        for i in range(array.shape[0]):
                            yield np.ascontiguousarray(array[i:i+1], dtype=np.float32)
                else:
                    image = cv2.imread(row['path'])
                    if image is None:
                        raise ValueError(row['path'])
                    image = LetterBox(new_shape=tuple(shape[2:]), auto=False, stride=32)(image=image)
                    yield np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255

        def get_batch_size(self):
            return shape[0]

        def get_batch(self, names):
            try:
                sample = next(self.iterator)
            except StopIteration:
                return None
            self.buffer.copy_(torch.from_numpy(sample))
            torch.cuda.synchronize()
            stats['batches'] += 1
            stats['tensors'] += sample.shape[0]
            if stats['batches'] % 100 == 0:
                print(f"Calibrated {stats['batches']} batches", flush=True)
            return [self.buffer.data_ptr()]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            (args.output / 'calibration.cache').write_bytes(cache)

    calibrator = None
    if args.precision == 'int8' and not args.explicit_qdq:
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = Calibrator()
        config.int8_calibrator = calibrator
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    print(f'Building {args.kind} {args.precision}, input={inp.name} {shape}', flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError('TensorRT engine build failed')
    name = 'backbone' if args.kind == 'dinov3' else 'yolo26m-pose'
    engine_path = args.output / f'{name}.engine'
    engine_path.write_bytes(bytes(serialized))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    inspector = engine.create_engine_inspector()
    layer_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (args.output / 'layers.json').write_text(layer_info)
    from collections import Counter
    layers = json.loads(layer_info).get('Layers', [])
    output_formats = Counter(tensor.get('Format/Datatype', 'unknown')
                             for layer in layers for tensor in layer.get('Outputs', [])
                             if isinstance(tensor, dict))
    gemm_layers = [layer for layer in layers if 'gemm' in layer.get('LayerType', '').lower()]
    int8_gemm_layers = [layer for layer in gemm_layers if 'Int8' in json.dumps(layer)]
    if args.precision == 'int8' and gemm_layers and not int8_gemm_layers:
        print('WARNING: INT8 was requested but no GEMM layer uses INT8; '
              'Transformer compute remains floating point. Inspect layers.json before claiming INT8 speedup.', flush=True)
    report = {'model': str(args.model.resolve()), 'data': str(args.data.resolve()),
              'precision': args.precision + ('_qdq_fp16' if args.explicit_qdq else '_mixed_fp16'),
              'explicit_qdq': args.explicit_qdq, 'excluded_nodes': args.exclude_node,
              'built_onnx': str(model_path.resolve()),
              'tensorrt': trt.__version__,
              'engine_bytes': engine_path.stat().st_size, 'calibration': stats,
              'input_name': inp.name, 'input_shape': shape,
              'actual_output_formats': dict(output_formats),
              'gemm_layers': len(gemm_layers), 'int8_gemm_layers': len(int8_gemm_layers)}
    (args.output / 'build.json').write_text(json.dumps(report, indent=2))
    if args.kind == 'dinov3':
        (args.output / 'manifest.json').write_text(json.dumps({'version': 1, 'precision': report['precision'],
            'graphs': [{'name': 'backbone', 'target': 'backbone', 'kind': 'dinov3', 'inputs': [inp.name],
                        'shapes': {inp.name: shape}, 'max_batch': shape[0], 'fixed_batch': shape[0], 'correctives': True}]}, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
