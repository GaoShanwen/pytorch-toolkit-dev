"""Capture real model inputs, export component graphs, and build TensorRT engines."""
import json
from pathlib import Path


def export_components(model, cfg, image, boxes, intrinsics, output, components, max_batch, correctives):
    import torch
    import torch.nn as nn
    import onnx
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    captures = {}
    handles = []
    targets = []
    if "dinov3" in components:
        targets.append(("backbone", "dinov3", model.backbone))
    if "sam" in components:
        for branch in ("decoder", "decoder_hand"):
            targets.extend((f"{branch}.layers.{i}", "sam", layer) for i, layer in enumerate(getattr(model, branch).layers))
    if "mhr" in components:
        # Both heads share the same MHR asset but are kept as explicit targets.
        targets.extend((f"{head}.mhr", "mhr", getattr(model, head).mhr) for head in ("head_pose", "head_pose_hand"))
    for head in (model.head_pose, model.head_pose_hand):
        head.apply_correctives = correctives

    def capture(name, kind):
        def hook(module, args, kwargs):
            if name not in captures:
                if kind == "sam":
                    names = ("x", "context", "x_pe", "context_pe", "x_mask")
                    values = dict(zip(names, args))
                    values.update(kwargs)
                    captures[name] = {n: values[n].detach().clone() for n in names if isinstance(values.get(n), torch.Tensor)}
                elif kind == "mhr":
                    captures[name] = {n: x.detach().clone() for n, x in zip(("shape_params", "model_params", "expr_params"), args[:3])}
                else:
                    captures[name] = {"input": args[0].detach().float().clone()}
        return hook

    # TorchScript modules do not support hooks; capture MHR arguments at the
    # Python call boundary with a transparent module during the reference run.
    class Recorder(nn.Module):
        def __init__(self, module, name):
            super().__init__()
            self.module, self.name = module, name

        def forward(self, *args):
            capture(self.name, "mhr")(self.module, args, {})
            return self.module(*args)

    originals = {}
    try:
        for target, kind, module in targets:
            if kind == "mhr":
                parent = getattr(model, target.split(".")[0])
                originals[target] = module
                parent.mhr = Recorder(module, target)
            else:
                handles.append(module.register_forward_pre_hook(capture(target, kind), with_kwargs=True))
        estimator = SAM3DBodyEstimator(model, cfg)
        estimator.process_one_image(image, bboxes=boxes, cam_int=torch.from_numpy(intrinsics).unsqueeze(0), inference_type="full")
    finally:
        for handle in handles:
            handle.remove()
        for target, module in originals.items():
            getattr(model, target.split(".")[0]).mhr = module

    class Wrapper(nn.Module):
        def __init__(self, module, kind, names):
            super().__init__()
            self.module, self.kind, self.names = module, kind, names

        def forward(self, *args):
            if self.kind == "dinov3":
                return self.module.encoder.get_intermediate_layers(args[0], n=1, reshape=True, norm=True)[-1]
            if self.kind == "mhr":
                return self.module(*args, correctives)
            return self.module(**dict(zip(self.names, args)))

    graphs = []
    # Publish the manifest only after every requested graph has passed checking.
    for target, kind, module in targets:
        if target not in captures:
            raise RuntimeError(f"Reference inference did not execute {target}; use a valid person image and full inference.")
        values = captures[target]
        names = list(values)
        args = tuple(values.values())
        if kind == "mhr":
            from .mhr_exportable import ExportableMHR
            reference = module.cpu()
            wrapper = ExportableMHR(reference, correctives).eval()
            cpu_args = tuple(x.cpu() for x in args)
            with torch.no_grad():
                expected = reference(*cpu_args, correctives)
                actual = wrapper(*cpu_args)
                for ref, result in zip(expected, actual):
                    torch.testing.assert_close(result, ref, rtol=2e-4, atol=2e-3)
            wrapper = wrapper.cuda()
        else:
            wrapper = Wrapper(module, kind, names).eval().float().cuda()
        if kind != "mhr":
            args = tuple(x.float() if x.is_floating_point() else x for x in args)
        name = target.replace(".", "_")
        path = output / f"{name}.onnx"
        out_names = ["output"] if kind == "dinov3" else (["vertices", "skeleton"] if kind == "mhr" else ["tokens", "image"])
        axes = {n: {0: "batch"} for n in names + out_names}
        if kind == "sam":
            for n in names:
                # Hand positional encodings can broadcast from batch 1 to 2N.
                axes[n][0] = f"{n}_batch"
                axes[n][1] = "image_tokens" if n.startswith("context") else "pose_tokens"
            axes["tokens"][1] = "pose_tokens"
            axes["image"][1] = "image_tokens"
        with torch.no_grad():
            torch.onnx.export(wrapper, args, str(path), input_names=names, output_names=out_names,
                              dynamic_axes=axes, opset_version=17, dynamo=False, do_constant_folding=(kind != "mhr"))
        # Path-based checker supports models with >2 GiB external tensor data.
        onnx.checker.check_model(str(path))
        entry = {"name": name, "target": target, "kind": kind, "inputs": names,
                 "shapes": {n: list(x.shape) for n, x in zip(names, args)}, "max_batch": max_batch,
                 "correctives": correctives}
        graphs.append(entry)
        print(f"Exported {path}", flush=True)
    (output / "manifest.json").write_text(json.dumps({"version": 1, "graphs": graphs}, indent=2))
    return graphs


def build_engines(directory, precision="fp16", workspace_gb=4, batch=3):
    import tensorrt as trt
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    logger = trt.Logger(trt.Logger.WARNING)
    for entry in manifest["graphs"]:
        builder = trt.Builder(logger)
        flags = 0
        explicit = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
        if explicit is not None:
            flags = 1 << int(explicit)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, logger)
        path = directory / (entry["name"] + ".onnx")
        if not parser.parse_from_file(str(path)):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
        if precision == "fp16":
            flag = getattr(trt.BuilderFlag, "FP16", None)
            if flag is None:
                raise RuntimeError("This TensorRT version requires an explicitly FP16 ONNX graph; use --precision fp32 or TensorRT 10.")
            config.set_flag(flag)
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            shape = entry["shapes"][inp.name]
            minimum, optimum, maximum = list(shape), list(shape), list(shape)
            # Positional encodings may broadcast across the fixed data batch.
            fixed = 1 if entry["kind"] == "sam" and inp.name in ("x_pe", "context_pe") and shape[0] == 1 else batch
            minimum[0] = optimum[0] = maximum[0] = fixed
            if entry["kind"] == "sam" and len(shape) >= 2:
                # Dummy prompts and hand crops can change sequence lengths.
                minimum[1] = 1
                maximum[1] = max(shape[1], 4096 if inp.name.startswith("context") else 256)
            if profile.set_shape(inp.name, minimum, optimum, maximum) is False:
                raise RuntimeError(f"Invalid optimization profile for {inp.name}")
        config.add_optimization_profile(profile)
        entry["fixed_batch"] = batch
        print(f"Building {entry['name']} ({precision}, batch={batch})", flush=True)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT build failed: {path}")
        (directory / (entry["name"] + ".engine")).write_bytes(bytes(serialized))
    manifest["tensorrt_version"] = trt.__version__
    manifest["precision"] = precision
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
