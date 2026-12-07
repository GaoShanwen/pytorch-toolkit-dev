"""ONNX Runtime / TensorRT adapters for the installed SAM 3D Body package."""
from pathlib import Path
import json
import os


def configure_model_environment():
    # These switches are read when the third-party modules are first imported.
    for name in ("USE_TRT_BACKBONE", "USE_COMPILE", "USE_COMPILE_BACKBONE", "DECODER_COMPILE",
                 "INTERM_COMPILE", "MHR_USE_CUDA_GRAPH", "INTERM_TIMING"):
        os.environ[name] = "0"
    os.environ["MOMENTUM_ENABLED"] = "0"  # use the supplied, exportable TorchScript MHR asset
    os.environ["LAYER_DTYPE"] = "fp32"


def load_model(checkpoint, mhr):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3D Body requires CUDA. Check nvidia-smi and the CUDA PyTorch wheel in py310.")
    for path in (checkpoint, mhr):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    from sam_3d_body.build_models import load_sam_3d_body
    return load_sam_3d_body(str(checkpoint), device="cuda", mhr_path=str(mhr))


class GraphRunner:
    def __init__(self, path, backend):
        import torch
        self.backend = backend
        if backend == "onnx":
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("Install onnxruntime-gpu with CUDAExecutionProvider for ONNX inference.")
            # Share PyTorch's CUDA stream and bind device pointers directly;
            # intermediate backbone features must never round-trip through CPU.
            self.session = ort.InferenceSession(str(path), providers=[
                ("CUDAExecutionProvider", {"user_compute_stream": str(torch.cuda.current_stream().cuda_stream)})])
            if "CUDAExecutionProvider" not in self.session.get_providers():
                raise RuntimeError("ONNX Runtime failed to initialize CUDA; check CUDA/cuDNN shared libraries.")
            self.inputs = [x.name for x in self.session.get_inputs()]
            self.outputs = [x.name for x in self.session.get_outputs()]
        else:
            import tensorrt as trt
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
            if self.engine is None:
                raise RuntimeError(f"Cannot deserialize {path}; rebuild on this GPU with the installed TensorRT.")
            self.context = self.engine.create_execution_context()
            names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
            self.outputs = [n for n in names if n not in self.inputs]
            self.dtypes = {n: torch.from_numpy(__import__("numpy").empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(n)))).dtype for n in names}

    def __call__(self, values):
        import torch
        if self.backend == "onnx":
            binding = self.session.io_binding()
            buffers = {}
            for name in self.inputs:
                value = values[name].contiguous()
                if not value.is_cuda:
                    raise ValueError(f"ONNX input {name} must be on CUDA")
                buffers[name] = value
                dtype = torch.empty((), dtype=value.dtype).numpy().dtype
                binding.bind_input(name, "cuda", value.device.index, dtype, tuple(value.shape), value.data_ptr())
            shape_key = tuple((name, tuple(buffers[name].shape)) for name in self.inputs)
            layouts = getattr(self, "_output_layouts", {})
            if shape_key not in layouts:
                # Discover dynamic output metadata once per shape during warmup.
                # The tensors themselves remain allocated on CUDA throughout.
                for name in self.outputs:
                    binding.bind_output(name, "cuda", torch.cuda.current_device())
                self.session.run_with_iobinding(binding)
                binding.synchronize_outputs()
                type_map = {"tensor(float)": torch.float32, "tensor(float16)": torch.float16,
                            "tensor(int64)": torch.int64, "tensor(int32)": torch.int32,
                            "tensor(bool)": torch.bool, "tensor(double)": torch.float64}
                layouts[shape_key] = [(tuple(value.shape()), type_map[value.data_type()])
                                      for value in binding.get_outputs()]
                self._output_layouts = layouts
            result = []
            for name, (shape, dtype) in zip(self.outputs, layouts[shape_key]):
                tensor = torch.empty(shape, dtype=dtype, device="cuda")
                binding.bind_output(name, "cuda", tensor.device.index,
                                    torch.empty((), dtype=dtype).numpy().dtype, shape, tensor.data_ptr())
                result.append(tensor)
            self.session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            return tuple(result)
        # Retain converted inputs until their enqueue completes without blocking
        # the CPU between the backbone and decoder on the same CUDA stream.
        pending = getattr(self, "_pending", [])
        self._pending = [(event, tensors) for event, tensors in pending if not event.query()]
        buffers = {n: values[n].to(device="cuda", dtype=self.dtypes[n]).contiguous() for n in self.inputs}
        with torch.cuda.device(buffers[self.inputs[0]].device):
            for name, tensor in buffers.items():
                if not self.context.set_input_shape(name, tuple(tensor.shape)):
                    raise ValueError(f"Engine profile does not support {name}={tuple(tensor.shape)}")
            for name in self.outputs:
                shape = tuple(self.context.get_tensor_shape(name))
                if any(s < 0 for s in shape):
                    raise RuntimeError(f"Unresolved output shape: {name} {shape}")
                buffers[name] = torch.empty(shape, device="cuda", dtype=self.dtypes[name])
            for name, tensor in buffers.items():
                self.context.set_tensor_address(name, tensor.data_ptr())
            if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            completed = torch.cuda.Event()
            completed.record(torch.cuda.current_stream())
            self._pending.append((completed, buffers))
        return tuple(buffers[n] for n in self.outputs)


def detect_persons(path, backend, image, max_persons=1, confidence=0.15, iou=0.5):
    """Decode the configured COCO person-pose graph without Ultralytics engine metadata."""
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import scale_boxes
    from ultralytics.utils.nms import non_max_suppression
    runner = GraphRunner(path, backend)
    resized = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=image)
    tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1)[None])).cuda().float() / 255
    prediction = runner({runner.inputs[0]: tensor})[0]
    detections = non_max_suppression(prediction, conf_thres=confidence, iou_thres=iou, nc=1, max_det=max_persons)[0]
    if not len(detections):
        return np.empty((0, 4), dtype=np.float32)
    boxes = scale_boxes((640, 640), detections[:, :4], image.shape[:2])
    return boxes.cpu().numpy().astype(np.float32)


def run_pipeline(path, backend, image, boxes, intrinsics, *, runner=None):
    """Run a unified graph using its explicit image/bboxes/intrinsics contract."""
    import numpy as np
    import torch
    runner = runner if runner is not None else GraphRunner(path, backend)
    expected = {"image", "bboxes", "intrinsics"}
    if set(runner.inputs) != expected:
        raise ValueError(f"{path} is not a unified pipeline: expected inputs {sorted(expected)}, got {runner.inputs}. A backbone engine cannot run SAM/MHR.")
    required = {"vertices", "keypoints", "cam_t", "faces"}
    if not required.issubset(runner.outputs):
        raise ValueError(f"Unified pipeline must output {sorted(required)}")
    values = {"image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)[None])).cuda().float() / 255,
              "bboxes": torch.as_tensor(boxes, device="cuda"),
              "intrinsics": torch.as_tensor(intrinsics[None], device="cuda")}
    outputs = dict(zip(runner.outputs, runner(values)))
    arrays = {key: value.cpu().numpy() for key, value in outputs.items()}
    persons = [{"pred_vertices": arrays["vertices"][i], "pred_keypoints_3d": arrays["keypoints"][i],
                "pred_cam_t": arrays["cam_t"][i], "bbox": box} for i, box in enumerate(boxes)]
    return persons, arrays["faces"]


# ---------------------------------------------------------------------------
# Unified ``sam_mhr`` graph
#
# ``tools/deploy/export_sam_mhr.py`` exports the body decoder, the hand decoder
# and the MHR evaluation into a single graph with a fixed batch of three rows
# per branch.  Every branch is fed the same ten tensors:
#
#   {branch}_features      backbone embeddings for the branch crop
#   {branch}_prompts       prompt points, ``[B, P, 3]`` as (x, y, label)
#   {branch}_condition     CLIFF condition vector, ``[B, 3]``
#   {branch}_ray           camera ray condition, ``[B, 2, 512, 512]``
#   {branch}_bbox_center   ``[B, 2]`` centre in original-image pixels
#   {branch}_bbox_scale    ``[B, 2]`` size in original-image pixels
#   {branch}_ori_img_size  ``[B, 2]`` original image (width, height)
#   {branch}_affine_trans  ``[B, 2, 3]`` crop -> full-image warp matrix
#   {branch}_img_size      ``[B, 2]`` model crop size (512, 512)
#   {branch}_cam_int       ``[B, 3, 3]`` camera intrinsics
#
# and returns ``{branch}_tokens`` plus one tensor per entry of the manifest's
# ``output_keys[branch]``.
# ---------------------------------------------------------------------------

#: Geometry fields the graph consumes, in the order the exporter records them.
SAM_MHR_GEOMETRY = ("bbox_center", "bbox_scale", "ori_img_size", "affine_trans", "img_size", "cam_int")

#: Number of prompt points the exported graph was traced with.
SAM_MHR_PROMPT_COUNT = 1

#: Dummy prompt used by the reference initial pass (``label = -2`` == invalid).
SAM_MHR_DUMMY_PROMPT = (0.0, 0.0, -2.0)


def sam_mhr_manifest(path):
    """Load the manifest that describes a unified ``sam_mhr`` artifact."""
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    manifest = json.loads((directory / "manifest.json").read_text())
    entries = [entry for entry in manifest["graphs"] if entry.get("kind") == "sam_mhr"]
    if not entries:
        raise ValueError(f"{directory}/manifest.json does not describe a unified sam_mhr graph")
    if len(entries) > 1:
        raise ValueError(f"{directory}/manifest.json describes {len(entries)} sam_mhr graphs; expected exactly one")
    return entries[0]


class UnifiedSAMMHR:
    """Drive the unified ``sam_mhr`` graph from the reference decoder calls.

    The reference implementation calls ``forward_decoder`` and
    ``forward_decoder_hand`` with the *active* branch of a person batch.  This
    wrapper reproduces that call contract on top of a single graph whose two
    branches are always evaluated together at a fixed batch of three rows per
    branch.

    Two situations cannot be represented by the exported graph and are
    rejected loudly instead of returning a silently wrong pose:

    * a keypoint-refinement call whose prompt count differs from the exported
      one (the graph was traced with a single dummy prompt), and
    * a branch whose active rows do not fit the exported fixed batch (the hand
      branch holds one row per hand crop, so more than one person does not
      fit a batch of three).
    """

    def __init__(self, entry, runner):
        import torch
        self.entry = entry
        self.runner = runner
        self.output_keys = entry["output_keys"]
        self.fixed_batch = int(entry.get("fixed_batch", 3))
        self.inputs = list(entry["inputs"])
        self._results = None

    # -- contract helpers -------------------------------------------------
    def _branch_inputs(self, branch):
        """Return the graph inputs this branch really consumes.

        The manifest records every tensor the reference decoder read, but the
        exporter may constant-fold some of them away (``ori_img_size`` is
        dropped because the camera head uses the intrinsics centre instead).
        Only the tensors the runner declares are fed to the graph.
        """
        prefix = f"{branch}_"
        declared = set(self.runner.inputs)
        names = [name for name in self.inputs
                 if name.startswith(prefix) and name in declared]
        missing = [field for field in ("features", "prompts", "condition", "ray")
                   if prefix + field not in names]
        if missing:
            raise ValueError(f"Unified sam_mhr graph is missing inputs: {missing}")
        unknown = [name for name in self.runner.inputs if name not in self.inputs]
        if unknown:
            raise ValueError(f"Unified sam_mhr graph declares unknown inputs: {sorted(unknown)}")
        return names

    def _geometry(self, model, batch, branch, indices):
        """Gather the per-person geometry the reference decoder would have read."""
        import torch
        prefix = "body" if branch == "body" else "hand"
        flat = model._flatten_person
        values = {}
        for field in ("bbox_center", "bbox_scale", "ori_img_size", "affine_trans", "img_size"):
            values[field] = flat(batch[field])[indices]
        # ``cam_int`` is shared by every person and carries no person axis.
        persons = batch["img"].shape[1]
        values["cam_int"] = flat(batch["cam_int"].unsqueeze(1).expand(-1, persons, -1, -1).contiguous())[indices]
        # The ray condition is already flattened and is indexed directly.
        ray_key = "ray_cond" if prefix == "body" else "ray_cond_hand"
        if ray_key not in batch:
            raise ValueError(f"Reference batch is missing {ray_key}; the reference decoder requires it")
        # The reference already slices rays by body_batch_idx/hand_batch_idx.
        # Reapplying merged-batch indices here indexes past the hand tensor.
        values["ray"] = batch[ray_key]
        return values

    def _pack(self, branch, features, prompts, condition, geometry, count):
        """Pad a branch to the fixed graph batch using a valid repeated row.

        The graph has a fixed batch, so a branch with fewer active rows is
        padded by repeating its last active row.  The repeated row is a real
        crop, so the graph still sees a valid input instead of a zero one.
        """
        import torch
        prefix = f"{branch}_"
        rows = geometry["bbox_center"].shape[0]
        if rows == 0:
            raise ValueError(f"Cannot run the unified sam_mhr graph without an active {branch} branch")
        if rows > count:
            raise ValueError(
                f"The {branch} branch has {rows} rows but the unified sam_mhr graph was "
                f"exported with a fixed batch of {count}. Re-export the graph with "
                f"--batch {rows} or reduce the number of persons.")
        values = {}
        for name in self._branch_inputs(branch):
            field = name[len(prefix):]
            if field == "features":
                if not features.is_cuda:
                    raise ValueError(f"{branch} backbone features must remain on CUDA")
                value = features
            elif field == "prompts":
                value = prompts
            elif field == "condition":
                value = condition
            else:
                value = geometry[field]
            if value.shape[0] == rows and rows < count:
                value = torch.cat([value, value[-1:].expand(count - rows, *value.shape[1:])], 0)
            values[name] = value.contiguous()
        return values

    def _unpack(self, branch, outputs, count):
        """Slice the branch results back to the rows that were actually filled."""
        import torch
        prefix = f"{branch}_"
        result = {}
        for name, value in outputs.items():
            if name == f"{prefix}tokens":
                result["tokens"] = value[:count]
                continue
            if name.startswith(prefix):
                key = name[len(prefix):]
                if key in self.output_keys.get(branch, []):
                    result[key] = value[:count]
        return result

    # -- public API -------------------------------------------------------
    def begin(self, model, batch, body_features, body_prompts, body_condition):
        """Run the unified graph for one reference decoder pair.

        The graph always evaluates the body and the hand branch, so the hand
        branch is built here as well: its features are the hand slice of the
        backbone embeddings, and its geometry comes from the same merged batch.
        """
        import torch
        body_indices = list(model.body_batch_idx)
        hand_indices = list(model.hand_batch_idx)
        branches = {}
        if body_indices:
            branches["body"] = (body_features, body_prompts, body_condition, body_indices)
        if hand_indices:
            hand_features = self._hand_features(model, body_features, body_indices, hand_indices)
            hand_prompts = self._dummy_prompts(len(hand_indices), body_prompts)
            hand_condition = self._hand_condition(model, batch, hand_indices, body_condition, body_indices)
            branches["hand"] = (hand_features, hand_prompts, hand_condition, hand_indices)
        if not branches:
            raise ValueError("The unified sam_mhr graph was called without an active branch")
        results = self.run_graph(model, batch, branches)
        self._results = results

    def result(self, branch):
        """Return the cached result of a branch evaluated by :meth:`begin`."""
        results = getattr(self, "_results", None)
        if not results or branch not in results:
            raise ValueError(f"The unified sam_mhr graph has no cached {branch} result")
        return results[branch]

    def _dummy_prompts(self, rows, body_prompts):
        """Build the dummy prompt the reference uses for the initial pass."""
        import torch
        prompts = torch.zeros((rows, SAM_MHR_PROMPT_COUNT, 3), dtype=body_prompts.dtype,
                              device=body_prompts.device)
        prompts[:, :, -1] = SAM_MHR_DUMMY_PROMPT[2]
        return prompts

    def _hand_features(self, model, body_features, body_indices, hand_indices):
        """Recover the hand slice of the backbone embeddings.

        The reference hands each decoder only its own slice of the backbone
        output, so the full tensor is rebuilt from the model state that
        ``forward_pose_branch`` recorded.
        """
        import torch
        embeddings = getattr(model, "_sam_mhr_full_embeddings", None)
        if embeddings is None:
            raise ValueError(
                "The unified sam_mhr graph could not recover the hand backbone embeddings. "
                "The reference batch must contain both the body and the hand crops.")
        return embeddings[hand_indices]

    def _hand_condition(self, model, batch, hand_indices, body_condition, body_indices):
        """Compute the hand branch condition the reference would have used."""
        import torch
        flat = model._flatten_person
        persons = batch["img"].shape[1]
        cx, cy = torch.chunk(flat(batch["bbox_center"]), chunks=2, dim=-1)
        img_w, img_h = torch.chunk(flat(batch["ori_img_size"]), chunks=2, dim=-1)
        scale = flat(batch["bbox_scale"])[:, [0]]
        cam = flat(batch["cam_int"].unsqueeze(1).expand(-1, persons, -1, -1).contiguous())
        focal = cam[:, 0, 0]
        use_intrin_center = model.cfg.MODEL.DECODER.get("USE_INTRIN_CENTER", False)
        if not use_intrin_center:
            condition = torch.cat([cx - img_w / 2.0, cy - img_h / 2.0, scale], dim=-1)
        else:
            principal = cam[:, [0, 1], [2, 2]]
            condition = torch.cat([cx - principal[:, [0]], cy - principal[:, [1]], scale], dim=-1)
        condition[:, :2] = condition[:, :2] / focal.unsqueeze(-1)
        condition[:, 2] = condition[:, 2] / focal
        return condition[hand_indices].type(batch["img"].dtype)

    def run_graph(self, model, batch, branches):
        """Evaluate the unified graph once and return both branches' results.

        ``branches`` maps ``"body"`` / ``"hand"`` to a
        ``(features, prompts, condition, indices)`` tuple.  The exported graph
        always evaluates both branches, so a branch that the reference did not
        activate is filled with the other branch's last active row.
        """
        import torch
        values = {}
        counts = {}
        for branch, (features, prompts, condition, indices) in branches.items():
            geometry = self._geometry(model, batch, branch, indices)
            rows = geometry["bbox_center"].shape[0]
            if rows == 0:
                raise ValueError(f"Cannot run the unified sam_mhr graph without an active {branch} branch")
            counts[branch] = rows
            self._check_prompts(branch, prompts, rows)
            values.update(self._pack(branch, features, prompts, condition, geometry, self.fixed_batch))
        # A branch the reference did not activate still needs a valid row; use
        # the other branch's last active row so the graph never sees padding
        # zeros that would distort its normalisation.
        for branch in ("body", "hand"):
            if branch in branches:
                continue
            other = "hand" if branch == "body" else "body"
            for name in self._branch_inputs(branch):
                field = name[len(f"{branch}_"):]
                source = f"{other}_{field}"
                if source not in values:
                    raise ValueError(f"Cannot fill the inactive {branch} branch from {source}")
                value = values[source][-1:]
                values[name] = value.expand(self.fixed_batch, *value.shape[1:]).contiguous()
        outputs = dict(zip(self.runner.outputs, self.runner(values)))
        results = {}
        for branch in branches:
            result = self._unpack(branch, outputs, counts[branch])
            missing = [key for key in self.output_keys[branch] if key not in result]
            if missing:
                raise ValueError(f"Unified sam_mhr graph did not return {missing} for the {branch} branch")
            results[branch] = result
        return results

    def _check_prompts(self, branch, prompts, count):
        """Reject prompt counts the exported graph was not traced with."""
        import torch
        if prompts is None:
            raise ValueError(f"The {branch} decoder requires keypoint prompts")
        if prompts.dim() != 3 or prompts.shape[-1] != 3:
            raise ValueError(f"The {branch} prompts must be [B, P, 3]; got {tuple(prompts.shape)}")
        if prompts.shape[0] != count:
            raise ValueError(f"The {branch} prompts have {prompts.shape[0]} rows but {count} persons are active")
        if prompts.shape[1] != SAM_MHR_PROMPT_COUNT:
            raise ValueError(
                f"The unified sam_mhr graph was exported with {SAM_MHR_PROMPT_COUNT} prompt point(s) "
                f"per person, but the {branch} decoder was called with {prompts.shape[1]}. "
                "Keypoint refinement with a different prompt count is not supported by this graph; "
                "re-export the graph with the refinement prompt count, or set SKIP_KEYPOINT_PROMPT=1 "
                "to use the initial estimate only.")
        return prompts


def attach_sam_mhr(model, directory, backend, batch=None):
    """Replace the body and hand decoders with the unified ``sam_mhr`` graph.

    The exported graph evaluates the body decoder, the hand decoder and the MHR
    evaluation of both decoder heads in one pass, so both reference entry
    points are redirected to the same wrapper.  The reference algorithm is
    preserved: the reference still builds the batches, still performs the
    keypoint-refinement bookkeeping and still evaluates MHR for the IK
    post-process.

    The graph is invoked once per reference decoder *pair*.  The body decoder
    is always called before the hand decoder, so the body hook runs the graph
    with both branches and caches the hand result; the hand hook then returns
    the cached hand branch.

    Note that this is *not* a fully engine-only pipeline: the IK post-process
    calls ``head_pose.mhr_forward`` directly, and that call still runs the
    TorchScript MHR asset.  The unified graph covers the MHR evaluation inside
    the decoder heads only.
    """
    import types
    import torch
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    entries = [entry for entry in manifest["graphs"] if entry.get("kind") == "sam_mhr"]
    if not entries:
        raise ValueError(f"{directory}/manifest.json does not describe a unified sam_mhr graph")
    entry = entries[0]
    suffix = ".onnx" if backend == "onnx" else ".engine"
    graph = directory / (entry["name"] + suffix)
    if not graph.is_file():
        raise FileNotFoundError(f"Unified sam_mhr graph is missing: {graph}")
    runner = GraphRunner(graph, backend)
    if backend == "trt" and batch is not None:
        low, opt, high = runner.engine.get_tensor_profile_shape(runner.inputs[0], 0)
        if low[0] != batch or high[0] != batch:
            raise ValueError(f"sam_mhr batch profile {low[0]}..{high[0]} differs from configured {batch}; rebuild with --batch {batch}")
    unified = UnifiedSAMMHR(entry, runner)
    model._unified_sam_mhr = unified

    # The reference hands each decoder only its own slice of the backbone
    # output, but the unified graph needs both branches.  The backbone output
    # is therefore recorded; the hook fires before the decoders run.
    def backbone_hook(module, args, output):
        embeddings = output[-1] if isinstance(output, tuple) else output
        model._sam_mhr_full_embeddings = embeddings
        unified._results = None
    model._sam_mhr_backbone_hook = backbone_hook
    model.backbone.register_forward_hook(backbone_hook)

    def make_hook(branch):
        def hook(self, image_embeddings, *pos, **kw):
            keypoints = kw.get("keypoints")
            condition = kw.get("condition_info")
            batch = kw.get("batch")
            if batch is None:
                raise ValueError(f"The {branch} decoder call did not provide a batch")
            if branch == "body":
                # The graph evaluates both branches, so collect the hand data
                # now and run the graph once.
                unified.begin(self, batch, image_embeddings, keypoints, condition)
                result = unified.result("body")
            else:
                # The reference may execute body and hand as separate forward
                # steps.  In that path the body hook has no real hand rows,
                # so run the hand branch when its result is not cached.
                cached = getattr(unified, "_results", None)
                if not cached or "hand" not in cached:
                    hand_indices = list(getattr(self, "hand_batch_idx", []))
                    if not hand_indices:
                        raise ValueError("The hand decoder was called without hand batch indices")
                    unified._results = unified.run_graph(
                        self, batch, {"hand": (image_embeddings, keypoints, condition, hand_indices)})
                result = unified.result("hand")
            pose = {key: value for key, value in result.items() if key != "tokens"}
            return result["tokens"], pose
        return hook

    model.forward_decoder = types.MethodType(make_hook("body"), model)
    model.forward_decoder_hand = types.MethodType(make_hook("hand"), model)
    return unified


def attach_artifacts(model, directory, backend, batch=None):
    import torch.nn as nn
    directory = Path(directory)
    explicit_graph = directory if directory.is_file() else None
    if explicit_graph is not None:
        directory = explicit_graph.parent
        manifest = {"graphs": [{"name": explicit_graph.stem, "kind": "dinov3", "target": "backbone"}]}
    else:
        manifest = json.loads((directory / "manifest.json").read_text())

    class Adapter(nn.Module):
        def __init__(self, entry):
            super().__init__()
            self.entry = entry
            suffix = ".onnx" if backend == "onnx" else ".engine"
            self.runner = GraphRunner(directory / (entry["name"] + suffix), backend)
            if backend == "trt" and batch is not None and explicit_graph is None:
                first = self.runner.inputs[0]
                low, opt, high = self.runner.engine.get_tensor_profile_shape(first, 0)
                if low[0] != batch or high[0] != batch:
                    raise ValueError(f"{entry['name']} batch profile {low[0]}..{high[0]} differs from configured {batch}; rebuild with --batch {batch}")

        def forward(self, *args, **kwargs):
            kind = self.entry["kind"]
            if kind == "dinov3":
                if kwargs.get("extra_embed") is not None:
                    raise ValueError("DINOv3 extra_embed is unsupported")
                if tuple(args[0].shape[-2:]) != (512, 512):
                    raise ValueError("DINOv3 expects upstream TopdownAffine 512x512 crops; keep original RGB/depth/intrinsics before cropping")
                return self.run_fixed({self.runner.inputs[0]: args[0].float()})[0]
            if kind == "mhr":
                if len(args) > 3 and bool(args[3]) != self.entry["correctives"]:
                    raise ValueError("MHR correctives setting differs from the exported artifact")
                return self.run_fixed(dict(zip(self.entry["inputs"], args[:3])))
            names = ["x", "context", "x_pe", "context_pe", "x_mask"]
            values = dict(zip(names, args))
            values.update(kwargs)
            for name in self.entry["inputs"]:
                if values.get(name) is None:
                    raise ValueError(f"SAM layer requires {name}; re-export using the same inference configuration")
            for name in names:
                if name not in self.entry["inputs"] and values.get(name) is not None:
                    raise ValueError(f"SAM layer {name} was absent during export")
            return self.run_fixed({name: values[name] for name in self.entry["inputs"]})

        def run_fixed(self, values):
            import torch
            if backend != "trt":
                return self.runner(values)
            primary = next(iter(values))
            count = values[primary].shape[0]
            bounds = {name: self.runner.engine.get_tensor_profile_shape(name, 0)[1][0]
                      for name in values}
            limit = bounds[primary]
            outputs = []
            for start in range(0, count, limit):
                size = min(limit, count - start)
                chunk = {}
                for name, value in values.items():
                    target = bounds[name]
                    if value.shape[0] == 1 and target == 1:
                        chunk[name] = value
                        continue
                    value = value[start:start+size] if value.shape[0] == count else value.expand(count, *value.shape[1:])[start:start+size]
                    if value.shape[0] < target:
                        value = torch.cat([value, value[-1:].expand(target-value.shape[0], *value.shape[1:])], 0)
                    chunk[name] = value
                outputs.append(tuple(value[:size] for value in self.runner(chunk)))
            if len(outputs) == 1:
                return outputs[0]
            return tuple(torch.cat(items, 0) for items in zip(*outputs))

    for entry in manifest["graphs"]:
        if entry["kind"] == "mhr":
            getattr(model, entry["target"].split(".")[0]).apply_correctives = entry["correctives"]
        parent = model
        parts = entry["target"].split(".")
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        if parts[-1].isdigit():
            parent[int(parts[-1])] = Adapter(entry)
        else:
            setattr(parent, parts[-1], Adapter(entry))
    if any(e["kind"] == "dinov3" for e in manifest["graphs"]):
        model.backbone_dtype = __import__("torch").float32
    # The unified sam_mhr wrapper needs the full backbone output; re-register
    # its hook in case the backbone module was just replaced.
    backbone_hook = getattr(model, "_sam_mhr_backbone_hook", None)
    if backbone_hook is not None:
        model.backbone.register_forward_hook(backbone_hook)
