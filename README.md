# PyTorch Toolkit — SAM 3D Body

- 支持 DINOv3、SAM 身体/手部解码层、MHR 的 ONNX / TensorRT 转换，默认仅转换 DINOv3 backbone。
- 支持 RGB 图片 + 对齐深度图离线 3D 人体推理，后端可选 `torch`、`onnx`、`trt`，无需 MoGe / YOLO。
- 推理与转换位于 `tools/project/`，可视化复用 `local_lib/utils/`。

环境使用 **Python 3.10 + CUDA**。安装及权重软链接说明见 [docs/INSTALL.md](docs/INSTALL.md)，依赖见 [docs/requirements.txt](docs/requirements.txt)。默认权重目录为 `weights/sam-3d-body-dinov3/`。

需要的原始权重：

```text
weights/sam-3d-body-dinov3
  model.ckpt
  model_config.yaml
  assets/mhr_model.pt
```

## 转换

```bash
python tools/deploy/export_sam_mhr.py --output weights/quantized/sam_mhr_fp16 --batch 3
python tools/deploy/quantize_int8.py --kind dinov3 --model output/dinov3_export/backbone.onnx --data dataset/int8_mixed_daily2/backbone_inputs/manifest.json --output weights/quantized/dinov3_int8_daily2 --batch 3
python tools/deploy/quantize_int8.py --kind yolo --model weights/yolo26m-pose.onnx --data dataset/int8_mixed_daily2/calibration/manifest.json --output weights/quantized/yolo26_int8_daily2
```

以上使用已准备的 ONNX 和 daily2 标定集；重新量化时 `--output` 须使用新目录。TensorRT 在目标 GPU 构建；统一 `sam_mhr` 尚待 TRT 精度验收。

DINOv3 上述隐式 INT8 实际仅量化 patch embedding，Transformer 仍为 FP16。显式量化投影层可追加 `--explicit-qdq`，用 `--exclude-node`（正则、可重复）保留敏感层；当前 Q/DQ 试验仍有精度损失，未替换默认模型。

## 图片推理

在项目根目录执行；内参、模型路径和深度单位读取 `tools/project/config.yaml`，深度图须与 RGB 对齐。默认组合为 DINOv3 INT8 + SAM/MHR FP16 + YOLO INT8（SAM/MHR 精度尚待验收）。

```bash
python tools/project/infer.py --image 20261024172807_image.png --depth 20261024172807_depth.png --output output/20261024172807
```

默认初始化预热 3 次、正式测量 10 次（`--warmup 3 --repeat 10`），打印 YOLO、3D 和两者合计的中位数/均值/P95；加载、预热及渲染另计，不包含在推理性能中。

已验证的原始 FP16 backbone 基线（SAM/MHR 保持 PyTorch）：在上述命令追加 `--dinov3 weights/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16.engine --no-sam-mhr`。

输出 `result.json`、`person_*.npz` 和 `overlay.jpg`；坐标为 RGB 相机系、单位米，深度校准状态见 JSON。

原仿真入口 `tools/sim.py` 使用独立的 Python 3.12 / Isaac Lab 环境，安装见 [docs/INSTALL.md](docs/INSTALL.md)。

[Apache-2.0](LICENSE)；第三方代码和权重遵循各自许可证。
