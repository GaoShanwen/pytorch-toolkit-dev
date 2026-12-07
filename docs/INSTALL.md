# 环境安装

## SAM 3D Body 导出和图片推理（Python 3.10）

此流程独立于下文 Isaac Lab 环境，推理与转换代码位于 `tools/project/`，通用可视化位于 `local_lib/utils/visualize.py`，无需安装本工程为 Python 包。以下命令在本工程根目录执行。

```bash
conda create -n py310 python=3.10 -y  # 已有环境跳过
conda activate py310
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r docs/requirements.txt

# 使用 Fast-SAM-3D-Body 原始 Python 模块；它没有 pip 安装元数据。
# 将源码加入 Python 模块搜索路径，不运行安装脚本、不生成 wheel。
export PYTHONPATH="$HOME/workspace/Fast-SAM-3D-Body${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sam_3d_body; print(sam_3d_body.__file__)'
```

`PYTHONPATH` 需要在每个新终端设置，或写入该 Conda 环境的激活配置。应输出 `Fast-SAM-3D-Body/sam_3d_body/__init__.py`，避免误用环境中另一份同名包。无需安装 MoGe、YOLO、SAM2/SAM3 分割包、Detectron2、ROS 或相机 SDK。`docs/requirements.txt` 覆盖本工具的导出和推理依赖，CUDA wheel 需先按上述命令安装。

权重使用软链接：

```bash
# 仓库已提供同级 Fast-SAM-3D-Body 的相对软链接；缺失时创建：
ln -s ../../Fast-SAM-3D-Body/checkpoints/sam-3d-body-dinov3 weights/sam-3d-body-dinov3
# 若源仓库在其它位置，调整此软链接目标。
readlink -f weights/sam-3d-body-dinov3
```

该链接提供 `model.ckpt`、`model_config.yaml` 和 `assets/mhr_model.pt`，默认入口只导出 DINOv3 backbone，不加载 MoGe 或 YOLO。完整图片 3D 推理仍需要 SAM checkpoint 和 MHR 资产；DINOv3 backbone 单独输出特征图，不能直接输出人体网格。DINOv3 模型结构由上游 `torch.hub` 从 `~/.cache/torch/hub/facebookresearch_dinov3_main` 加载，首次无缓存需要访问 `facebookresearch/dinov3`。

```bash
nvidia-smi
python -c 'import torch, onnxruntime, tensorrt; print(torch.__version__, torch.cuda.is_available()); print(onnxruntime.get_available_providers(), tensorrt.__version__)'
python tools/project/convert.py --help
python tools/project/infer.py --help
python -m unittest discover -s tools/project/tests -v
```

GPU 必须可用，ONNX Runtime 必须包含 `CUDAExecutionProvider`。避免混装 `onnxruntime` 和 `onnxruntime-gpu`。已有环境中的 MoGe、CuPy 14、OpenCV headless 5 等可能要求 NumPy 2，与这里 NumPy 1.26 的依赖基准冲突，建议使用独立环境。实际转换和推理命令见 [README](../README.md)。

## Isaac Lab 仿真（Python 3.12）

适用于 Linux；以下命令在本工程根目录执行。依赖以本地 IsaacLab `release/3.0.0` 的 `pyproject.toml` / `uv.lock` 为准。

## 1. 前提

- Ubuntu 22.04+，Python 3.12（uv 自动管理）。
- 可用的 NVIDIA RTX GPU / 驱动；本地 IsaacLab 的 CUDA 13 栈要求 Linux 驱动至少 `580.65.06`。
- Isaac Sim 6.2：GLIBC 2.35+，建议至少 32 GB 内存、16 GB 显存；图形窗口需桌面显示环境。

```bash
nvidia-smi
# 未安装 uv 时执行
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. 安装 IsaacLab

```bash
export ISAACLAB_PATH="$HOME/workspace/IsaacLab"
# 目录不存在时执行
git clone --branch release/3.0.0 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_PATH"
# 已有目录确认输出 release/3.0.0
git -C "$ISAACLAB_PATH" branch --show-current
uv sync --project "$ISAACLAB_PATH" --extra isaacsim
```

已有完整环境可跳过 `uv sync`。首次运行（包括 `--help`）可能提示接受 NVIDIA 许可，请阅读提示后自行确认；首次下载依赖和编译缓存耗时较长。

## 3. 安装本工程

```bash
uv pip install --python "$ISAACLAB_PATH/.venv/bin/python" --no-build-isolation -e .
"$ISAACLAB_PATH/.venv/bin/python" tools/sim.py --help
"$ISAACLAB_PATH/.venv/bin/python" tools/sim.py
```

本工程复用 IsaacLab 的 `.venv`，无需另建 Conda / uv 环境。仿真默认使用 `isaacsim_physx` + `kit`，避免落到 IsaacLab 3.0 默认的 Newton 后端。使用对应解释器运行，保留本工程工作目录；不在本工程执行 `uv sync`。

## 4. 验证

```bash
# 无窗口：创建空场景、运行 10 步并退出（仍需要 Isaac Sim 和 GPU）
"$ISAACLAB_PATH/.venv/bin/python" tools/sim.py --viz none --steps 10
# 机器人：URDF 的 mesh 文件需可访问；package:// 引用指定实际包目录
"$ISAACLAB_PATH/.venv/bin/python" tools/sim.py --urdf /path/to/robot.urdf \
    --ros-package-path robot_description /path/to/robot_description
```

- 驱动检查失败：先恢复 `nvidia-smi`，再启动仿真。
- 无桌面显示：使用 `--viz none --steps 10`。
- IsaacLab 更新后重新 `uv sync` 可能移除本工程的可编辑安装，重跑第 3 步安装命令。
- GR00T2 的版本及依赖尚未确定，当前不安装；后续根据其要求选择独立环境或服务接口。
