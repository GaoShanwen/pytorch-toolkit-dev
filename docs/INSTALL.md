# 环境安装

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
