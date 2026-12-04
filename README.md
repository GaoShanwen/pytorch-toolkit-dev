# Isaac WAM

基于 Isaac Lab `release/3.0.0` 的 WAM 仿真底座，保持入口简洁、组件复用，后续接入 GR00T2 的训练、推理与部署。

## 环境

使用 **uv + Python 3.12 + 本地 IsaacLab**，复用其 `.venv` 和依赖锁定。首次安装见 [docs/INSTALL.md](docs/INSTALL.md)。

已有 IsaacLab 环境时，在本工程根目录执行：

```bash
conda deactivate && conda deactivate
source ../IsaacLab/.venv/bin/activate
```

## 仿真

```bash
# 空场景（Isaac Sim 窗口）
python tools/sim.py

# 导入 URDF（默认固定基座）
python tools/sim.py --urdf /path/to/robot.urdf

# 无窗口运行 100 步
python tools/sim.py --viz none --steps 100
```

空场景包含可见的平坦地面（`z=0`，支持碰撞）和灯光；传入 URDF 时在此基础上添加机器人。URDF 转换结果写入 `output/urdf/`；相对路径以运行目录为准。

常用参数：`--position X Y Z`、`--no-fix-base`、`--output-dir PATH`。包含 `package://` 网格引用时，添加 `--ros-package-path 包名 /path/to/package`，可重复指定。完整参数见 `tools/sim.py --help`。

## 结构与进度

- `tools/sim.py`：仿真命令行入口。
- `local_lib/simulation.py`：可复用的场景配置与 URDF 导入。
- `docs/INSTALL.md`：环境安装与验证。
- 已支持：空场景、URDF 导入、有限步数无窗口运行。
- 待接入：任务与数据采集、GR00T2 训练、推理及部署；需先确定观测/动作与模型接口。

[Apache-2.0](LICENSE)
