# 训练与恢复

在 OpenPI 根目录启动，环境变量在导入配置时读取。下列默认值均可按机器设置。命令行参数可覆盖当前进程的配置。

| 环境变量 | 默认值 | 内容 |
| --- | --- | --- |
| `RUABENCH_PANDA_DATASET_ROOT` | `./data/ruabench/panda` | 32 个 Panda 任务的父目录 |
| `RUABENCH_ARX5_DATASET_ROOT` | `./data/ruabench/arx5` | 13 个 ARX5 任务的父目录 |
| `RUABENCH_PANDA_V1_DATASET_ROOT` | `./data/ruabench/panda-v1` | 早期 33 任务数据 |
| `RUABENCH_PI05_BASE_PARAMS` | `gs://openpi-assets/checkpoints/pi05_base/params` | 初始权重，也可指向本地 params 目录 |
| `RUABENCH_ASSETS_DIR` | `./assets` | 训练统计量的根目录 |
| `RUABENCH_CHECKPOINTS_DIR` | `./checkpoints` | 训练输出的根目录 |

## 计算归一化统计量

按机器人选择一条命令。相同的配置名和环境变量也适用于通用入口 `scripts/compute_norm_stats.py`。

```bash
uv run scripts/ruabench/compute_norm_stats.py --config-name pi05_ruabench_panda
uv run scripts/ruabench/compute_norm_stats.py --config-name pi05_ruabench_arx5
```

计算时只读取每个回合的 Parquet 索引、状态和动作。每帧生成一个 50 步窗口，尾部用本回合最后的动作补齐。关节目标减去窗口起点的实测关节角，夹爪保持绝对开度。统计量包含均值、标准差以及近似的 1% 和 99% 分位数。修改任务集、数据或动作窗口后需要重算。用 `--max-frames` 限制帧数时按任务顺序取样，请用独立的 `--assets-base-dir` 保存试算结果。

训练默认从 `<RUABENCH_ASSETS_DIR>/<配置名>/<asset_id>/norm_stats.json` 读取。Panda 使用 `ruabench-panda-pi05-h50`，ARX5 使用 `ruabench-arx5-pi05-h50`。若给统计脚本指定 `--dataset-root` 和 `--assets-base-dir`，训练时对应传入 `--data.dataset-root` 和 `--assets-base-dir`。

## 四台机器各八张 GPU

两份 60k 配置都用 π0.5 base 初始化，全参数微调，全局 batch 256，种子 0，EMA 0.99。模型内部动作维度 32，使用离散状态输入。AdamW 的 β 为 (0.9, 0.95)，eps 为 1e-8，权重衰减 1e-10，梯度裁剪 1.0。学习率预热 1,000 步至 2.5e-5，在第 30,000 步余弦衰减至 2.5e-6。每进程 8 个数据 worker，每 100 步记录日志，每 1,000 步保存，每 5,000 步长期保留。

确保四台机器能访问同一份数据、统计量、初始权重和输出。每台各启动一个进程，预先设置相同的 `MASTER_ADDR` 和各自的 `RANK`（0 到 3）。训练 ARX5 时将 `CONFIG` 设为 `pi05_ruabench_arx5`。Panda 配置默认 FSDP 为 2，历史 32 卡实验显式设为 8，ARX5 默认 8。

```bash
CONFIG=pi05_ruabench_panda
export OPENPI_JAX_COORDINATOR="${MASTER_ADDR:?}:29626"
export OPENPI_JAX_PROCESS_COUNT=4
export OPENPI_JAX_PROCESS_ID="${RANK:?}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv run scripts/train.py "$CONFIG" --fsdp-devices 8 --exp-name formal --no-wandb-enabled
```

训练输出位于 `<RUABENCH_CHECKPOINTS_DIR>/<配置名>/<实验名>`。恢复时使用原配置名、实验名和 `--resume`，指向完整训练状态和优化器所在目录。旧实验需要显式设置原先的路径，兼容名 `pi05_ruabench_robodojo` 和 `pi05_ruabench_dual` 仍按对应名称拼接目录。早期 `pi05_ruabench` 和 `pi05_ruabench_refresh_20261130` 使用 10 步窗口，不能替代上面的 50 步配置。只含 EMA 参数和统计量的[评测包](evaluation.md)不能恢复优化器。
