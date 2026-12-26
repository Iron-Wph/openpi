# 将专家轨迹转换为 LeRobot v2.1

转换器读取 RUABench 专家 HDF5。每条轨迹放在 `<source>/<task>/<scene>/episode_<编号>_seed_<种子>/`，文件名为 `trajectory.hdf5` 或 `episode.hdf5`，每个目录只放一份。评测生成的 `replay_trace.hdf5` 不包含这套训练数据。

| 机器人 | 记录格式 | RGB 图像映射 | 状态和动作 |
| --- | --- | --- | --- |
| Panda | v1 | agentview → image，wrist → wrist_image | 7 个关节和夹爪开度 |
| ARX5 | v2 | agentview → cam_high，wrist_left → cam_left_wrist，wrist_right → cam_right_wrist | 物理左臂在前，右臂在后，每臂 6 个关节和夹爪开度 |

输入需通过 complete、valid、success、training_eligible 检查，图像为 480 × 640 的 uint8 RGB，帧率 20 Hz。动作取下一时间戳前最后施加的绝对目标。ARX5 要求记录左右臂名称、关节列和夹爪类型，转换时同时重排实测状态和动作。关节角单位为弧度，夹爪开度单位为米。

在 OpenPI 根目录运行对应命令。以下示例假定已审核 HDF5 中每条轨迹的 `instruction`，输入目录只含要转换的任务。每个任务写入独立的 LeRobot 目录。

```bash
uv run scripts/ruabench/convert_panda.py --source data/raw/panda \
  --output data/ruabench/panda --scratch data/scratch --use-recorded-instruction
uv run scripts/ruabench/convert_arx5.py --source data/raw/arx5 \
  --output data/ruabench/arx5 --scratch data/scratch --use-recorded-instruction
```

首次可加 `--workers 1 --max-episodes 1 --tasks C-TR-01` 试跑 Panda，输出应另选目录。转换器会检查已有任务的覆盖范围，不能把试跑结果直接当作完整输出续写。

省略 `--use-recorded-instruction` 会生成 `__PENDING__` 占位指令，兼容旧的 `scripts/convert_ruabench_to_lerobot.py` 入口。此时请根据 `episode_sources.jsonl` 校对并补齐 `meta/tasks.jsonl`，逐条核对 `task_index`。训练加载器会拒绝占位或空指令。

完整任务表见 [Panda](../../src/openpi/training/ruabench/panda.py) 和 [ARX5](../../src/openpi/training/ruabench/arx5.py)。历史 Panda 训练选用 32 个任务、3,840 个回合，排除了 D-ROLL-02。转换工具未包含历史筛选白名单，不能凭原始目录重建当时的回合集合。准备好所有任务后再[计算统计量并训练](training.md)。
