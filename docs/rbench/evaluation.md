# 评测 π0.5

按[安装说明](installation.md)准备两个环境。模型服务使用本仓库的配置及 checkpoint 内的统计量。RBench 负责采集观测、请求动作、执行和评分。只评测时无需训练数据、优化器或初始化权重。首次运行需能读取 `gs://big_vision/paligemma_tokenizer.model`，也可复用 `OPENPI_DATA_HOME` 缓存。

## 模型终端

在 OpenPI 根目录执行，假设两个仓库目录并列。设置 `ROBOT=panda` 或 `ROBOT=arx5`，只下载选定的权重。已有权重时可跳过下载，将 `CHECKPOINT_ROOT` 指向权重目录的父目录。

```bash
ROBOT=panda
export RBENCH_ROOT="$(cd ../RBench && pwd)"
export CHECKPOINT_ROOT="$PWD/checkpoints/nuoya"
REV=56cbbe9831769e4b00c6fbea1a813612094a15b2
case "$ROBOT" in
  panda) DIR=pi05_rbench_jax_60000; CONTRACT=panda_8dof; ID=rbench-pi05-mixed-v2-h50 ;;
  arx5) DIR=pi05_rbench_dual_jax_60000; CONTRACT=arx5_dual_14dof; ID=rbench-dual-pi05-h50 ;;
esac
uv run huggingface-cli download Nuoya/sft-ckpt --revision "$REV" \
  --include "$DIR/*" --local-dir "$CHECKPOINT_ROOT"
test -d "$CHECKPOINT_ROOT/$DIR/params" && \
test -f "$CHECKPOINT_ROOT/$DIR/assets/$ID/norm_stats.json" && \
PYTHONPATH="$RBENCH_ROOT${PYTHONPATH:+:$PYTHONPATH}" uv run python -m policy.vla.pi05.server \
  --contract "$RBENCH_ROOT/policy/vla/pi05/$CONTRACT.yaml" \
  --openpi-config "pi05_rbench_$ROBOT" --checkpoint "$CHECKPOINT_ROOT/$DIR" --port 8780
```

## 仿真终端

进入 RBench 根目录，激活 Isaac 环境。服务预热后用 `curl -f http://127.0.0.1:8780/metadata` 检查协议、控制频率与关节顺序。两种机器人使用 20 Hz 控制，每次预测 50 步。按模型终端的选择执行一组单回合离线检查。

Panda 使用 8 维动作。

```bash
export RBENCH_PI05_ENDPOINT=http://127.0.0.1:8780
export RBENCH_PI05_CONTRACT=policy/vla/pi05/panda_8dof.yaml
python -m rbench eval vla pi05 --embodiment panda_gripper \
  --task BASKET-RECOVER-01 --scene warehouse --seed 100050 \
  --mode offline --output outputs/pi05-panda
```

ARX5 使用 14 维动作。

```bash
export RBENCH_PI05_ENDPOINT=http://127.0.0.1:8780
export RBENCH_PI05_CONTRACT=policy/vla/pi05/arx5_dual_14dof.yaml
python -m rbench eval vla pi05 --embodiment dual_arx5_gripper \
  --task B-TRAY-BALL-01 --scene warehouse --seed 100450 \
  --mode offline --output outputs/pi05-arx5
```

固定布局套件用法见 [RBench 基线说明](https://github.com/Elessar123/RBench/blob/feat/clean-code/docs/source-zh/policies/baselines.rst)。单回合按 seed 生成的场景不能替代固定布局。套件使用已核对的布局版本，先用 `--check-config` 检查。服务的 `--checkpoint` 是本地目录，套件的 `--checkpoint` 记录 `Nuoya/sft-ckpt@<revision>:<权重子目录>`。分别核对有效回合、任务成功和基础设施异常。
