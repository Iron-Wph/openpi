# 评测 π0.5

按[安装说明](installation.md)准备两个环境。模型服务使用本仓库的配置及 checkpoint 内的统计量。RUABench 负责采集观测、请求动作、执行和评分。只评测时无需训练数据、优化器或初始化权重。首次运行需能读取 `gs://big_vision/paligemma_tokenizer.model`，也可复用 `OPENPI_DATA_HOME` 缓存。

## 模型终端

在 OpenPI 根目录执行，假设 `RUABench` 与本仓库并列。设置 `ROBOT=panda` 或 `ROBOT=arx5`，并将 `CHECKPOINT_DIR` 指向本地准备好的权重目录（官方发布权重见 [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt)，可通过 [RLinf/RUABench-Policy](https://github.com/RLinf/RUABench-Policy) 的 `python -m infra.replay <bundle> --weights-only` 下载并校验）。

```bash
ROBOT=panda
export RUABENCH_ROOT="${RUABENCH_ROOT:-$(cd ../RUABench && pwd)}"
case "$ROBOT" in
  panda) BUNDLE=panda_gripper/pi05; CONTRACT=panda_8dof; ID=ruabench-panda-pi05-h50 ;;
  arx5) BUNDLE=dual_arx5_gripper/pi05; CONTRACT=arx5_dual_14dof; ID=ruabench-arx5-pi05-h50 ;;
esac
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the prepared checkpoint directory for $BUNDLE}"
test -d "$CHECKPOINT_DIR/params" && \
test -f "$CHECKPOINT_DIR/assets/$ID/norm_stats.json" && \
PYTHONPATH="$RUABENCH_ROOT${PYTHONPATH:+:$PYTHONPATH}" uv run python -m policy.vla.pi05.server \
  --contract "$RUABENCH_ROOT/policy/vla/pi05/$CONTRACT.yaml" \
  --openpi-config "pi05_ruabench_$ROBOT" --checkpoint "$CHECKPOINT_DIR" --port 8780
```

## 仿真终端

进入 RUABench 根目录，激活 Isaac 环境。服务预热后用 `curl -f http://127.0.0.1:8780/metadata` 检查协议、控制频率与关节顺序。两种机器人使用 20 Hz 控制，每次预测 50 步。按模型终端的选择执行一组单回合离线检查。

Panda 使用 8 维动作。

```bash
export RUABENCH_PI05_ENDPOINT=http://127.0.0.1:8780
export RUABENCH_PI05_CONTRACT=policy/vla/pi05/panda_8dof.yaml
python -m ruabench eval vla pi05 --embodiment panda_gripper \
  --task BASKET-RECOVER-01 --scene warehouse --seed 100050 \
  --mode offline --output outputs/pi05-panda
```

ARX5 使用 14 维动作。

```bash
export RUABENCH_PI05_ENDPOINT=http://127.0.0.1:8780
export RUABENCH_PI05_CONTRACT=policy/vla/pi05/arx5_dual_14dof.yaml
python -m ruabench eval vla pi05 --embodiment dual_arx5_gripper \
  --task B-TRAY-BALL-01 --scene warehouse --seed 100450 \
  --mode offline --output outputs/pi05-arx5
```

固定布局套件用法见 [RUABench 基线说明](https://github.com/RLinf/RUABench/blob/main/docs/source-zh/policies/baselines.rst)。单回合按 seed 生成的场景不能替代固定布局。套件使用已核对的布局版本，先用 `--check-config` 检查。服务的 `--checkpoint` 是本地目录，套件的 `--checkpoint` 记录所评权重的标识标签。分别核对有效回合、任务成功和基础设施异常。
