# 安装 RUABench 版 OpenPI

训练和模型服务使用本仓库的 OpenPI 分支（亦可通过 [RLinf/RUABench-Policy](https://github.com/RLinf/RUABench-Policy) 的 `python -m infra.sources openpi` 获取锁定源码）。Python 3.11、Linux 和 NVIDIA GPU 是本项目的验证环境。在仓库根目录使用 uv 和锁文件安装依赖。

```bash
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
uv run --no-sync python -c 'from openpi.training.config import get_config as get; print(get("pi05_ruabench_panda").name, get("pi05_ruabench_arx5").name)'
git rev-parse HEAD
```

若需要兼容旧配置名，Panda 和 ARX5 分别支持 `pi05_ruabench_robodojo` 和 `pi05_ruabench_dual`。数据转换和训练说明使用本分支的 `scripts/ruabench/` 与 `src/openpi/training/ruabench/`。

只训练时准备[本地数据](dataset.md)即可。做[评测](evaluation.md)时另取 RUABench 仿真仓库。在两个仓库的共同父目录执行以下命令。

```bash
git clone https://github.com/RLinf/RUABench.git
git -C RUABench rev-parse HEAD
```

按 [RUABench 安装指南](https://github.com/RLinf/RUABench/blob/main/docs/source-zh/start/installation.rst)在独立环境中安装 Isaac Sim、Isaac Lab 和 RUABench，准备资产并设置 `RUABENCH_USD_ASSETS`。推理服务通过 Python 搜索路径导入 RUABench 的 `policy` 模块，仿真进程通过 HTTP 请求动作。记录两个仓库的提交号和本地改动，以便复现实验。
