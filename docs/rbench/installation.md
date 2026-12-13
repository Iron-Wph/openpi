# 安装 RBench 版 OpenPI

训练和模型服务使用 [Iron-Wph/openpi](https://github.com/Iron-Wph/openpi)。Python 3.11、Linux 和 NVIDIA GPU 是本项目的验证环境。使用 uv 和仓库内的锁文件安装依赖。

```bash
git clone --recurse-submodules https://github.com/Iron-Wph/openpi.git
cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
uv run --no-sync python -c 'from openpi.training.config import get_config as get; print(get("pi05_rbench_panda").name, get("pi05_rbench_arx5").name)'
git rev-parse HEAD
```

若检出的是只注册旧名称的版本，Panda 和 ARX5 分别用 `pi05_rbench_robodojo` 和 `pi05_rbench_dual`。数据转换和训练说明需要本分支的 `scripts/rbench/` 与 `src/openpi/training/rbench/`。

只训练时准备[本地数据](dataset.md)即可。做[评测](evaluation.md)时另取 RBench 的评测分支。在两个仓库的共同父目录执行以下命令。

```bash
git clone --branch feat/clean-code https://github.com/Elessar123/RBench.git
git -C RBench rev-parse HEAD
```

按 [RBench 安装指南](https://github.com/Elessar123/RBench/blob/feat/clean-code/docs/source-zh/start/installation.rst)在独立环境中安装 Isaac Sim、Isaac Lab 和 RBench，准备资产并设置 `RBENCH_USD_ASSETS`。推理服务通过 Python 搜索路径导入 RBench 的 `policy` 模块，仿真进程通过 HTTP 请求动作。记录两个仓库的提交号和本地改动，以便复现实验。
