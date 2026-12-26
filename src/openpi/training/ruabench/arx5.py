import os

from openpi.training.ruabench.datasets import LeRobotRUABenchDualDataConfig

TASKS = (
    "B-COFFEE-01",
    "B-CUP-SEARCH-01",
    "B-LABEL-UP-03",
    "B-MATCH-LAMP-01",
    "B-ORDER-KIT-01",
    "B-ROT-INSERT-01",
    "B-TOMATO-CONVEYOR-01",
    "B-TRAY-BALL-01",
    "B-WORD-ASSEMBLY-01",
    "COLD-RETRIEVE-DUAL-01",
    "D-LEAK-02-DUAL",
    "W-U08",
    "W-U15-DUAL",
)


def recipe():
    return {
        "name": "pi05_ruabench_arx5",
        "exp_name": "ruabench-dual-32gpu-60k-20261204",
        "data": LeRobotRUABenchDualDataConfig(
            repo_id="ruabench-arx5-pi05-h50",
            dataset_root=os.getenv("RUABENCH_ARX5_DATASET_ROOT", "./data/ruabench/arx5"),
            task_ids=TASKS,
        ),
        "fsdp_devices": 8,
        "wandb_enabled": False,
    }
