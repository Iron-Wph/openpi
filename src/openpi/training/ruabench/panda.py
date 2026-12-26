import dataclasses
import os

import openpi.models.pi0_config as pi0_config
from openpi.training.data_config import AssetsConfig
from openpi.training.ruabench.datasets import LeRobotRUABenchDataConfig

TASKS = (
    "BALL-REFLECT-01",
    "BASKET-RECOVER-01",
    "BOOK-EXTRACT-01",
    "C-TR-01",
    "C-TR-02",
    "CARTON-SHIP-01",
    "COLD-RETRIEVE-01",
    "CUP-SEARCH-01",
    "D-LEAK-02",
    "F-DEV-01",
    "L-CARBONATE-01",
    "L-DISTILL-01",
    "L-EXTRACT-01",
    "L-TITRATE-01",
    "LID-PROP-01",
    "PANCAKE-FLIP-01",
    "R-ELECTRORECOVERY-01",
    "R-FOAM-01",
    "R-IRON-OXYGEN-01",
    "R-PICKLE-01",
    "TRACK-CLEAR-01",
    "W-U01",
    "W-U02",
    "W-U03",
    "W-U07",
    "W-U08",
    "W-U12",
    "W-U14",
    "W-U15",
    "W-U17",
    "WIND-SHIELD-01",
    "WORD-ASSEMBLY-01",
)


def recipe():
    return {
        "name": "pi05_ruabench_panda",
        "exp_name": "ruabench-pi05-robodojo-32gpu-60k",
        "data": LeRobotRUABenchDataConfig(
            repo_id="ruabench-pi05-mixed-v2",
            assets=AssetsConfig(asset_id="ruabench-panda-pi05-h50"),
            dataset_root=os.getenv("RUABENCH_PANDA_DATASET_ROOT", "./data/ruabench/panda"),
            task_ids=TASKS,
        ),
        "fsdp_devices": 2,
    }


def legacy_configs(train_config, common):
    """The two 10-step recipes predate the released 50-step checkpoint."""
    data = recipe()["data"]
    original_tasks = tuple(sorted((*TASKS, "D-ROLL-02")))
    return [
        train_config(
            name=name,
            exp_name=repo_id,
            model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=True),
            data=dataclasses.replace(data, repo_id=repo_id, assets=AssetsConfig(), task_ids=tasks, dataset_root=root),
            batch_size=32,
            num_workers=2,
            num_train_steps=30_000,
            **common,
        )
        for name, repo_id, tasks, root in (
            (
                "pi05_ruabench",
                "ruabench-pi05-mixed-v1",
                original_tasks,
                os.getenv("RUABENCH_PANDA_V1_DATASET_ROOT", "./data/ruabench/panda-v1"),
            ),
            ("pi05_ruabench_refresh_20261130", "ruabench-pi05-mixed-v2", TASKS, data.dataset_root),
        )
    ]
