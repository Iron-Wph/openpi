"""Local per-task LeRobot v2.1 sources shared by RUABench recipes."""

import abc
import dataclasses
import json
from pathlib import Path

from typing_extensions import override
import tyro

from openpi.training.data_config import DataConfig
from openpi.training.data_config import DataConfigFactory
from openpi.training.data_config import ModelTransformFactory
from openpi.training.ruabench import transforms


@dataclasses.dataclass(frozen=True)
class RUABenchDataConfig(DataConfig):
    dataset_root: str | None = None
    task_ids: tuple[str, ...] = ()

    def validate_training_inputs(self):
        if self.norm_stats is None:
            raise ValueError("Missing norm_stats for the configured dataset. Run scripts/compute_norm_stats.py first.")
        if not self.prompt_from_task or self.dataset_root is None:
            return
        for task_id in self.task_ids or (self.repo_id,):
            path = Path(self.dataset_root) / task_id / "meta/tasks.jsonl"
            with path.open() as tasks:
                for line in tasks:
                    prompt = json.loads(line)["task"].strip()
                    if not prompt or prompt.startswith("__PENDING__"):
                        raise ValueError(f"Training instructions are not ready: found a placeholder in {path}.")


@dataclasses.dataclass(frozen=True)
class RUABenchFactory(DataConfigFactory):
    base_config: tyro.conf.Suppress[RUABenchDataConfig] = dataclasses.field(default_factory=RUABenchDataConfig)
    dataset_root: str | None = None
    task_ids: tuple[str, ...] = ()

    @abc.abstractmethod
    def robot_transforms(self, model_config):
        """Build the repacking and robot transform groups."""

    @override
    def create(self, assets_dirs: Path, model_config) -> RUABenchDataConfig:
        repack, actions = self.robot_transforms(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            dataset_root=self.dataset_root,
            task_ids=self.task_ids,
            prompt_from_task=True,
            repack_transforms=repack,
            data_transforms=actions,
            model_transforms=ModelTransformFactory()(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRUABenchDataConfig(RUABenchFactory):
    def robot_transforms(self, model_config):
        return transforms.panda(model_config.model_type)


@dataclasses.dataclass(frozen=True)
class LeRobotRUABenchDualDataConfig(RUABenchFactory):
    def robot_transforms(self, model_config):
        return transforms.arx5()
