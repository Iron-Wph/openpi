"""Compute RUABench statistics using the same task list and asset ID as training."""

import dataclasses
from pathlib import Path

import tyro

from openpi.training.config import get_config
from openpi.training.ruabench import stats


def main(
    config_name: str,
    dataset_root: Path | None = None,
    assets_base_dir: Path | None = None,
    max_frames: int | None = None,
):
    config = get_config(config_name)
    if dataset_root is not None:
        config = dataclasses.replace(config, data=dataclasses.replace(config.data, dataset_root=str(dataset_root)))
    if assets_base_dir is not None:
        config = dataclasses.replace(config, assets_base_dir=str(assets_base_dir))
    stats.compute(config, max_frames=max_frames)


if __name__ == "__main__":
    tyro.cli(main)
