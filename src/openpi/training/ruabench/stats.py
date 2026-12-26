"""Compute per-window statistics from LeRobot v2.1 without decoding RGB."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi.shared import normalize
from openpi.training.ruabench.datasets import RUABenchFactory
import openpi.transforms as tr


def _episodes(root):
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != 20 or info["codebase_version"] != "v2.1":
        raise ValueError(f"Expected a 20 Hz LeRobot v2.1 dataset at {root}")
    total = 0
    for index in range(info["total_episodes"]):
        path = root / info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        table = pq.read_table(path, columns=["episode_index", "frame_index", "state", "actions"])
        n = table.num_rows
        if (
            not n
            or not np.all(table["episode_index"].to_numpy() == index)
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
        ):
            raise ValueError(f"Invalid episode or frame sequence in {path}")
        total += n
        yield tuple(np.stack(table[key].to_numpy()).astype(np.float64) for key in ("state", "actions"))
    if not total or total != info["total_frames"]:
        raise ValueError(f"Inconsistent frame count at {root}")


def compute(config, max_frames=None):
    factory = config.data
    if not isinstance(factory, RUABenchFactory) or not factory.dataset_root:
        raise ValueError("Select a RUABench configuration with local task directories")
    if max_frames is not None and max_frames < 2:
        raise ValueError("Statistics require at least two frames")
    _, group = factory.robot_transforms(config.model)
    (delta,) = (op for op in group.inputs if isinstance(op, tr.DeltaActions))
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    horizon = config.model.action_horizon
    frames = 0
    for task in factory.task_ids or (factory.repo_id,):
        for state, actions in _episodes(Path(factory.dataset_root) / task):
            if state.shape != actions.shape or state.shape[1:] != (len(delta.mask),):
                raise ValueError(f"Incompatible state/action dimensions for {task}")
            if not np.isfinite(state).all() or not np.isfinite(actions).all():
                raise ValueError(f"Nonfinite state or action for {task}")
            n = len(state) if max_frames is None else min(len(state), max_frames - frames)
            # LeRobot pads out-of-range targets with the final action from this episode.
            for start in range(0, n, 2048):
                stop = min(start + 2048, n)
                indices = np.arange(start, stop)[:, None] + np.arange(horizon)
                batch = delta({"state": state[start:stop], "actions": actions[indices.clip(max=len(actions) - 1)]})
                for key, accumulator in stats.items():
                    accumulator.update(batch[key])
            frames += n
            if frames == max_frames:
                break
        if frames == max_frames:
            break
    asset_id = factory.assets.asset_id or factory.repo_id
    output = Path(factory.assets.assets_dir or config.assets_dirs) / asset_id
    normalize.save(output, {key: acc.get_statistics() for key, acc in stats.items()})
    print(f"Saved statistics for {frames} frames to {output}")
    return output
