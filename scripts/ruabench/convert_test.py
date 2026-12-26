"""Exercise the HDF5 writer boundary, LeRobot reader and training normalization together."""

import dataclasses
import json

import h5py
import numpy as np
import pytest

from openpi import transforms
from openpi.training import config
from openpi.training import data_loader
from openpi.training.ruabench import stats
from scripts.ruabench import convert


def _episode(path, recording, seed):
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as hdf:
        hdf.attrs.update(
            schema=recording.schema,
            complete=True,
            valid=True,
            success=True,
            training_eligible=True,
            num_transitions=3,
            fps=20,
            control_hz=20,
            physics_hz=200,
            seed=seed,
            instruction="Move the object.",
            action_semantics="absolute position setpoint last applied before next_timestamp",
        )
        joints = recording.joints
        if recording == convert.ARX5:
            spec = {
                "arm_joint_names": [f"joint{i}" for i in range(1, 7)],
                "hand_joint_names": [],
                "gripper_width": True,
            }
            hdf.attrs["arm_names_json"] = json.dumps(["right", "left"])
            hdf.attrs["arm_specs_json"] = json.dumps({"right": spec, "left": spec})
            joints = joints[7:] + joints[:7]
        hdf.attrs["joint_names_json"] = json.dumps(joints)
        hdf["timestamp"] = np.arange(3) / 20
        state = np.arange(3)[:, None] + np.arange(len(joints)) + seed * 100
        hdf["observations/qpos"] = state.astype(np.float32)
        hdf["action"] = (state + 2).astype(np.float32)
        for i, name in enumerate(recording.cameras.values(), 1):
            hdf[f"observations/images/{name}"] = np.full((3, 480, 640, 3), i * 10, dtype=np.uint8)


@pytest.mark.parametrize("recording", [convert.PANDA, convert.ARX5], ids=["panda", "arx5"])
def test_training_roundtrip(tmp_path, monkeypatch, recording):
    monkeypatch.setattr(config.ModelTransformFactory, "__call__", lambda self, model: transforms.Group())
    source = tmp_path / "hdf5"
    root = tmp_path / "converted"
    root.mkdir()
    recipe = config.get_config(f"pi05_ruabench_{recording.robot}")
    task = recipe.data.task_ids[0]
    for seed in range(2):
        _episode(source / task / "warehouse" / f"episode_{seed}_seed_{seed}" / "trajectory.hdf5", recording, seed)
    args = (task, source, root, tmp_path, 0, 0, False, None, None, 0)
    result = convert.convert_task(*args, recording=recording, use_recorded_instruction=True)
    assert result["frames"] == 6
    with pytest.raises(FileExistsError):
        convert.convert_task(*args, recording=recording)
    recipe = dataclasses.replace(
        recipe,
        assets_base_dir=str(tmp_path / "assets"),
        data=dataclasses.replace(recipe.data, dataset_root=str(root), task_ids=(task,)),
    )
    stats.compute(recipe)
    data = recipe.data.create(recipe.assets_dirs, recipe.model)
    data.validate_training_inputs()
    dataset = data_loader.create_torch_dataset(data, recipe.model.action_horizon, recipe.model)
    sample = dataset[0]
    assert sample["prompt"] == "Move the object."
    if recording == convert.ARX5:
        np.testing.assert_array_equal(sample["state"][[0, 7]], [7, 0])
        np.testing.assert_array_equal(sample["actions"][0, [0, 7]], [9, 2])
        assert round(float(sample["cam_left_wrist"][0, 0, 0]) * 255) == 20
        assert round(float(sample["cam_right_wrist"][0, 0, 0]) * 255) == 30
    encode = transforms.compose([*data.repack_transforms.inputs, *data.data_transforms.inputs])
    windows = [encode(dataset[i]) for i in range(len(dataset))]
    for key in ("state", "actions"):
        values = np.stack([item[key] for item in windows]).reshape(-1, len(recording.joints))
        np.testing.assert_allclose(data.norm_stats[key].mean, values.mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(data.norm_stats[key].std, values.std(axis=0), atol=1e-4)
