import dataclasses

import numpy as np

from openpi import transforms
from openpi.training import config


def test_ruabench_dual_camera_order_and_action_round_trip(tmp_path, monkeypatch):
    # Exercise the robot transforms without downloading the language tokenizer.
    monkeypatch.setattr(config.ModelTransformFactory, "__call__", lambda self, model: transforms.Group())
    recipe = config.get_config("pi05_ruabench_arx5")
    factory = dataclasses.replace(recipe.data, assets=config.AssetsConfig(assets_dir=str(tmp_path)))
    data = factory.create(tmp_path, recipe.model)
    assert data.asset_id == "ruabench-arx5-pi05-h50"
    assert data.use_quantile_norm

    state = np.linspace(-0.5, 0.5, 14, dtype=np.float32)
    state[[6, 13]] = [0.01, 0.04]
    targets = np.tile(state, (50, 1))
    targets[:, :6] += 0.125
    targets[:, 7:13] -= 0.25
    targets[:, [6, 13]] = [0.03, 0.02]
    sample = {
        "cam_high": np.full((3, 4, 5), 10, dtype=np.uint8),
        "cam_left_wrist": np.full((3, 4, 5), 20, dtype=np.uint8),
        "cam_right_wrist": np.full((3, 4, 5), 30, dtype=np.uint8),
        "state": state.copy(),
        "actions": targets.copy(),
        "prompt": "Lift the tray.",
    }
    encode = transforms.compose([*data.repack_transforms.inputs, *data.data_transforms.inputs])
    encoded = encode(sample)
    for key, value in [("base_0_rgb", 10), ("left_wrist_0_rgb", 20), ("right_wrist_0_rgb", 30)]:
        np.testing.assert_array_equal(encoded["image"][key], np.full((4, 5, 3), value, dtype=np.uint8))
    np.testing.assert_allclose(encoded["actions"][:, :6], 0.125, atol=1e-6)
    np.testing.assert_allclose(encoded["actions"][:, 7:13], -0.25, atol=1e-6)
    np.testing.assert_array_equal(encoded["actions"][:, [6, 13]], targets[:, [6, 13]])

    padded = np.pad(encoded["actions"], ((0, 0), (0, recipe.model.action_dim - 14)))
    decoded = transforms.compose(data.data_transforms.outputs)({"state": state, "actions": padded})
    np.testing.assert_allclose(decoded["actions"], targets, atol=1e-6)
