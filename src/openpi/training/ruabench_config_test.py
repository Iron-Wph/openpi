import dataclasses

import pytest

from openpi.training import config


@pytest.mark.parametrize(
    ("current", "legacy", "asset_id"),
    [
        ("pi05_ruabench_panda", "pi05_ruabench_robodojo", "ruabench-panda-pi05-h50"),
        ("pi05_ruabench_arx5", "pi05_ruabench_dual", "ruabench-arx5-pi05-h50"),
    ],
)
def test_resume_keeps_legacy_directories(tmp_path, current, legacy, asset_id):
    recipe = config.get_config(current)
    old = config.get_config(legacy)
    assert recipe.name == current
    assert recipe.model.action_horizon == 50
    assert (recipe.data.assets.asset_id or recipe.data.repo_id) == asset_id
    assert dataclasses.replace(old, name=current) == recipe
    for name, cfg in [(current, recipe), (legacy, old)]:
        run = dataclasses.replace(cfg, assets_base_dir=str(tmp_path), checkpoint_base_dir=str(tmp_path))
        assert run.assets_dirs == tmp_path / name
        assert run.checkpoint_dir == tmp_path / name / cfg.exp_name
