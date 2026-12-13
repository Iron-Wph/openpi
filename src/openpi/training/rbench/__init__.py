"""RBench recipes and compatibility names for existing checkpoint directories."""

import os

import openpi.models.pi0_config as pi0_config
import openpi.training.optimizer as optimizer
from openpi.training.rbench import arx5
from openpi.training.rbench import panda
import openpi.training.weight_loaders as weight_loaders

LEGACY_NAMES = {
    "pi05_rbench_robodojo": "pi05_rbench_panda",
    "pi05_rbench_dual": "pi05_rbench_arx5",
}


def get_configs(train_config):
    common = {
        "assets_base_dir": os.getenv("RBENCH_ASSETS_DIR", "./assets"),
        "checkpoint_base_dir": os.getenv("RBENCH_CHECKPOINTS_DIR", "./checkpoints"),
        "weight_loader": weight_loaders.CheckpointWeightLoader(
            os.getenv("RBENCH_PI05_BASE_PARAMS", "gs://openpi-assets/checkpoints/pi05_base/params")
        ),
    }
    baseline = dict(
        **common,
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=True),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30000, decay_lr=2.5e-6
        ),
        optimizer=optimizer.AdamW(b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10, clip_gradient_norm=1.0),
        ema_decay=0.99,
        batch_size=256,
        seed=0,
        num_workers=8,
        num_train_steps=60000,
        log_interval=100,
        save_interval=1000,
        keep_period=5000,
    )
    return [
        train_config(**panda.recipe(), **baseline),
        train_config(**arx5.recipe(), **baseline),
        *panda.legacy_configs(train_config, common),
    ]
