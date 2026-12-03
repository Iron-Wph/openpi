from __future__ import annotations

import asyncio
import concurrent.futures as futures
import dataclasses
import logging
from typing import Protocol

from etils import epath
import jax
from jax.experimental import multihost_utils
import numpy as np
import orbax.checkpoint as ocp
import orbax.checkpoint.future as future

from openpi.shared import array_typing as at
import openpi.shared.normalize as _normalize
import openpi.training.data_loader as _data_loader
import openpi.training.utils as training_utils


def _checkpoint_handler(distributed: bool) -> ocp.PyTreeCheckpointHandler:
    if not distributed:
        return ocp.PyTreeCheckpointHandler()
    handlers = ocp.type_handlers
    types = (int, float, bytes, np.number, np.ndarray, str, type(ocp.PLACEHOLDER))
    registry = handlers.create_type_handler_registry(
        *((dtype, handlers.get_type_handler(dtype)) for dtype in types),
        # Save whole shards to avoid device-local XLA slicing during replica-parallel transfers.
        (jax.Array, handlers.ArrayHandler(use_replica_parallel=False)),
    )
    return ocp.PyTreeCheckpointHandler(type_handler_registry=registry)


def initialize_checkpoint_dir(
    checkpoint_dir: epath.Path | str, *, keep_period: int | None, overwrite: bool, resume: bool
) -> tuple[ocp.CheckpointManager, bool]:
    checkpoint_dir = epath.Path(checkpoint_dir).resolve()
    distributed = jax.process_count() > 1
    primary = jax.process_index() == 0
    exists = checkpoint_dir.exists() if primary else False
    if distributed:
        exists = bool(multihost_utils.broadcast_one_to_all(exists))
    resuming = exists and resume and not overwrite
    if exists and not (overwrite or resume):
        raise FileExistsError(
            f"Checkpoint directory {checkpoint_dir} already exists. Use --overwrite or --resume "
            "to indicate how to handle it."
        )

    if primary:
        if exists and overwrite:
            checkpoint_dir.rmtree()
            logging.info(f"Wiped checkpoint directory {checkpoint_dir}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        multihost_utils.sync_global_devices("openpi_checkpoint_directory_ready")

    mngr = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": _checkpoint_handler(distributed),
            "params": _checkpoint_handler(distributed),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=keep_period,
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )

    # Special case: the checkpoint directory exists and the user requests to resume training, but the training run did
    # not get to the first checkpoint saved. In this case, we don't actually want the train script to try and restore a
    # checkpoint, since it will fail.
    if resuming and tuple(mngr.all_steps()) in [(), (0,)]:
        logging.info("Checkpoint directory exists, but does not contain any checkpoints. Aborting resume.")
        resuming = False

    return mngr, resuming


def save_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
):
    def save_assets(directory: epath.Path):
        # Save the normalization stats.
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)

    # Split params that can be used for inference into a separate item.
    with at.disable_typechecking():
        train_state, params = _split_params(state)
    items = {
        "assets": save_assets,
        "train_state": train_state,
        "params": {"params": params},
    }
    checkpoint_manager.save(step, items)


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int | None = None,
    *,
    state_sharding: training_utils.TrainState | None = None,
) -> training_utils.TrainState:
    del data_loader

    with at.disable_typechecking():
        # Split params that can be used for inference into a separate item.
        train_state, params = _split_params(state)
        if state_sharding is None:
            restored = checkpoint_manager.restore(step, items={"train_state": train_state, "params": {"params": params}})
        else:
            train_sharding, params_sharding = _split_params(state_sharding)
            restored = checkpoint_manager.restore(
                step,
                args=ocp.args.Composite(
                    train_state=ocp.args.PyTreeRestore(
                        train_state, ocp.checkpoint_utils.construct_restore_args(train_state, train_sharding)
                    ),
                    params=ocp.args.PyTreeRestore(
                        {"params": params},
                        ocp.checkpoint_utils.construct_restore_args({"params": params}, {"params": params_sharding}),
                    ),
                ),
            )
    return _merge_params(restored["train_state"], restored["params"])


def load_norm_stats(assets_dir: epath.Path | str, asset_id: str) -> dict[str, _normalize.NormStats] | None:
    norm_stats_dir = epath.Path(assets_dir) / asset_id
    norm_stats = _normalize.load(norm_stats_dir)
    logging.info(f"Loaded norm stats from {norm_stats_dir}")
    return norm_stats


class Callback(Protocol):
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    """A CheckpointHandler for calling an arbitrary function asynchronously. Only for saving, not for restoring."""

    def save(self, directory: epath.Path, args: CallbackSave):
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    if state.ema_params is not None:
        params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, params


def _merge_params(train_state: training_utils.TrainState, params: dict[str, at.Params]) -> training_utils.TrainState:
    # Revert the logic inside `_split_params`. Assumes that existence of `params` means that EMA params were used during the split.
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=params["params"])
    return dataclasses.replace(train_state, params=params["params"])
