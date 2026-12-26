"""Convert offline RUABench trajectories to LeRobot v2.1 for OpenPI."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
import dataclasses
import errno
import fcntl
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import tempfile
import time

import h5py
import numpy as np
import pyarrow.parquet as pq

FPS = 20
ARX5_JOINTS = [f"joint{i}" for i in range(1, 7)]


@dataclasses.dataclass(frozen=True)
class Recording:
    robot: str
    schema: str
    joints: list[str]
    cameras: dict[str, str]

    def columns(self, hdf):
        recorded = json.loads(hdf.attrs["joint_names_json"])
        if self.robot == "arx5":
            arms = json.loads(hdf.attrs["arm_names_json"])
            specs = json.loads(hdf.attrs["arm_specs_json"])
            if sorted(arms) != ["left", "right"] or set(arms) != set(specs) or hdf.attrs["control_hz"] != FPS:
                raise ValueError("Expected left and right ARX5 arms at 20 Hz")
            for spec in specs.values():
                if spec["arm_joint_names"] != ARX5_JOINTS or not spec["gripper_width"] or spec["hand_joint_names"]:
                    raise ValueError("Expected six ARX5 joints and a parallel gripper per arm")
            expected = [f"{arm}/{name}" for arm in arms for name in [*ARX5_JOINTS, "finger_gap_m"]]
        else:
            expected = self.joints
        if recorded != expected:
            raise ValueError("Recorded joint columns disagree with the robot schema")
        return [recorded.index(name) for name in self.joints]


PANDA = Recording(
    "panda",
    "ruabench.expert.hdf5.v1",
    [f"panda_joint{i}" for i in range(1, 8)] + ["finger_gap_m"],
    {"image": "agentview", "wrist_image": "wrist"},
)
ARX5 = Recording(
    "arx5",
    "ruabench.expert.hdf5.v2",
    [f"{arm}/{name}" for arm in ("left", "right") for name in [*ARX5_JOINTS, "finger_gap_m"]],
    {"cam_high": "agentview", "cam_left_wrist": "wrist_left", "cam_right_wrist": "wrist_right"},
)
SHAPE = (480, 640, 3)
EPISODE = re.compile(r"episode_(\d+)_seed_(\d+)")


def inspect_episode(hdf, source, recording=PANDA):
    match = EPISODE.fullmatch(source.parent.name)
    if not match:
        raise ValueError(f"Unexpected episode name: {source.parent.name}")
    index, seed = (int(value) for value in match.groups())
    fps = float(hdf.attrs["fps"])
    if (
        hdf.attrs["schema"] != recording.schema
        or not all(bool(hdf.attrs[key]) for key in ("complete", "success", "valid", "training_eligible"))
        or fps != FPS
        or int(hdf.attrs["seed"]) != seed
        or hdf.attrs["action_semantics"] != "absolute position setpoint last applied before next_timestamp"
    ):
        raise ValueError(f"Incompatible recording or ineligible episode: {source}")
    n = int(hdf.attrs["num_transitions"])
    if n <= 0 or hdf["timestamp"].shape != (n,):
        raise ValueError(f"Invalid transition count: {source}")
    timestamps = hdf["timestamp"][:]
    if not np.allclose(timestamps - timestamps[0], np.arange(n) / fps, atol=1e-4, rtol=0):
        raise ValueError(f"Nonuniform timestamps: {source}")
    for camera in recording.cameras.values():
        images = hdf[f"observations/images/{camera}"]
        if images.shape != (n, *SHAPE) or images.dtype != np.uint8:
            raise ValueError(f"Incompatible {camera} camera: {source}")
    for key in ("observations/qpos", "action"):
        if hdf[key].shape != (n, len(recording.joints)):
            raise ValueError(f"Incompatible {key}: {source}")
    return index, seed, n, recording.columns(hdf)


def reserve_publication(task, nbytes, primary, fallback, ledger, cap, *, exhausted=False):
    """Select one destination and count in-flight copies against the shared cap."""
    if ledger is None:
        return primary
    with ledger.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        routes = json.loads(ledger.read_text()) if ledger.exists() else {"fallback": False, "tasks": {}}
        used = sum(
            item["bytes"] for key, item in routes["tasks"].items() if key != task and item["root"] == str(primary)
        )
        if exhausted or used + nbytes > cap or shutil.disk_usage(primary).free < nbytes:
            routes["fallback"] = True
        root = fallback if routes["fallback"] else primary
        routes["tasks"][task] = {"root": str(root), "bytes": nbytes}
        with tempfile.NamedTemporaryFile(dir=ledger.parent, mode="w", delete=False) as stream:
            json.dump(routes, stream, indent=2)
            temporary = Path(stream.name)
        temporary.replace(ledger)
        return root


def publish_task(source, task, primary, fallback, ledger, cap):
    files = [p for p in source.rglob("*") if p.is_file()]
    nbytes = sum(p.stat().st_size for p in files)

    def copy_to(root):
        root.mkdir(parents=True, exist_ok=True)
        dest = root / task
        if dest.exists():
            raise FileExistsError(f"Output already exists: {dest}")
        with tempfile.TemporaryDirectory(prefix=f".{task}-", dir=root) as tmp:
            stage = Path(tmp) / "dataset"
            for path in files:
                target = stage / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            stage.rename(dest)
        return dest

    root = reserve_publication(task, nbytes, primary, fallback, ledger, cap)
    if root != primary:
        print(f"ROUTE {task} {root}", flush=True)
    start = time.monotonic()
    try:
        dest = copy_to(root)
    except OSError as exc:
        if root != primary or fallback is None or exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        root = reserve_publication(task, nbytes, primary, fallback, ledger, cap, exhausted=True)
        print(f"ROUTE {task} {root} primary quota or space exhausted", flush=True)
        dest = copy_to(root)
    return dest, nbytes, time.monotonic() - start


def convert_task(
    task,
    source_root,
    dest_root,
    scratch,
    max_episodes,
    max_frames,
    stage_input,
    fallback_output,
    publish_ledger,
    primary_cap_bytes,
    *,
    recording=PANDA,
    use_recorded_instruction=False,
):
    # Import the pinned writer inside each worker, with independent state and output.
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION  # noqa: PLC0415
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"Expected LeRobot v2.1, found {CODEBASE_VERSION}")
    t0 = time.monotonic()
    sources = sorted(
        path for path in (source_root / task).glob("*/*/*.hdf5") if path.name in {"trajectory.hdf5", "episode.hdf5"}
    )
    if len({path.parent for path in sources}) != len(sources):
        raise ValueError(f"Multiple recordings in one episode directory for {task}")
    if not sources:
        raise ValueError(f"No source files for {task}")
    if max_episodes:
        sources = sources[:max_episodes]
    roots = (dest_root,) if fallback_output is None else (dest_root, fallback_output)
    existing = [root / task for root in roots if (root / task).exists()]
    if len(existing) > 1:
        raise FileExistsError(f"Task exists in both storage locations: {task}")
    if existing:
        dest = existing[0]
        info = json.loads((dest / "meta/info.json").read_text())
        records = [json.loads(line) for line in (dest / "episode_sources.jsonl").read_text().splitlines()]
        if (
            info["robot_type"] == recording.robot
            and all(row.get("use_recorded_instruction", False) == use_recorded_instruction for row in records)
            and [row["source"] for row in records] == [str(p.relative_to(source_root)) for p in sources]
            and len(records) == info["total_episodes"]
            and all(
                row["frames"] == (min(row["source_frames"], max_frames) if max_frames else row["source_frames"])
                for row in records
            )
            and sum(row["frames"] for row in records) == info["total_frames"]
        ):
            return {
                "task": task,
                "status": "existing",
                "episodes": len(records),
                "frames": info["total_frames"],
                "output": str(dest),
            }
        raise FileExistsError(f"Existing output has different coverage: {dest}")

    print(f"START {task} {len(sources)} episodes", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"{task}-", dir=scratch) as tmp:
        work = Path(tmp)
        root = work / "dataset"
        features = {
            key: {"dtype": "image", "shape": SHAPE, "names": ["height", "width", "channel"]}
            for key in recording.cameras
        }
        features.update(
            {
                key: {"dtype": "float32", "shape": (len(recording.joints),), "names": recording.joints}
                for key in ("state", "actions")
            }
        )
        dataset = LeRobotDataset.create(
            repo_id=f"{dest_root.name}/{task}",
            root=root,
            fps=FPS,
            robot_type=recording.robot,
            features=features,
            use_videos=False,
            image_writer_threads=3,
        )
        records = []
        read_s = source_bytes = 0
        try:
            for i, source in enumerate(sources):
                source_bytes += source.stat().st_size
                local = source
                if stage_input:
                    local = work / "input.hdf5"
                    shutil.copyfile(source, local)
                scene = source.parent.parent.name
                with h5py.File(local, "r") as hdf:
                    number, seed, n, columns = inspect_episode(hdf, source, recording)
                    count = min(n, max_frames) if max_frames else n
                    label = f"__PENDING__/{task}/{scene}/{source.parent.name}"
                    original = hdf.attrs.get("instruction")
                    if isinstance(original, bytes):
                        original = original.decode("utf-8")
                    if use_recorded_instruction:
                        label = (original or "").strip()
                        if not label or label.startswith("__PENDING__"):
                            raise ValueError(f"Missing recorded instruction: {source}")
                    state = hdf["observations/qpos"][:count, :][:, columns].astype(np.float32)
                    action = hdf["action"][:count, :][:, columns].astype(np.float32)
                    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(action)):
                        raise ValueError(f"Nonfinite state or action: {source}")
                    for begin in range(0, count, 16):
                        end = min(begin + 16, count)
                        read_start = time.monotonic()
                        images = {
                            name: hdf[f"observations/images/{camera}"][begin:end]
                            for name, camera in recording.cameras.items()
                        }
                        read_s += time.monotonic() - read_start
                        for j in range(end - begin):
                            frame = {name: pixels[j] for name, pixels in images.items()}
                            frame.update(state=state[begin + j], actions=action[begin + j], task=label)
                            dataset.add_frame(frame)
                    record = {
                        "task_id": task,
                        "scene": scene,
                        "source_episode": number,
                        "seed": seed,
                        "source": str(source.relative_to(source_root)),
                        "episode_index": i,
                        "frames": count,
                        "source_frames": n,
                        "truncated": count < n,
                        "placeholder": None if use_recorded_instruction else label,
                        "use_recorded_instruction": use_recorded_instruction,
                        "label": label,
                        "recorded_instruction": original,
                    }
                dataset.save_episode()
                record["task_index"] = dataset.meta.get_task_index(label)
                records.append(record)
                # The writer appends to the in-memory table on save. Each episode
                # is already on disk, so release that table before the next save.
                dataset.hf_dataset = dataset.create_hf_dataset()
                with (root / "episode_sources.jsonl").open("a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                if len(records) == 1 or len(records) % 5 == 0 or len(records) == len(sources):
                    frames = sum(row["frames"] for row in records)
                    print(
                        f"PROGRESS {task} {len(records)}/{len(sources)} {time.monotonic() - t0:.1f}s "
                        f"frames={frames} source_bytes={source_bytes} hdf5_rgb_read_s={read_s:.1f}",
                        flush=True,
                    )
        finally:
            dataset.stop_image_writer()

        count = sum(r["frames"] for r in records)
        if dataset.meta.total_frames != count or dataset.meta.total_episodes != len(records):
            raise RuntimeError(f"Dataset metadata count mismatch: {task}")
        for row in records:
            path = root / dataset.meta.get_data_file_path(row["episode_index"])
            with pq.ParquetFile(path) as parquet:
                indices = parquet.read(columns=["episode_index", "frame_index", "task_index", "timestamp"])
            if indices.num_rows != row["frames"]:
                raise RuntimeError(f"Parquet row count mismatch: {row['source']}")
            np.testing.assert_array_equal(indices["episode_index"].to_numpy(), row["episode_index"])
            np.testing.assert_array_equal(indices["frame_index"].to_numpy(), np.arange(row["frames"]))
            np.testing.assert_array_equal(indices["task_index"].to_numpy(), row["task_index"])
            np.testing.assert_allclose(
                indices["timestamp"].to_numpy(), np.arange(row["frames"]) / FPS, atol=1e-4, rtol=0
            )

        # Check image decoding and prompts through LeRobot without creating a
        # second, full-size Arrow cache of every RGB frame in the task.
        boundary = [records[0], records[-1]] if len(records) > 1 else records
        check = LeRobotDataset(
            f"{dest_root.name}/{task}", root=root, episodes=[row["episode_index"] for row in boundary]
        )
        if len(check) != sum(row["frames"] for row in boundary):
            raise RuntimeError(f"Dataset readback count mismatch: {task}")
        for row, frame in ((records[0], 0), (records[-1], len(check) - 1)):
            sample = check[frame]
            if int(sample["episode_index"]) != row["episode_index"] or sample["task"] != row["label"]:
                raise RuntimeError(f"Dataset readback mapping mismatch: {task}/{row['source']}")
        dest, output_bytes, publish_s = publish_task(
            root, task, dest_root, fallback_output, publish_ledger, primary_cap_bytes
        )
        return {
            "task": task,
            "status": "complete",
            "episodes": len(records),
            "frames": count,
            "seconds": round(time.monotonic() - t0, 2),
            "source_bytes": source_bytes,
            "hdf5_rgb_read_s": round(read_s, 2),
            "output_bytes": output_bytes,
            "publish_s": round(publish_s, 2),
            "output": str(dest),
        }


def main(recording=PANDA):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Dataset namespace folder")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--use-recorded-instruction", action="store_true", help="Use audited HDF5 instructions")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--max-episodes", type=int, default=0, help="Pilot only; 0 means all")
    parser.add_argument("--max-frames", type=int, default=0, help="Pilot only; 0 means all")
    parser.add_argument("--stage-input", action="store_true", help="Copy each HDF5 to local scratch before reading")
    parser.add_argument("--fallback-output", type=Path)
    parser.add_argument("--publish-ledger", type=Path)
    parser.add_argument("--primary-cap-bytes", type=int, default=6_000_000_000_000)
    args = parser.parse_args()
    if bool(args.fallback_output) != bool(args.publish_ledger) or args.primary_cap_bytes <= 0:
        parser.error("Specify both fallback output and shared publication ledger, with a positive cap")
    if args.fallback_output and args.output.resolve() == args.fallback_output.resolve():
        parser.error("Primary and fallback output must be different")
    if args.workers < 1 or min(args.max_episodes, args.max_frames) < 0:
        parser.error("Invalid worker or pilot limit")
    task_ids = args.tasks or sorted(p.name for p in args.source.iterdir() if p.is_dir() and not p.name.startswith("_"))
    tasks = [name for name in dict.fromkeys(task_ids) if name not in args.exclude]
    if not tasks or any(not re.fullmatch(r"[A-Z0-9-]+", name) for name in tasks):
        parser.error("No valid task IDs selected")
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    errors = []
    with ProcessPoolExecutor(
        max_workers=min(len(tasks), args.workers), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = {
            pool.submit(
                convert_task,
                name,
                args.source,
                args.output,
                args.scratch,
                args.max_episodes,
                args.max_frames,
                args.stage_input,
                args.fallback_output,
                args.publish_ledger,
                args.primary_cap_bytes,
                recording=recording,
                use_recorded_instruction=args.use_recorded_instruction,
            ): name
            for name in tasks
        }
        for job in as_completed(jobs):
            try:
                print(json.dumps(job.result()), flush=True)
            except Exception as exc:
                result = {"task": jobs[job], "status": "error", "error": repr(exc)}
                errors.append(result)
                print(json.dumps(result), flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} task(s) failed; see preceding results")


if __name__ == "__main__":
    main()
