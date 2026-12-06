#!/usr/bin/env python3
"""Run standard VGGT tasks with 110-frame Bonn inputs and unchanged result keys."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from run_vggt4d_pilot_tree import build_pilot_tasks, image_files
from run_vggt4d_tree import Scene, Task

MAX_IMAGES_PER_INFERENCE = 275
WINDOW_OVERLAP = 25
RESOLUTION = 518
MODEL_ID = "facebook/VGGT-1B"
MODEL_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
SETTINGS = {
    "model": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "resolution": RESOLUTION,
    "window_size": MAX_IMAGES_PER_INFERENCE,
    "window_overlap": WINDOW_OVERLAP,
    "outputs": ["camera_pose", "depth"],
}


def use_short_bonn_inputs(tasks: list[Task], team: Path) -> list[Task]:
    short_bonn_root = team / "data" / "long_bonn_s1" / "rgbd_bonn_dataset"
    remapped = []
    for task in tasks:
        if task.output_key != "data/bonn":
            remapped.append(task)
            continue

        scenes = []
        for scene in task.scenes:
            image_dir = short_bonn_root / scene.name / "rgb_110"
            files = image_files(image_dir)
            if len(files) != 110:
                raise ValueError(
                    f"Expected 110 short Bonn images for {scene.name} at {image_dir}, "
                    f"found {len(files)}"
                )
            scenes.append(Scene(scene.name, image_dir))
        remapped.append(Task(task.output_key, tuple(scenes)))
    return remapped


def reset_gpu_peak(device: torch.device) -> None:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)


def report_memory(label: str, device: torch.device) -> None:
    status = Path("/proc/self/status").read_text().splitlines()
    cpu_memory = {
        line.split(":", 1)[0]: line.split(":", 1)[1].strip()
        for line in status
        if line.startswith(("VmRSS:", "VmHWM:"))
    }
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device) / (1024**3)
    peak_allocated = torch.cuda.max_memory_allocated(device) / (1024**3)
    reserved = torch.cuda.memory_reserved(device) / (1024**3)
    peak_reserved = torch.cuda.max_memory_reserved(device) / (1024**3)
    print(
        f"Memory {label}: "
        f"RSS={cpu_memory.get('VmRSS', 'n/a')}, "
        f"HWM={cpu_memory.get('VmHWM', 'n/a')}, "
        f"GPU allocated={allocated:.2f} GiB (peak {peak_allocated:.2f}), "
        f"reserved={reserved:.2f} GiB (peak {peak_reserved:.2f})",
        flush=True,
    )


def overlapping_windows(image_count: int) -> list[tuple[int, int]]:
    if image_count <= 0:
        raise ValueError("image_count must be positive")
    if image_count <= MAX_IMAGES_PER_INFERENCE:
        return [(0, image_count)]

    count = math.ceil(
        (image_count - WINDOW_OVERLAP)
        / (MAX_IMAGES_PER_INFERENCE - WINDOW_OVERLAP)
    )
    covered_length = image_count + WINDOW_OVERLAP * (count - 1)
    base_size, remainder = divmod(covered_length, count)
    windows = []
    start = 0
    for index in range(count):
        end = start + base_size + (index < remainder)
        windows.append((start, end))
        start = end - WINDOW_OVERLAP
    if windows[-1][1] != image_count or any(
        end - start > MAX_IMAGES_PER_INFERENCE for start, end in windows
    ):
        raise RuntimeError(f"Invalid window plan for {image_count} frames")
    return windows


def expected_chunks(files: list[Path]) -> list[dict[str, object]]:
    chunks = []
    for index, (start, end) in enumerate(overlapping_windows(len(files))):
        chunks.append(
            {
                "start": start,
                "end": end,
                "directory": f"chunks/{start:06d}_{end:06d}",
                "overlap_with_previous": 0 if index == 0 else WINDOW_OVERLAP,
                "source_frames": [path.name for path in files[start:end]],
            }
        )
    return chunks


def chunk_is_complete(directory: Path, expected: int) -> bool:
    try:
        trajectory = np.loadtxt(directory / "pred_traj.txt", ndmin=2)
        intrinsics = np.loadtxt(directory / "pred_intrinsics.txt", ndmin=2)
    except (OSError, ValueError):
        return False
    return (
        trajectory.shape == (expected, 8)
        and intrinsics.shape == (expected, 9)
        and all((directory / f"frame_{index:04d}.npy").is_file() for index in range(expected))
    )


def scene_manifest_matches(scene_output: Path, files: list[Path]) -> bool:
    try:
        manifest = json.loads((scene_output / ".vggt_chunks.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("settings") == SETTINGS
        and manifest.get("image_count") == len(files)
        and manifest.get("chunks") == expected_chunks(files)
    )


def scene_is_complete(scene_output: Path, files: list[Path]) -> bool:
    if not scene_manifest_matches(scene_output, files):
        return False
    for chunk in expected_chunks(files):
        start, end = int(chunk["start"]), int(chunk["end"])
        if not chunk_is_complete(scene_output / str(chunk["directory"]), end - start):
            return False
    return True


def save_predictions(
    model: torch.nn.Module,
    image_paths: list[Path],
    output_dir: Path,
    device: torch.device,
    label: str,
    load_and_preprocess_images,
    pose_encoding_to_extri_intri,
) -> None:
    reset_gpu_peak(device)
    images = load_and_preprocess_images(
        [str(path) for path in image_paths],
        target_size=RESOLUTION,
    )
    report_memory(f"{label} after input load", device)
    gpu_images = images.to(device, non_blocking=True)
    report_memory(f"{label} after GPU transfer", device)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
        predictions = model(gpu_images)
    report_memory(f"{label} after model inference", device)

    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        predictions["pose_enc"], gpu_images.shape[-2:]
    )
    world_to_camera = torch.eye(4, device=device).expand(
        extrinsics.shape[1], 4, 4
    ).clone()
    world_to_camera[:, :3, :4] = extrinsics[0]
    camera_to_world = torch.linalg.inv(world_to_camera).float().cpu().numpy()
    intrinsic_array = intrinsics[0].float().cpu().numpy()
    depth_maps = predictions["depth"][0, ..., 0].float().cpu().numpy()
    predictions.pop("images", None)
    report_memory(f"{label} after output conversion", device)

    rotations = Rotation.from_matrix(camera_to_world[:, :3, :3]).as_quat()
    poses = np.column_stack(
        (
            camera_to_world[:, :3, 3],
            rotations[:, 3],
            rotations[:, 0],
            rotations[:, 1],
            rotations[:, 2],
        )
    )
    trajectory = np.column_stack((np.arange(len(image_paths), dtype=float), poses))
    np.savetxt(output_dir / "pred_traj.txt", trajectory, fmt="%.9f")
    np.savetxt(output_dir / "pred_intrinsics.txt", intrinsic_array.reshape(len(image_paths), 9))
    for index, depth in enumerate(depth_maps):
        np.save(output_dir / f"frame_{index:04d}.npy", depth)

    del (
        predictions,
        gpu_images,
        images,
        extrinsics,
        intrinsics,
        world_to_camera,
        camera_to_world,
        intrinsic_array,
        depth_maps,
        rotations,
        poses,
        trajectory,
        depth,
    )
    torch.cuda.empty_cache()
    report_memory(f"{label} after output save and cleanup", device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--count", action="store_true")
    group.add_argument("--list", action="store_true")
    group.add_argument("--task-id", type=int)
    parser.add_argument(
        "--phase",
        choices=("MainShortSequences", "samhtw", "remaining"),
        required=True,
        help="samhtw is accepted as a compatibility alias for already-submitted jobs",
    )
    args = parser.parse_args()

    team = Path(os.environ["TEAM"]).resolve()
    aug_data = Path(os.environ["AUG_DATA"]).resolve()
    tasks = use_short_bonn_inputs(build_pilot_tasks(team, aug_data, args.phase), team)
    if args.count:
        print(len(tasks))
        return
    if args.list:
        for task_id, task in enumerate(tasks):
            scenes = ",".join(
                f"{scene.name}:{len(image_files(scene.image_dir))}" for scene in task.scenes
            )
            print(f"{task_id}\t{task.output_key}\t{scenes}")
        return
    if args.task_id is None or not 0 <= args.task_id < len(tasks):
        raise IndexError(f"Task ID {args.task_id} outside 0..{len(tasks) - 1}")

    output_root = Path(os.environ["OUT"]).resolve() / "vggt_baseline" / "overlap275_25_518"
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root = Path(os.environ["OUT"]).resolve() / "vggt_baseline" / "hf_home"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    repo = team / "ylhunter" / "VGGT4D"
    if not (repo / "vggt" / "models" / "vggt.py").is_file():
        raise FileNotFoundError(f"Standard VGGT implementation not found under {repo / 'vggt'}")
    sys.path.insert(0, str(repo))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The VGGT baseline run requires a CUDA GPU")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    print(f"Loading {MODEL_ID} through {repo / 'vggt'} onto {torch.cuda.get_device_name(device)}", flush=True)
    model = VGGT.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
    )
    model.point_head = None
    model.track_head = None
    model.eval().to(device)
    reset_gpu_peak(device)
    report_memory("after model load", device)

    task = tasks[args.task_id]
    print(
        f"VGGT task {args.task_id} ({args.phase}): {task.output_key}; "
        f"{len(task.scenes)} sequences; settings={SETTINGS}",
        flush=True,
    )
    for scene in task.scenes:
        files = image_files(scene.image_dir)
        scene_output = output_root / task.output_key / scene.name
        if scene_is_complete(scene_output, files):
            print(f"Skipping complete scene {scene.name}", flush=True)
            continue

        chunks = expected_chunks(files)
        if not scene_manifest_matches(scene_output, files):
            if scene_output.exists():
                shutil.rmtree(scene_output)
            scene_output.mkdir(parents=True)
            (scene_output / ".vggt_chunks.json").write_text(
                json.dumps(
                    {"image_count": len(files), "settings": SETTINGS, "chunks": chunks},
                    indent=2,
                )
                + "\n"
            )

        for chunk_index, chunk in enumerate(chunks):
            start, end = int(chunk["start"]), int(chunk["end"])
            chunk_output = scene_output / str(chunk["directory"])
            if chunk_is_complete(chunk_output, end - start):
                continue
            if chunk_output.exists():
                shutil.rmtree(chunk_output)
            chunk_output.mkdir(parents=True)
            print(
                f"Inferencing {scene.name} window {chunk_index + 1}/{len(chunks)} "
                f"[{start}:{end}]",
                flush=True,
            )
            window_label = (
                f"sequence={scene.name} window={chunk_index + 1}/{len(chunks)} "
                f"frames=[{start}:{end}]"
            )
            save_predictions(
                model,
                files[start:end],
                chunk_output,
                device,
                window_label,
                load_and_preprocess_images,
                pose_encoding_to_extri_intri,
            )

        if not scene_is_complete(scene_output, files):
            raise RuntimeError(f"Incomplete VGGT baseline predictions for {scene_output}")
        print(f"Completed {scene.name}: {len(files)} frames in {len(chunks)} windows", flush=True)


if __name__ == "__main__":
    main()
