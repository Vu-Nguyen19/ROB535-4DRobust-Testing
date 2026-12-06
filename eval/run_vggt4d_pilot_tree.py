#!/usr/bin/env python3
"""Rerun long VGGT4D sequences with pilot memory settings and overlapping windows."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from run_vggt4d_tree import (
    Scene,
    Task,
    build_tasks,
    image_files,
)

MAX_IMAGES_PER_INFERENCE = 275
WINDOW_OVERLAP = 25
RESOLUTION = 518
SETTINGS = {
    "resolution": RESOLUTION,
    "disable_point_head": True,
    "skip_world_points": True,
    "skip_image_cache": True,
    "window_size": MAX_IMAGES_PER_INFERENCE,
    "window_overlap": WINDOW_OVERLAP,
}


@dataclass(frozen=True)
class Window:
    start: int
    end: int


def overlapping_windows(
    image_count: int,
    *,
    max_size: int = MAX_IMAGES_PER_INFERENCE,
    overlap: int = WINDOW_OVERLAP,
) -> list[Window]:
    if image_count <= 0:
        raise ValueError("image_count must be positive")
    if max_size <= overlap or overlap < 0:
        raise ValueError("max_size must exceed a non-negative overlap")
    if image_count <= max_size:
        return [Window(0, image_count)]

    count = math.ceil((image_count - overlap) / (max_size - overlap))
    covered_length = image_count + overlap * (count - 1)
    base_size, remainder = divmod(covered_length, count)
    windows = []
    start = 0
    for index in range(count):
        size = base_size + (index < remainder)
        end = start + size
        windows.append(Window(start, end))
        start = end - overlap

    if windows[-1].end != image_count or any(
        window.end - window.start > max_size for window in windows
    ):
        raise RuntimeError(f"Invalid overlapping window plan for {image_count} frames")
    return windows


def main_short_sequence_names(team: Path) -> dict[str, set[str]]:
    data = team / "samhtw" / "4drobust" / "eval_roots" / "original" / "data"
    names: dict[str, set[str]] = {dataset: set() for dataset in ("bonn", "sintel", "tum")}

    bonn_root = data / "bonn" / "rgbd_bonn_dataset"
    names["bonn"] = {
        path.name
        for path in bonn_root.iterdir()
        if path.is_dir() and (path / "rgb_110").is_dir()
    }

    sintel_root = data / "sintel" / "training" / "final"
    names["sintel"] = {
        path.name for path in sintel_root.iterdir() if path.is_dir()
    }

    tum_root = data / "tum"
    names["tum"] = {
        path.name
        for path in tum_root.iterdir()
        if path.is_dir() and (path / "rgb_90").is_dir()
    }

    expected_counts = {"bonn": 5, "sintel": 14, "tum": 8}
    if any(len(names[dataset]) != count for dataset, count in expected_counts.items()):
        raise RuntimeError(
            f"Expected MainShortSequences scene counts {expected_counts}, found "
            f"{ {dataset: len(scene_names) for dataset, scene_names in names.items()} } "
            f"under {data}"
        )
    return names


def scene_matches_main_short_sequences(
    scene: Scene, dataset: str, scene_names: dict[str, set[str]]
) -> bool:
    scene_name = scene.name
    if "__" in scene_name:
        scene_name = scene_name.split("__", maxsplit=1)[1]
        if dataset == "bonn":
            scene_name = f"rgbd_bonn_{scene_name}"
    return scene_name in scene_names[dataset]


def scene_is_main_short_sequences_task(
    task: Task, scene: Scene, scene_names: dict[str, set[str]]
) -> bool:
    parts = task.output_key.split("/")
    if parts[0] == "data":
        if len(parts) != 2 or parts[1] not in scene_names:
            return False
        return scene_matches_main_short_sequences(scene, parts[1], scene_names)

    if parts[0] != "corrupt" or len(parts) != 3 or parts[2] not in scene_names:
        return False
    return scene_matches_main_short_sequences(scene, parts[2], scene_names)


def build_pilot_tasks(
    team: Path, aug_data: Path, phase: str
) -> list[Task]:
    if phase == "samhtw":
        phase = "MainShortSequences"
    if phase not in ("MainShortSequences", "remaining"):
        raise ValueError(f"Unknown pilot phase: {phase}")

    scene_names = main_short_sequence_names(team)
    tasks = []
    for task in build_tasks(team, aug_data):
        selected_scenes = {
            scene
            for scene in task.scenes
            if scene_is_main_short_sequences_task(task, scene, scene_names)
        }
        scenes = tuple(
            scene
            for scene in task.scenes
            if (scene in selected_scenes) == (phase == "MainShortSequences")
            and len(image_files(scene.image_dir)) > 50
        )
        if scenes:
            tasks.append(Task(task.output_key, scenes))
    return tasks


def chunk_is_complete(directory: Path, expected: int) -> bool:
    try:
        with (directory / "pred_traj.txt").open() as trajectory:
            pose_count = sum(1 for line in trajectory if line.strip())
    except OSError:
        return False
    return (
        pose_count == expected
        and len(list(directory.glob("frame_*.npy"))) == expected
        and len(list(directory.glob("dynamic_mask_*.png"))) == expected
        and (directory / "pred_intrinsics.txt").is_file()
    )


def scene_is_complete(
    output_dir: Path, expected_images: list[Path], windows: list[Window]
) -> bool:
    manifest_path = output_dir / ".pilot_chunks.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["image_count"] != len(expected_images)
            or manifest["settings"] != SETTINGS
            or len(manifest["chunks"]) != len(windows)
        ):
            return False
        for chunk, window in zip(manifest["chunks"], windows):
            if (
                chunk["start"] != window.start
                or chunk["end"] != window.end
                or chunk["source_frames"] != [
                    path.name for path in expected_images[window.start:window.end]
                ]
                or not chunk_is_complete(output_dir / chunk["directory"], window.end - window.start)
            ):
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False


def run_window(
    *,
    python: Path,
    demo: Path,
    repo: Path,
    input_dir: Path,
    prediction_dir: Path,
    scene_name: str,
    files: list[Path],
    output_dir: Path,
    env: dict[str, str],
) -> None:
    staged_scene = input_dir / scene_name
    staged_scene.mkdir(parents=True)
    for image in files:
        (staged_scene / image.name).symlink_to(image.resolve())

    subprocess.run(
        [
            str(python),
            str(demo),
            "--input_dir",
            str(input_dir),
            "--output_dir",
            str(prediction_dir),
            "--resolution",
            str(RESOLUTION),
            "--disable-point-head",
            "--skip-world-points",
            "--skip-image-cache",
            "--profile-memory",
        ],
        cwd=repo,
        env=env,
        check=True,
    )
    inferred = prediction_dir / scene_name
    if not chunk_is_complete(inferred, len(files)):
        raise RuntimeError(f"Incomplete VGGT4D output for inference window {scene_name}")
    shutil.copytree(inferred, output_dir)
    shutil.rmtree(prediction_dir)
    shutil.rmtree(input_dir)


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
    tasks = build_pilot_tasks(team, aug_data, args.phase)
    if args.count:
        print(len(tasks))
        return
    if args.list:
        for task_id, task in enumerate(tasks):
            counts = ",".join(
                f"{scene.name}:{len(image_files(scene.image_dir))}" for scene in task.scenes
            )
            print(f"{task_id}\t{task.output_key}\t{counts}")
        return
    if args.task_id < 0 or args.task_id >= len(tasks):
        raise IndexError(f"Task ID {args.task_id} outside 0..{len(tasks) - 1}")

    task = tasks[args.task_id]
    output_root = Path(os.environ["OUT"]).resolve() / "vggt4d_pilot_reruns" / "overlap275_25_518"
    output_key = output_root / task.output_key
    output_key.mkdir(parents=True, exist_ok=True)

    repo = team / "ylhunter" / "VGGT4D"
    demo = repo / "demo_vggt4d.py"
    python = Path(os.environ["VGGT4D_ENV"]) / "bin" / "python"
    if not demo.is_file() or not python.is_file():
        raise FileNotFoundError(f"Missing pilot entrypoint or Python environment: {demo}, {python}")

    stage_root = Path(os.environ.get("SLURM_TMPDIR", f"/tmp/{os.environ['USER']}"))
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "local"))
    stage_dir = stage_root / "vggt4d_pilot_overlap" / job_id / str(args.task_id)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)

    runtime_home = output_root / ".runtime_home"
    runtime_home.mkdir(parents=True, exist_ok=True)
    demo_env = os.environ.copy()
    demo_env["HOME"] = str(runtime_home)
    demo_env.pop("DISPLAY", None)
    print(
        f"Pilot task {args.task_id} ({args.phase}): {task.output_key}, "
        f"{len(task.scenes)} sequences; settings={SETTINGS}",
        flush=True,
    )

    for scene in task.scenes:
        files = image_files(scene.image_dir)
        windows = overlapping_windows(len(files))
        scene_output = output_key / scene.name
        if scene_is_complete(scene_output, files, windows):
            print(f"Skipping complete scene {scene.name}", flush=True)
            continue

        scene_output.mkdir(parents=True, exist_ok=True)
        chunk_metadata = []
        for window_index, window in enumerate(windows):
            source_frames = files[window.start:window.end]
            chunk_name = f"chunks/{window.start:06d}_{window.end:06d}"
            if len(windows) == 1:
                chunk_name = "."
            chunk_output = scene_output if chunk_name == "." else scene_output / chunk_name
            if not chunk_is_complete(chunk_output, len(source_frames)):
                if chunk_output.exists() and (chunk_name != "." or len(windows) == 1):
                    shutil.rmtree(chunk_output)
                chunk_output.parent.mkdir(parents=True, exist_ok=True)
                stage_dir.mkdir(parents=True, exist_ok=True)
                run_window(
                    python=python,
                    demo=demo,
                    repo=repo,
                    input_dir=stage_dir / "input",
                    prediction_dir=stage_dir / "predictions",
                    scene_name=f"window_{window_index:04d}",
                    files=source_frames,
                    output_dir=chunk_output,
                    env=demo_env,
                )
            chunk_metadata.append(
                {
                    "start": window.start,
                    "end": window.end,
                    "directory": chunk_name,
                    "image_count": len(source_frames),
                    "overlap_with_previous": 0 if window_index == 0 else WINDOW_OVERLAP,
                    "source_frames": [path.name for path in source_frames],
                }
            )

        (scene_output / ".pilot_chunks.json").write_text(
            json.dumps(
                {
                    "image_count": len(files),
                    "settings": SETTINGS,
                    "chunks": chunk_metadata,
                },
                indent=2,
            ) + "\n"
        )
        if not scene_is_complete(scene_output, files, windows):
            raise RuntimeError(f"Pilot outputs are incomplete for {scene.name}")
        print(f"Completed {scene.name}: {len(files)} frames in {len(windows)} overlapping windows")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)


if __name__ == "__main__":
    main()
