#!/usr/bin/env python3
"""Build frame-matched tasks shared by the paired VGGT runs."""

from __future__ import annotations

from pathlib import Path

from run_vggt4d_tree import image_files

DATASETS = ("sintel", "bonn", "tum")
EXPECTED_SCENE_COUNTS = {"sintel": 14, "bonn": 5, "tum": 8}
CORRUPTIONS = tuple(
    f"{family}_{level}"
    for family in ("blur", "corrupt", "drop", "lowres", "mask", "noise")
    for level in (1, 2, 3)
)
WEATHER = tuple(
    f"{family}_{level}"
    for family in ("fog", "rain", "snow")
    for level in (1, 2, 3)
)


def checked_frames(directory: Path) -> list[str]:
    frames = [path.name for path in image_files(directory)]
    if not frames:
        raise FileNotFoundError(f"No images in {directory}")
    return frames


def validate_frames(clean: list[str], altered: list[str], *, drop: bool, path: Path) -> None:
    if not altered:
        raise ValueError(f"No altered frames in {path}")
    if drop:
        if not set(altered).issubset(clean):
            raise ValueError(f"Dropped frames are not a subset of clean frames: {path}")
    elif clean != altered:
        raise ValueError(f"Frames do not match the clean sequence: {path}")


def dataset_dir(root: Path, dataset: str) -> Path:
    if dataset == "sintel":
        return root / "data/sintel/training/final"
    if dataset == "bonn":
        return root / "data/bonn/rgbd_bonn_dataset"
    if dataset == "tum":
        return root / "data/tum"
    raise ValueError(f"Unknown dataset: {dataset}")


def image_dir(root: Path, dataset: str, original_name: str) -> Path:
    scene = dataset_dir(root, dataset) / original_name
    if dataset == "bonn":
        return scene / "rgb_110"
    if dataset == "tum":
        return scene / "rgb_all_stride30"
    return scene


def comparison_names(roots: Path) -> dict[str, list[str]]:
    names = {}
    for dataset in DATASETS:
        directory = dataset_dir(roots / "noise_1", dataset)
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing comparison dataset: {directory}")
        names[dataset] = sorted(path.name for path in directory.iterdir() if path.is_dir())
        if len(names[dataset]) != EXPECTED_SCENE_COUNTS[dataset]:
            raise ValueError(f"Expected {EXPECTED_SCENE_COUNTS[dataset]} {dataset} scenes in {directory}, found {len(names[dataset])}")
    return names


def build_tasks(roots: Path) -> list[dict]:
    names = comparison_names(roots)
    tasks = []
    for dataset in DATASETS:
        for original_name in sorted(names[dataset]):
            scene = original_name.removeprefix("rgbd_bonn_") if dataset == "bonn" else original_name
            clean_dir = image_dir(roots / "original", dataset, original_name)
            clean = checked_frames(clean_dir)
            tasks.append({
                "key": f"data/{dataset}/{scene}",
                "image_dir": str(clean_dir),
                "resolved_dir": str(clean_dir.resolve()),
                "frames": clean,
            })
            for kind, conditions in (("corrupt", CORRUPTIONS), ("physics", WEATHER)):
                for condition in conditions:
                    altered_dir = image_dir(roots / condition, dataset, original_name)
                    frames = checked_frames(altered_dir)
                    validate_frames(
                        clean, frames, drop=condition.startswith("drop_"), path=altered_dir
                    )
                    tasks.append({
                        "key": f"{kind}/{condition}/{dataset}/{scene}",
                        "image_dir": str(altered_dir),
                        "resolved_dir": str(altered_dir.resolve()),
                        "frames": frames,
                    })
    return tasks
