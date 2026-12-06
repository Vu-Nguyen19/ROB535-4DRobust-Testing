#!/usr/bin/env python3
"""Stitch overlapping pilot windows and score MainShortSequences.

Use --allow-incomplete to summarize only completed sequences while the array runs.
Use --reuse-stitched to rescore already stitched sequences without rebuilding them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from run_vggt4d_pilot_tree import (
    SETTINGS,
    build_pilot_tasks,
    image_files,
    overlapping_windows,
    scene_is_complete,
)

METRICS = (
    ("ATE", "pose"),
    ("RPE_t", "pose"),
    ("RPE_r", "pose"),
    ("AbsRel", "depth"),
    ("d1.25", "depth"),
)


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Expected matching N x 3 point arrays, got {source.shape} and {target.shape}")
    if source.shape[0] < 3:
        raise ValueError("At least three overlapping poses are required for Sim(3) alignment")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    variance = np.square(source_centered).sum() / source.shape[0]
    if variance <= 1e-10:
        raise ValueError("Overlap camera centers have insufficient motion for Sim(3) alignment")

    covariance = source_centered.T @ target_centered / source.shape[0]
    left, singular_values, right = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(right.T @ left.T) < 0:
        correction[-1, -1] = -1
    rotation = right.T @ correction @ left.T
    scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid scale estimated from overlapping poses: {scale}")
    translation = target_mean - scale * rotation @ source_mean
    residual = (scale * (rotation @ source.T).T + translation) - target
    rmse = float(np.sqrt(np.mean(np.sum(np.square(residual), axis=1))))
    return scale, rotation, translation, rmse


def result_identity(output_key: str, scene_name: str) -> tuple[str, str, str]:
    parts = output_key.split("/")
    if parts[0] == "data":
        condition, dataset = "original", parts[1]
        sequence = scene_name
        if dataset == "bonn":
            sequence = sequence.removeprefix("rgbd_bonn_")
    elif parts[0] == "corrupt":
        condition, dataset = parts[1], parts[2]
        prefix = f"{dataset}__"
        if scene_name.startswith(prefix):
            sequence = scene_name[len(prefix):]
        else:
            raise ValueError(f"Unexpected corrupted sequence name {scene_name!r} in {output_key}")
    else:
        raise ValueError(f"Not a MainShortSequences dataset: {output_key}")
    return condition, dataset, sequence


def stitch_sequence(scene_output: Path, merged_output: Path, image_dir: Path) -> dict[str, object]:
    files = image_files(image_dir)
    windows = overlapping_windows(len(files))
    if not scene_is_complete(scene_output, files, windows):
        raise RuntimeError(f"Pilot chunks are incomplete: {scene_output}")

    manifest = json.loads((scene_output / ".pilot_chunks.json").read_text())
    if manifest["settings"] != SETTINGS:
        raise RuntimeError(f"Unexpected pilot settings in {scene_output}")

    count = len(files)
    positions = np.full((count, 3), np.nan, dtype=np.float64)
    quaternions = np.full((count, 4), np.nan, dtype=np.float64)
    seen = np.zeros(count, dtype=bool)
    depth_sources: list[Path | None] = [None] * count
    alignments = []

    for chunk_index, chunk in enumerate(manifest["chunks"]):
        start, end = int(chunk["start"]), int(chunk["end"])
        chunk_dir = scene_output / chunk["directory"]
        rows = np.loadtxt(chunk_dir / "pred_traj.txt", ndmin=2)
        if rows.shape != (end - start, 8):
            raise RuntimeError(
                f"Expected {(end - start, 8)} pose values in {chunk_dir}, got {rows.shape}"
            )

        local_positions = rows[:, 1:4]
        local_rotations = Rotation.from_quat(rows[:, [5, 6, 7, 4]])
        overlap = int(chunk["overlap_with_previous"])
        if chunk_index == 0:
            scale, rotation_matrix, translation, rmse = 1.0, np.eye(3), np.zeros(3), 0.0
        else:
            shared_indices = np.arange(start, start + overlap)
            if overlap < 3 or not seen[shared_indices].all():
                raise RuntimeError(f"Missing or insufficient shared frames before chunk {chunk_index}")
            scale, rotation_matrix, translation, rmse = fit_similarity(
                local_positions[:overlap], positions[shared_indices]
            )
        aligned_positions = scale * (rotation_matrix @ local_positions.T).T + translation
        aligned_rotations = Rotation.from_matrix(rotation_matrix) * local_rotations
        aligned_quaternions = aligned_rotations.as_quat()[:, [3, 0, 1, 2]]

        for local_index, source_index in enumerate(range(start, end)):
            depth_path = chunk_dir / f"frame_{local_index:04d}.npy"
            if not depth_path.is_file():
                raise FileNotFoundError(depth_path)
            if seen[source_index]:
                continue
            positions[source_index] = aligned_positions[local_index]
            quaternions[source_index] = aligned_quaternions[local_index]
            depth_sources[source_index] = depth_path
            seen[source_index] = True
        alignments.append(
            {
                "chunk": chunk_index,
                "scale": scale,
                "translation_rmse": rmse,
                "overlap": overlap,
            }
        )

    if not seen.all() or any(source is None for source in depth_sources):
        raise RuntimeError(f"Stitching left missing frames in {scene_output}")
    merged_output.mkdir(parents=True, exist_ok=True)
    trajectory = np.column_stack((np.arange(count, dtype=float), positions, quaternions))
    np.savetxt(merged_output / "pred_traj.txt", trajectory, fmt="%.9f")
    for source_index, source in enumerate(depth_sources):
        destination = merged_output / f"frame_{source_index:04d}.npy"
        if destination.is_symlink() or destination.exists():
            destination.unlink()
        destination.symlink_to(source.resolve())

    result = {
        "image_count": count,
        "settings": SETTINGS,
        "depth_overlap_policy": "keep the first window's prediction for duplicated frames",
        "pose_alignment": "sequential Sim(3) fit on shared camera centers; keep first pose in overlaps",
        "alignments": alignments,
    }
    (merged_output / ".pilot_merge.json").write_text(json.dumps(result, indent=2) + "\n")
    merged_trajectory = np.loadtxt(merged_output / "pred_traj.txt", ndmin=2)
    merged_depths = list(merged_output.glob("frame_*.npy"))
    if (
        merged_trajectory.shape != (count, 8)
        or len(merged_depths) != count
        or any(not depth.is_file() for depth in merged_depths)
    ):
        raise RuntimeError(f"Stitched outputs are incomplete in {merged_output}")
    return result


def metric_data(dataset_dir: Path) -> dict[str, dict[str, object]]:
    per_sequence: dict[str, dict[str, object]] = {}
    pose_file = dataset_dir / "pose_metrics.json"
    if pose_file.is_file():
        for sequence, metrics in json.loads(pose_file.read_text())["per_sequence"].items():
            if "ATE" in metrics:
                per_sequence.setdefault(sequence, {}).update(
                    ATE=metrics["ATE"],
                    RPE_t=metrics["RPE_trans"],
                    RPE_r=metrics["RPE_rot"],
                )
    depth_file = dataset_dir / "video_depth_scale_shift.json"
    if depth_file.is_file():
        for sequence, metrics in json.loads(depth_file.read_text())["per_sequence"].items():
            per_sequence.setdefault(sequence, {}).update(
                AbsRel=metrics["Abs Rel"],
                **{"d1.25": metrics["δ < 1.25"]},
                _w=metrics.get("valid_pixels", 1),
            )
    return per_sequence


def aggregate(per_sequence: dict[str, dict[str, object]], sequences: list[str], key: str) -> float | None:
    values = [
        (float(per_sequence[sequence][key]), float(per_sequence[sequence].get("_w", 1)))
        for sequence in sequences
        if sequence in per_sequence and key in per_sequence[sequence]
    ]
    if not values:
        return None
    if key in ("AbsRel", "d1.25"):
        return sum(value * weight for value, weight in values) / sum(weight for _, weight in values)
    return sum(value for value, _ in values) / len(values)


def write_summaries(evaluation_root: Path) -> None:
    metric_sets = {}
    for dataset_dir in evaluation_root.glob("*/*"):
        if dataset_dir.is_dir():
            condition, dataset = dataset_dir.parent.name, dataset_dir.name
            metrics = metric_data(dataset_dir)
            if metrics:
                metric_sets[(condition, dataset)] = metrics
    if not metric_sets:
        raise RuntimeError(f"No pose/depth metrics found under {evaluation_root}")

    rows = []
    sequence_rows = []
    for (condition, dataset), current in sorted(metric_sets.items()):
        sequences = sorted(current)
        baseline = metric_sets.get(("original", dataset), {})
        row: dict[str, object] = {
            "model": "vggt4d_pilot_overlap275_25_518",
            "dataset": dataset,
            "condition": condition,
            "n_seq": len(sequences),
        }
        for metric, _ in METRICS:
            value = aggregate(current, sequences, metric)
            base_value = aggregate(baseline, sequences, metric) if baseline else None
            row[metric] = value
            row[f"{metric}_ratio"] = (
                value / base_value if value is not None and base_value not in (None, 0) else None
            )
        rows.append(row)
        for sequence in sequences:
            per = current[sequence]
            sequence_rows.append(
                {
                    "dataset": dataset,
                    "condition": condition,
                    "sequence": sequence,
                    **{metric: per.get(metric) for metric, _ in METRICS},
                }
            )

    columns = ["model", "dataset", "condition", "n_seq"]
    for metric, _ in METRICS:
        columns.extend((metric, f"{metric}_ratio"))
    with (evaluation_root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (evaluation_root / "per_sequence.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["dataset", "condition", "sequence", *(metric for metric, _ in METRICS)],
        )
        writer.writeheader()
        writer.writerows(sequence_rows)

    format_value = lambda value: "" if value is None else f"{value:.4f}"
    lines = [
        "# VGGT4D pilot rerun metrics",
        "",
        "Pose: ATE/RPE from the team's Sim(3)-aligned scorer after sequential overlap stitching. "
        "Depth: valid-pixel-weighted AbsRel and δ<1.25, with per-sequence scale&shift alignment. "
        "Ratios compare to this pilot's original condition on the same sequences.",
        "",
    ]
    for dataset in ("sintel", "bonn", "tum"):
        subset = [row for row in rows if row["dataset"] == dataset]
        if not subset:
            continue
        metrics = [metric for metric, kind in METRICS if dataset != "tum" or kind == "pose"]
        lines += [
            f"## {dataset}",
            "",
            "| condition | n_seq | " + " | ".join(metrics) + " |",
            "|---|" + "---|" * (len(metrics) + 1),
        ]
        for row in subset:
            cells = []
            for metric in metrics:
                value = format_value(row[metric])
                ratio = row[f"{metric}_ratio"]
                if ratio is not None and row["condition"] != "original":
                    value += f" ({ratio:.2f}x)"
                cells.append(value)
            lines.append(
                f"| {row['condition']} | {row['n_seq']} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    (evaluation_root / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Wrote {evaluation_root / 'summary.csv'} and per_sequence.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="score only pilot sequences whose chunks are complete",
    )
    parser.add_argument(
        "--reuse-stitched",
        action="store_true",
        help="rescore existing stitched outputs without rebuilding from chunks",
    )
    args = parser.parse_args()

    team = Path(os.environ["TEAM"]).resolve()
    aug_data = Path(os.environ["AUG_DATA"]).resolve()
    out = Path(os.environ["OUT"]).resolve()
    pilot_root = out / "vggt4d_pilot_reruns" / "overlap275_25_518"
    evaluation_root = pilot_root / "evaluation"
    samhtw_root = team / "samhtw" / "4drobust" / "eval_roots"
    metric_scripts = team / "manan" / "manan_easi3r" / "eval"
    easi3r_repo = team / "manan" / "Easi3R"
    scoring_python = team / "manan" / "envs" / "easi3r" / "bin" / "python"
    for required in (metric_scripts / "rescore_pose.py", metric_scripts / "video_depth_eval.py", scoring_python):
        if not required.exists():
            raise FileNotFoundError(required)

    groups: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    if args.reuse_stitched:
        for dataset_root in sorted(evaluation_root.glob("*/*")):
            if not dataset_root.is_dir():
                continue
            condition, dataset = dataset_root.parent.name, dataset_root.name
            for merged_output in sorted(dataset_root.iterdir()):
                if (
                    merged_output.is_dir()
                    and (merged_output / ".pilot_merge.json").is_file()
                    and (merged_output / "pred_traj.txt").is_file()
                ):
                    groups.setdefault((condition, dataset), []).append(
                        (merged_output.name, merged_output)
                    )
        if not groups:
            raise RuntimeError(f"No stitched pilot outputs found under {evaluation_root}")
    else:
        tasks = build_pilot_tasks(team, aug_data, "MainShortSequences")
        expected_count = sum(len(task.scenes) for task in tasks)
        seen_count = 0
        skipped_scenes = []
        for task in tasks:
            for scene in task.scenes:
                files = image_files(scene.image_dir)
                scene_output = pilot_root / task.output_key / scene.name
                windows = overlapping_windows(len(files))
                if not scene_is_complete(scene_output, files, windows):
                    if not args.allow_incomplete:
                        raise RuntimeError(
                            f"MainShortSequences pilot sequence is incomplete: {scene_output}"
                        )
                    skipped_scenes.append(scene_output)
                    print(f"[skip incomplete] {scene_output}", flush=True)
                    continue
                condition, dataset, sequence = result_identity(task.output_key, scene.name)
                merged_output = evaluation_root / condition / dataset / sequence
                stitch_sequence(scene_output, merged_output, scene.image_dir)
                groups.setdefault((condition, dataset), []).append((sequence, merged_output))
                seen_count += 1
        if seen_count == 0:
            raise RuntimeError("No complete MainShortSequences pilot sequences are available")
        if seen_count != expected_count and not args.allow_incomplete:
            raise RuntimeError(f"Expected {expected_count} shared sequences, stitched {seen_count}")
        if skipped_scenes:
            print(
                f"Partial pilot evaluation: stitched {seen_count}/{expected_count}; "
                f"skipped {len(skipped_scenes)} incomplete sequences",
                flush=True,
            )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("EASI3R_DATA_ROOT", None)
    env["HOME"] = str(out / ".runtime_home")
    env["MPLBACKEND"] = "Agg"
    if not (Path(env["HOME"]) / ".evo" / "settings.json").is_file():
        raise FileNotFoundError(f"Missing headless evo settings under {env['HOME']}")
    for (condition, dataset), _sequences in sorted(groups.items()):
        pred_root = evaluation_root / condition / dataset
        gt_root = samhtw_root / condition
        if not (gt_root / "data").is_dir():
            raise FileNotFoundError(f"Missing samhtw GT root: {gt_root}")
        print(f"Scoring {condition}/{dataset}: {len(_sequences)} sequences", flush=True)
        subprocess.run(
            [
                str(scoring_python),
                str(metric_scripts / "rescore_pose.py"),
                "--results",
                str(pred_root),
                "--dataset",
                dataset,
                "--repo",
                ".",
            ],
            cwd=gt_root,
            env=env,
            check=True,
        )
        if dataset in ("sintel", "bonn"):
            for align in ("scale_shift", "scale"):
                subprocess.run(
                    [
                        str(scoring_python),
                        str(metric_scripts / "video_depth_eval.py"),
                        "--pred_root",
                        str(pred_root),
                        "--dataset",
                        dataset,
                        "--data_root",
                        str(gt_root / "data"),
                        "--easi3r_repo",
                        str(easi3r_repo),
                        "--align",
                        align,
                    ],
                    env=env,
                    check=True,
                )
    write_summaries(evaluation_root)


if __name__ == "__main__":
    main()
