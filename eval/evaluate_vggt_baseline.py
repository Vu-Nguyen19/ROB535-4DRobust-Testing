#!/usr/bin/env python3
"""Stitch and score the standard VGGT run on MainShortSequences."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_vggt4d_pilot import (
    METRICS,
    aggregate,
    fit_similarity,
    metric_data,
    result_identity,
)
from run_vggt4d_pilot_tree import build_pilot_tasks, image_files
from run_vggt_baseline_tree import (
    MODEL_ID,
    SETTINGS,
    expected_chunks,
    scene_is_complete,
)


def stitch_sequence(scene_output: Path, merged_output: Path, image_dir: Path) -> None:
    files = image_files(image_dir)
    if not scene_is_complete(scene_output, files):
        raise RuntimeError(f"VGGT baseline chunks are incomplete: {scene_output}")

    manifest = json.loads((scene_output / ".vggt_chunks.json").read_text())
    positions = np.full((len(files), 3), np.nan, dtype=np.float64)
    quaternions = np.full((len(files), 4), np.nan, dtype=np.float64)
    seen = np.zeros(len(files), dtype=bool)
    depth_sources: list[Path | None] = [None] * len(files)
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
            scale, rotation_matrix, translation, rmse = (
                1.0,
                np.eye(3),
                np.zeros(3),
                0.0,
            )
        else:
            shared_indices = np.arange(start, start + overlap)
            if overlap < 3 or not seen[shared_indices].all():
                raise RuntimeError(f"Missing overlap frames before chunk {chunk_index}")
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
    trajectory = np.column_stack((np.arange(len(files), dtype=float), positions, quaternions))
    np.savetxt(merged_output / "pred_traj.txt", trajectory, fmt="%.9f")
    for index, source in enumerate(depth_sources):
        destination = merged_output / f"frame_{index:04d}.npy"
        if destination.is_symlink() or destination.exists():
            destination.unlink()
        destination.symlink_to(source.resolve())
    (merged_output / ".vggt_merge.json").write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "settings": SETTINGS,
                "pose_alignment": "sequential Sim(3) fit on shared camera centers; keep first pose in overlaps",
                "depth_overlap_policy": "keep the first window's prediction for duplicated frames",
                "alignments": alignments,
            },
            indent=2,
        )
        + "\n"
    )


def write_summaries(evaluation_root: Path, vggt4d_root: Path) -> None:
    metric_sets = {}
    for dataset_dir in evaluation_root.glob("*/*"):
        if dataset_dir.is_dir():
            condition, dataset = dataset_dir.parent.name, dataset_dir.name
            metrics = metric_data(dataset_dir)
            if metrics:
                metric_sets[(condition, dataset)] = metrics
    if not metric_sets:
        raise RuntimeError(f"No VGGT metrics found under {evaluation_root}")

    summary_rows = []
    sequence_rows = []
    comparison_rows = []
    for (condition, dataset), current in sorted(metric_sets.items()):
        sequences = sorted(current)
        original = metric_sets.get(("original", dataset), {})
        summary: dict[str, object] = {
            "model": MODEL_ID,
            "dataset": dataset,
            "condition": condition,
            "n_seq": len(sequences),
        }
        for metric, _kind in METRICS:
            value = aggregate(current, sequences, metric)
            original_value = aggregate(original, sequences, metric) if original else None
            summary[metric] = value
            summary[f"{metric}_ratio_to_original"] = (
                value / original_value
                if value is not None and original_value not in (None, 0)
                else None
            )
        summary_rows.append(summary)

        reference = metric_data(vggt4d_root / condition / dataset)
        comparison: dict[str, object] = {
            "dataset": dataset,
            "condition": condition,
        }
        metric_counts = []
        for metric, _kind in METRICS:
            common = sorted(
                sequence
                for sequence in current.keys() & reference.keys()
                if metric in current[sequence] and metric in reference[sequence]
            )
            vggt_value = aggregate(current, common, metric)
            vggt4d_value = aggregate(reference, common, metric)
            comparison[f"n_{metric}"] = len(common)
            comparison[f"VGGT_{metric}"] = vggt_value
            comparison[f"VGGT4D_{metric}"] = vggt4d_value
            comparison[f"VGGT_to_VGGT4D_{metric}"] = (
                vggt_value / vggt4d_value
                if vggt_value is not None and vggt4d_value not in (None, 0)
                else None
            )
            metric_counts.append(len(common))
        comparison["n_seq"] = max(metric_counts, default=0)
        comparison_rows.append(comparison)

        for sequence in sequences:
            base = current[sequence]
            other = reference.get(sequence, {})
            sequence_rows.append(
                {
                    "dataset": dataset,
                    "condition": condition,
                    "sequence": sequence,
                    **{metric: base.get(metric) for metric, _ in METRICS},
                    **{
                        f"VGGT4D_{metric}": other.get(metric)
                        for metric, _ in METRICS
                    },
                }
            )

    summary_columns = ["model", "dataset", "condition", "n_seq"]
    for metric, _ in METRICS:
        summary_columns.extend((metric, f"{metric}_ratio_to_original"))
    with (evaluation_root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary_rows)

    sequence_columns = [
        "dataset",
        "condition",
        "sequence",
        *(metric for metric, _ in METRICS),
        *(f"VGGT4D_{metric}" for metric, _ in METRICS),
    ]
    with (evaluation_root / "per_sequence.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sequence_columns)
        writer.writeheader()
        writer.writerows(sequence_rows)

    comparison_columns = ["dataset", "condition", "n_seq"]
    for metric, _ in METRICS:
        comparison_columns.extend(
            (
                f"n_{metric}",
                f"VGGT_{metric}",
                f"VGGT4D_{metric}",
                f"VGGT_to_VGGT4D_{metric}",
            )
        )
    with (evaluation_root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison_columns)
        writer.writeheader()
        writer.writerows(comparison_rows)

    lines = [
        "# VGGT baseline vs VGGT4D",
        "",
        "Both models use 518-resolution windows of at most 275 frames with 25-frame overlaps. "
        "Pose metrics are Sim(3)-aligned after sequential overlap stitching. Depth metrics use "
        "the team's scale&shift alignment and valid-pixel-weighted aggregation. Comparison "
        "values use only sequences with metrics from both models; a ratio is VGGT / VGGT4D.",
        "",
    ]
    for dataset in ("sintel", "bonn", "tum"):
        rows = [row for row in comparison_rows if row["dataset"] == dataset]
        if not rows:
            continue
        metrics = [
            metric
            for metric, kind in METRICS
            if dataset != "tum" or kind == "pose"
        ]
        lines += [
            f"## {dataset}",
            "",
            "| condition | n_seq | "
            + " | ".join(f"VGGT / VGGT4D {metric}" for metric in metrics)
            + " |",
            "|---|" + "---|" * (len(metrics) + 1),
        ]
        for row in rows:
            cells = []
            for metric in metrics:
                left, right = row[f"VGGT_{metric}"], row[f"VGGT4D_{metric}"]
                ratio = row[f"VGGT_to_VGGT4D_{metric}"]
                if left is None or right is None:
                    cells.append("")
                else:
                    cell = f"{left:.4f} / {right:.4f}"
                    if ratio is not None:
                        cell += f" ({ratio:.2f}x)"
                    cells.append(cell)
            lines.append(
                f"| {row['condition']} | {row['n_seq']} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
    (evaluation_root / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(
        f"Wrote summaries under {evaluation_root}: summary.csv, per_sequence.csv, "
        "comparison.csv, comparison.md"
    )


def main() -> None:
    team = Path(os.environ["TEAM"]).resolve()
    aug_data = Path(os.environ["AUG_DATA"]).resolve()
    out = Path(os.environ["OUT"]).resolve()
    pilot_root = out / "vggt_baseline" / "overlap275_25_518"
    evaluation_root = pilot_root / "evaluation"
    vggt4d_root = (
        out / "vggt4d_pilot_reruns" / "overlap275_25_518" / "evaluation"
    )
    samhtw_root = team / "samhtw" / "4drobust" / "eval_roots"
    metric_scripts = team / "manan" / "manan_easi3r" / "eval"
    easi3r_repo = team / "manan" / "Easi3R"
    scoring_python = team / "manan" / "envs" / "easi3r" / "bin" / "python"
    for required in (
        metric_scripts / "rescore_pose.py",
        metric_scripts / "video_depth_eval.py",
        scoring_python,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    if not (vggt4d_root / "summary.csv").is_file():
        raise FileNotFoundError(
            f"VGGT4D evaluation must finish before comparison: {vggt4d_root / 'summary.csv'}"
        )

    tasks = build_pilot_tasks(team, aug_data, "MainShortSequences")
    expected_count = sum(len(task.scenes) for task in tasks)
    groups: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    seen_count = 0
    for task in tasks:
        for scene in task.scenes:
            scene_output = pilot_root / task.output_key / scene.name
            if not scene_is_complete(scene_output, image_files(scene.image_dir)):
                raise RuntimeError(f"Shared VGGT sequence is incomplete: {scene_output}")
            condition, dataset, sequence = result_identity(task.output_key, scene.name)
            merged_output = evaluation_root / condition / dataset / sequence
            stitch_sequence(scene_output, merged_output, scene.image_dir)
            groups.setdefault((condition, dataset), []).append(
                (sequence, merged_output)
            )
            seen_count += 1
    if seen_count != expected_count:
        raise RuntimeError(f"Expected {expected_count} shared sequences, stitched {seen_count}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("EASI3R_DATA_ROOT", None)
    env["HOME"] = str(out / ".runtime_home")
    env["MPLBACKEND"] = "Agg"
    if not (Path(env["HOME"]) / ".evo" / "settings.json").is_file():
        raise FileNotFoundError(f"Missing headless evo settings under {env['HOME']}")

    for (condition, dataset), sequences in sorted(groups.items()):
        pred_root = evaluation_root / condition / dataset
        gt_root = samhtw_root / condition
        if not (gt_root / "data").is_dir():
            raise FileNotFoundError(f"Missing samhtw GT root: {gt_root}")
        print(
            f"Scoring {condition}/{dataset}: {len(sequences)} sequences",
            flush=True,
        )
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
                    "scale_shift",
                ],
                env=env,
                check=True,
            )
    write_summaries(evaluation_root, vggt4d_root)


if __name__ == "__main__":
    main()
