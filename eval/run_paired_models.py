#!/usr/bin/env python3
"""Submit or execute a frozen, frame-matched paired-model task plan."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from paired_tasks import build_tasks, checked_frames
from run_vggt4d_pilot_tree import (
    SETTINGS as PILOT_SETTINGS,
    WINDOW_OVERLAP,
    overlapping_windows,
    run_window,
    scene_is_complete as pilot_complete,
)

REPO = Path(__file__).resolve().parents[1]


def output_root(model: str) -> Path:
    return Path(os.environ["OUT"]).resolve() / "paired_models" / model / "overlap275_25_518"


def submit(model: str, *, validate_only: bool) -> None:
    roots = Path(os.environ.get(
        "PAIRED_EVAL_ROOTS", str(REPO.parent / "4drobust/eval_roots")
    )).resolve()
    tasks = build_tasks(roots)
    plan = json.dumps({"version": 1, "tasks": tasks}, indent=2) + "\n"
    digest = hashlib.sha256(plan.encode()).hexdigest()
    print(f"Validated {len(tasks)} scene tasks (27 scenes x 28 conditions), plan {digest}", flush=True)
    if validate_only:
        return
    root = output_root(model)
    plans = root / "plans"
    logs = root / "slurm"
    plans.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    plan_path = plans / f"{digest}.json"
    if plan_path.exists():
        if plan_path.read_text() != plan:
            raise RuntimeError(f"Existing plan has unexpected contents: {plan_path}")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=plans, delete=False) as tmp:
            tmp.write(plan)
            temp_path = Path(tmp.name)
        try:
            os.replace(temp_path, plan_path)
        finally:
            temp_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env["PAIRED_MODEL"] = model
    env["PAIRED_PLAN"] = str(plan_path)
    subprocess.run(
        [
            "sbatch",
            f"--chdir={REPO}",
            f"--array=0-{len(tasks) - 1}%1",
            f"--job-name=paired-{model}",
            f"--output={logs}/%A_%a.out",
            str(REPO / "eval/run_paired_models.sbatch"),
        ],
        env=env,
        check=True,
    )
    print(f"Plan: {plan_path}\nResults: {root}", flush=True)


def run_pilot(files: list[Path], destination: Path, stage: Path) -> None:
    repo = REPO.parent / "VGGT4D"
    python = Path(os.environ["VGGT4D_ENV"]) / "bin/python"
    demo = repo / "demo_vggt4d.py"
    if not demo.is_file() or not python.is_file():
        raise FileNotFoundError(f"Missing VGGT4D entrypoint or Python environment: {demo}, {python}")
    env = os.environ.copy()
    env["HOME"] = str(output_root("vggt4d") / ".runtime_home")
    Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
    env.pop("DISPLAY", None)
    windows = overlapping_windows(len(files))
    chunks = []
    for index, window in enumerate(windows):
        source = files[window.start:window.end]
        relative = "." if len(windows) == 1 else f"chunks/{window.start:06d}_{window.end:06d}"
        chunk_output = destination if relative == "." else destination / relative
        chunk_output.parent.mkdir(parents=True, exist_ok=True)
        run_window(
            python=python, demo=demo, repo=repo, input_dir=stage / "input",
            prediction_dir=stage / "predictions", scene_name=f"window_{index:04d}",
            files=source, output_dir=chunk_output, env=env,
        )
        chunks.append({
            "start": window.start, "end": window.end, "directory": relative,
            "image_count": len(source), "overlap_with_previous": 0 if index == 0 else WINDOW_OVERLAP,
            "source_frames": [path.name for path in source],
        })
    (destination / ".pilot_chunks.json").write_text(
        json.dumps({"image_count": len(files), "settings": PILOT_SETTINGS, "chunks": chunks}, indent=2) + "\n"
    )
    if not pilot_complete(destination, files, windows):
        raise RuntimeError(f"Incomplete VGGT4D result: {destination}")


def run_baseline(files: list[Path], destination: Path) -> None:
    import torch
    import run_vggt_baseline_tree as baseline

    cache = Path(os.environ["OUT"]).resolve() / "vggt_baseline/hf_home"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache / "hub")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    repo = REPO.parent / "VGGT4D"
    sys.path.insert(0, str(repo))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if not torch.cuda.is_available():
        raise RuntimeError("The VGGT baseline requires a CUDA GPU")
    device = torch.device("cuda")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    model = VGGT.from_pretrained(
        baseline.MODEL_ID, revision=baseline.MODEL_REVISION, local_files_only=True
    )
    model.point_head = None
    model.track_head = None
    model.eval().to(device)
    chunks = baseline.expected_chunks(files)
    destination.mkdir(parents=True)
    (destination / ".vggt_chunks.json").write_text(
        json.dumps({"image_count": len(files), "settings": baseline.SETTINGS, "chunks": chunks}, indent=2) + "\n"
    )
    for index, chunk in enumerate(chunks):
        start, end = int(chunk["start"]), int(chunk["end"])
        chunk_dir = destination / str(chunk["directory"])
        chunk_dir.mkdir(parents=True)
        baseline.save_predictions(
            model, files[start:end], chunk_dir, device, f"window {index + 1}/{len(chunks)}",
            load_and_preprocess_images, pose_encoding_to_extri_intri,
        )
    if not baseline.scene_is_complete(destination, files):
        raise RuntimeError(f"Incomplete VGGT baseline result: {destination}")


def execute(model: str, plan_path: Path, task_id: int) -> None:
    plan_text = plan_path.read_text()
    if hashlib.sha256(plan_text.encode()).hexdigest() != plan_path.stem:
        raise ValueError(f"Plan checksum does not match its filename: {plan_path}")
    plan = json.loads(plan_text)
    if plan["version"] != 1 or not 0 <= task_id < len(plan["tasks"]):
        raise ValueError(f"Unsupported plan or invalid task index: {task_id}")
    task = plan["tasks"][task_id]
    directory = Path(task["image_dir"])
    if str(directory.resolve()) != task["resolved_dir"] or checked_frames(directory) != task["frames"]:
        raise RuntimeError(f"Input frames changed since submission: {directory}")
    files = [directory / name for name in task["frames"]]
    root = output_root(model)
    destination = root / task["key"]
    locks = root / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    lock_name = hashlib.sha256(task["key"].encode()).hexdigest()
    with (locks / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance = {"image_dir": task["resolved_dir"], "frames": task["frames"]}
        provenance_path = destination / ".paired_source.json"
        try:
            source_matches = json.loads(provenance_path.read_text()) == provenance
        except (OSError, json.JSONDecodeError):
            source_matches = False
        if model == "vggt4d":
            complete = source_matches and pilot_complete(destination, files, overlapping_windows(len(files)))
        else:
            import run_vggt_baseline_tree as baseline
            complete = source_matches and baseline.scene_is_complete(destination, files)
        if complete:
            print(f"Skipping verified complete output: {destination}", flush=True)
            return
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite incomplete or incompatible output: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = root / ".staging"
        staging.mkdir(parents=True, exist_ok=True)
        print(f"Running {model} task {task_id}: {task['key']} ({len(files)} frames)", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"task-{task_id}-", dir=staging) as temp:
            stage = Path(temp)
            result = stage / "result"
            if model == "vggt4d":
                run_pilot(files, result, stage)
            else:
                run_baseline(files, result)
            (result / ".paired_source.json").write_text(json.dumps(provenance, indent=2) + "\n")
            os.rename(result, destination)
        print(f"Completed {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("vggt4d", "vggt"))
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--submit", action="store_true")
    operation.add_argument("--validate", action="store_true")
    operation.add_argument("--task-id", type=int)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.task_id is not None:
        if args.plan is None:
            parser.error("--task-id requires --plan")
        execute(args.model, args.plan, args.task_id)
    else:
        if args.plan is not None:
            parser.error("--plan is only valid with --task-id")
        submit(args.model, validate_only=args.validate)


if __name__ == "__main__":
    main()
