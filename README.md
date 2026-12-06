# ROB535 4D-Robust Testing

How robust are feed-forward 4D reconstruction models (VGGT4D, Easi3R, TTT3R) to bad weather and corrupted
input? We augment Sintel, Bonn and TUM so the **ground truth stays exact**, then score video depth and
camera pose with the team's eval scripts.

- **Physics weather:** fog, snow and rain rendered with the GT depth and GT camera. Pixels never move.
- **Input corruptions:** low resolution, masking, corrupted frames, dropped views, noise and motion blur.
  For dropped views, the GT is cut down to the kept frames.

The datasets are already generated and shared at `$TEAM/augment_data` (729 clips, 16 GB). Most people only
need the **Evaluate** section.

## Layout

```
env.sh                      paths for every script (override via env.local.sh, see env.local.sh.example)
augment/
  common.py                 scene list (27 scenes), dataset paths, GT depth reader
  physics_weather.py        fog / snow / rain           -> $AUG_DATA/physics/<cond>_<level>/<ds>/<seq>/
  corrupt_images.py         6 input corruptions         -> $AUG_DATA/corrupt/<corr>_<level>/<ds>/<seq>/
                                                           $AUG_DATA/corrupt_gt/drop_<level>/  (GT subsets)
eval/
  make_eval_roots.py        one symlink data root per condition -> $OUT/eval_roots/<cond>/
  run_model.sh              run one model on one condition, then score it
  eval_models.sh            loop over models x conditions, then summarize
  normalize_preds.py        check model outputs and convert them to the common format (used for TTT3R)
  summarize_models.py       -> $OUT/results/models/summary.{md,csv}
setup/                      env installers (augment CPU env, VGGT4D, Easi3R + TTT3R)
slurm/                      eval_models.sbatch (GPU), augment.sbatch (CPU, only to regenerate data)
docs/smoke_vggt4d.md        VGGT4D smoke test (3 scenes, level 3)
```

## Data

There are 27 scenes: the team's eval subsets from `manan/Easi3R/dust3r/eval_metadata.py`.

- **Sintel (14):** `final` frames with the `camdata_left` poses.
- **Bonn (5):** MonST3R's `rgb_110` frames.
- **TUM fr3 (8):** `rgb_all_stride30` frames (the VGGT4D protocol).

Clean images and GT are read from `$TEAM/manan/Easi3R/data`.

### Physics weather (`physics_weather.py`): 27 scenes × 3 × 3 levels = 243 clips

| cond | level 1 / 2 / 3 | model |
|---|---|---|
| fog  | visibility 150 / 50 / 18 m | Koschmieder: `I·t + A(1−t)`, `t = exp(−3.912·depth/vis)` |
| snow | 0.5 / 1.5 / 4 flakes/m³ | world-space particles projected with the GT camera, hidden behind GT depth |
| rain | 30 / 100 / 300 drops/m³ | same as snow, with streak length from the shutter time |

Snow and rain details:
- **Streaks:** length comes from the shutter time (Sintel 24 fps; Bonn/TUM 1/60 s), plus camera-motion
  blending.
- **Optics:** thin-lens defocus, haze, and colour grading.
- **Lens effects:** water drops and snowflakes stuck on the lens.

Indoor scenes (Bonn/TUM) use 0.25× visibility, and snow density is scaled with scene depth.

Camera conventions:
- **Sintel:** `.cam` files give world→camera.
- **TUM:** the GT pose is the colour camera.
- **Bonn:** the GT pose is the mocap marker, so `c2w = T_gt @ T_ros @ T_m`. This was checked by reprojection.

Every clip draws its randomness from its own seed, `crc32("<ds>__<seq>|<cond>|<level>")`. No two videos
share a falling pattern, wind direction or speed, or lens effects.

### Input corruptions (`corrupt_images.py`): 27 scenes × 6 × 3 levels = 486 clips

| corr | level 1 / 2 / 3 | notes |
|---|---|---|
| lowres  | ÷2 / ÷4 / ÷8 | downscale with INTER_AREA, upscale back to the original size |
| mask    | 10 / 25 / 50 % area | 1–4 black boxes, redrawn every frame |
| corrupt | 10 / 25 / 50 % of frames | frame replaced by noise, black, grey or a frame from another sequence; `meta/` lists which |
| drop    | 25 / 50 / 75 % removed | random frames, first and last kept; `meta/` lists the kept ones; GT subset in `corrupt_gt/` |
| noise   | σ 10 / 25 / 50 | Gaussian, new noise every frame |
| blur    | 1 / 2.5 / 5 % of width | linear motion blur; the angle drifts smoothly over the video |

**How `drop` is scored:** `corrupt_gt/drop_<l>/` is a fake Easi3R repo root. Its GT files and poses list
only the kept frames, so the unmodified team scripts score exactly those frames.

Both generators are deterministic. Re-running them reproduces the shared data byte for byte.

## Setup

```bash
git clone https://github.com/Vu-Nguyen19/ROB535-4DRobust-Testing.git && cd ROB535-4DRobust-Testing
cp env.local.sh.example env.local.sh      # set OUT (your results dir); defaults are in env.sh
bash setup/setup_augment_env.sh           # CPU env: numpy/cv2/scipy/imageio  -> $AUG_PY
bash setup/setup_vggt4d_env.sh            # VGGT4D (torch 2.7.1+cu128, for the RTX 6000 Blackwell nodes)
bash setup/setup_models.sh                # optional: Easi3R + TTT3R (clones TTT3R, downloads the CUT3R ckpt)
```

| variable | default | meaning |
|---|---|---|
| `TEAM` | class shared dir `.../rob535_team36` | clean data, GT, VGGT4D code, team eval scripts |
| `AUG_DATA` | `$TEAM/augment_data` | augmented datasets (read-only for evaluation) |
| `OUT` | `$TEAM/$USER/4drobust` | your `eval_roots/` and `results/` |
| `ENVROOT`, `MODELS_DIR` | `$TEAM/envs_4drobust`, `$TEAM/models_4drobust` | envs and model repos |

Envs and model repos default to the shared dir, so one person can build them and the whole team can use them.
If they already exist, skip the setup scripts.

## Evaluate

```bash
source env.sh
$AUG_PY eval/make_eval_roots.py           # 28 roots: original + 9 weather + 18 corruption (symlinks only, fast)

# smoke test: 1 scene per dataset, level 3 only
ONLY="alley_2 crowd3 rgbd_dataset_freiburg3_walking_halfsphere" \
  bash eval/eval_models.sh vggt4d "original fog_3 snow_3 rain_3 lowres_3 mask_3 corrupt_3 drop_3 noise_3 blur_3"

# full run on a GPU node (resumable; chain jobs with --dependency=afterany:<id>)
mkdir -p logs
sbatch --export=ALL,MODELS="vggt4d",CONDS="original fog_* snow_* rain_*" slurm/eval_models.sbatch

# run VGGT4D on all requested data/ and augment_data/corrupt* trees
TASK_COUNT=$("$VGGT4D_ENV/bin/python" eval/run_vggt4d_tree.py --count)
sbatch --array="0-$((TASK_COUNT - 1))%1" slurm/run_vggt4d_tree.sbatch
```

- The tree run covers all sequences in `data/{bonn,long_bonn_s1,long_tum_s1,sintel,tum}`,
  all 18 levels under `augment_data/corrupt`, and all 18 DAVIS conditions under
  `augment_data/corrupt_davis`. It uses the prepared `rgb_500`, `rgb_1000`, and `rgb_90`
  folders for the corresponding sampled/long datasets. Results go to
  `$OUT/vggt4d_runs/` (configured as `ylhunter/Results/vggt4d_runs/`) and completed
  sequences are skipped on resubmission.   Inputs longer than 50 frames are inferred in
  balanced segments of at most 50 frames to avoid GPU/host OOM and very short tail segments;
  segment predictions are stored separately
  under each sequence's `chunks/` directory, with per-segment pose trajectories. It uses
  a private headless `evo` config under `$OUT/.runtime_home/`. The array is capped at one
  concurrent GPU job.

- The separate `run_vggt4d_pilot_tree.sbatch` rerun uses the optimized
  `ylhunter/VGGT4D` copy, 518 resolution, disabled point-head/world-point/image-cache
  outputs, and windows of at most 275 frames with 25-frame overlaps. It writes to
  `$OUT/vggt4d_pilot_reruns/overlap275_25_518/`, leaving the original tree results intact.
  Each chunk manifest records source filenames and overlap ranges so adjacent pose
  predictions can be aligned later. Select the MainShortSequences subset first with
  `PILOT_PHASE=MainShortSequences`; `PILOT_PHASE=remaining` selects the other sequences longer
  than 50 frames. After the shared-scene array completes, submit
  `sbatch --dependency=afterok:<array-id> slurm/evaluate_vggt4d_pilot.sbatch` to
  stitch the shared sequences and write pose/depth summaries under
  `$OUT/vggt4d_pilot_reruns/overlap275_25_518/evaluation/`.

- **VGGT baseline comparison:** `run_vggt_baseline_tree.sbatch` uses the standard
  `ylhunter/VGGT4D/vggt` model implementation with the pinned public
  `facebook/VGGT-1B` checkpoint (not the VGGT4D model/checkpoint). It uses 518 resolution and matching
  windows of at most 275 frames with 25-frame overlaps, initially on the same
  MainShortSequences subset and corruption conditions. The Hugging Face model cache,
  predictions, and scores are stored under `$OUT/vggt_baseline/`. The first task
  serves as a GPU/memory pilot; once it succeeds, the remaining MainShortSequences tasks run.
  Slurm logs record host RSS/HWM and PyTorch GPU allocated/reserved memory, with
  peak GPU values reported per inference window at loading, inference, output
  conversion, and cleanup stages.
  `evaluate_vggt_baseline.sbatch` stitches the outputs, scores with the team's
  pose/depth scripts, and compares against the VGGT4D pilot metrics in
  `evaluation/comparison.{md,csv}`.

- **`run_model.sh MODEL COND [DATASET...]`** runs inference into `$OUT/results/models/<MODEL>/<COND>/<ds>/`.
  It skips sequences that already have `pred_traj.txt`, so re-running resumes. Then it scores with the team's
  `manan/manan_easi3r/eval` scripts:
  - **Pose (all datasets):** `rescore_pose.py` gives ATE, RPE_t and RPE_r.
  - **Depth (Sintel and Bonn):** `video_depth_eval.py` gives AbsRel and δ<1.25, with scale&shift and scale
    alignment.

  `SCORE_ONLY=1` re-scores existing predictions without running inference.
- **`summarize_models.py`** writes one table per dataset. Each cell shows the metric and its ratio to the
  same model on `original`, computed on the same sequences.

**Models:**
- **`vggt4d`:** the team's `manan/VGGT4D/demo_vggt4d.py`.
- **`easi3r`:** a copy of the team's patched Easi3R, run with the team's settings (`--use_atten_mask`, plus
  `--no_crop` for the depth datasets). It's slow: about 30–50 min per dataset per condition.
- **`ttt3r`:** the CUT3R checkpoint with `--model_update_type ttt3r`, run through the repo's relpose and
  video_depth launchers.

  **Not tested yet:** its outputs are checked by `normalize_preds.py`, which fails loudly on any mismatch
  instead of mis-scoring.

**Cluster notes (Great Lakes class account):**
- 1 GPU at a time, 8 h max per job.
- `gpu-rtx6000` nodes are Blackwell, so they need cu128 torch.
- The team's cu118 envs only run on A40 (`spgpu`).

## Status

- **Done:**
  - All 729 augmented clips are generated and verified (frame counts, sizes, GT subsets).
  - VGGT4D smoke test (`docs/smoke_vggt4d.md`): corrupted frames, low resolution, masking and blur clearly
    degrade pose and depth. Weather is a small effect (1.2–1.8× ATE) on a single scene.
- **Next:**
  - Full VGGT4D run on all 27 scenes and all levels.
  - Easi3R and TTT3R runs.
