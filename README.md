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
  corrupt_davis.py          the same 6 corruptions on DAVIS-2016 -> $AUG_DATA/corrupt_davis/<corr>_<level>/
eval/
  make_eval_roots.py        one symlink data root per condition -> $OUT/eval_roots/<cond>/
  run_model.sh              run one model on one condition, then score it
  eval_models.sh            loop over models x conditions, then summarize
  normalize_preds.py        check model outputs and convert them to the common format (used for TTT3R)
  summarize_models.py       -> $OUT/results/models/summary.{md,csv}
setup/                      env installers (augment CPU env, VGGT4D, Easi3R + TTT3R)
slurm/                      eval_models.sbatch (GPU), augment.sbatch (CPU, only to regenerate data),
                            easi3r_worker.sbatch (many GPU jobs share one Easi3R work queue)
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

### DAVIS input corruptions (`corrupt_davis.py`): 20 scenes × 6 × 3 levels = 360 clips

For the motion-segmentation eval (dynamic masks of Easi3R and VGGT4D on DAVIS-2016 val, 20 sequences).

- It reuses the functions, levels and seed scheme from `corrupt_images.py` unchanged, with seed
  `crc32("davis__<seq>|<corr>|<level>")`. The "frame from another sequence" pool is the other DAVIS-2016
  sequences.
- There's no weather, because DAVIS has no GT depth or camera.
- Each condition is a self-contained data root, `corrupt_davis/<corr>_<l>/davis/DAVIS/`. It holds:
  - `JPEGImages/480p/<seq>/<stem>.png`: corrupted frames, saved losslessly.
  - `Annotations/480p/<seq>/`: GT masks. For `drop`, only the kept frames. The team's `davis_mask_eval.py`
    pairs predictions and GT by order, so it scores exactly the kept frames.
  - `masked_images/480p/<seq>/<stem>.png`: links to the clean files. Easi3R looks these up by the frame's
    own file name.
- Use the root as `EASI3R_DATA_ROOT`, or its `JPEGImages/480p` as the VGGT4D input. The clean DAVIS-2016 rows
  are the baseline.
- With `mask` at higher levels, the black boxes can cover the moving object. Keep that in mind when you read
  the J/F drops.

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
```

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

  `setup/patch_vggt4d.py` (run by `setup_vggt4d_env.sh`) fixes a crash on corrupted input. A black or noise
  frame can have fewer dynamic points than the 30 k-means clusters in `refine_dyn_mask.py`, which aborts the
  whole run. Such a frame now gets an empty dynamic mask. Other frames are unchanged. The shared copy is already
  patched.
- **`easi3r`:** a copy of the team's patched Easi3R, run with the team's settings (`--use_atten_mask`, plus
  `--no_crop` for the depth datasets). It's slow: about 30–50 min per dataset per condition.

  The cu128 env runs on A40, L40S and Blackwell. It was checked against the team's cu121 env: same TUM ATE on
  `walking_xyz` (0.051 vs 0.050). `setup_models.sh easi3r` handles what a fresh torch 2.7 install breaks:
  - It builds curope with a uv-managed Python. Great Lakes' system 3.11 has no `Python.h`.
  - It patches curope for torch ≥2.6 (`tokens.type()` → `tokens.scalar_type()`).
  - It pins the other packages to `setup/easi3r_cu128_lock.txt`. Unpinned matplotlib ≥3.11 and new evo
    break Easi3R. It also installs sam2 and viser, which `launch.py` imports.
  - It patches DUSt3R's `fast_pnp`. OpenCV ≥4.9 SQPnP asserts on degenerate points from corrupted frames,
    which used to abort the whole sequence. A failed attempt now falls back like any other PnP failure.

  `run_model.sh` sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, because torch ≥2.6 refuses to load the DUSt3R
  checkpoint otherwise.

  Bonn (110 frames, `--no_crop`) runs out of memory on 48 GB GPUs, so run it on `gpu-rtx6000` (96 GB).
  `slurm/easi3r_worker.sbatch` lets several jobs share the 28 × 3 Easi3R units, across accounts and
  partitions. Workers on 96 GB GPUs take Bonn first. The lock and done markers live in `$OUT/locks/`.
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
  - DAVIS-2016 corruption set (360 clips) is generated at `$AUG_DATA/corrupt_davis`.
- **Next:**
  - Full VGGT4D run on all 27 scenes and all levels.
  - Easi3R and TTT3R runs.
