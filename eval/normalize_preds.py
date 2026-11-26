"""Bring a model's raw outputs into the common layout scored by rescore_pose.py / video_depth_eval.py:
   <pred>/<seq>/pred_traj.txt   (t x y z qw qx qy qz, one row per input frame, in frame order)
   <pred>/<seq>/frame_%04d.npy  (HxW depth per input frame, any resolution; the eval resizes to GT)
Depth files are taken from <depth>/<seq>/ (any *.npy naming, sorted naturally) and copied as frame_%04d.npy.
Counts are checked against the condition's input frames, so a mismatch fails loudly instead of mis-scoring.
Usage: python normalize_preds.py --pred P --depth D --model ttt3r --root EVAL_ROOT --dataset ds --seqs s1 s2 ...
"""
import argparse
import glob
import os
import re
import shutil

import numpy as np


def img_dir(root, ds, seq):
    return {"sintel": f"{root}/data/sintel/training/final/{seq}",
            "bonn": f"{root}/data/bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}/rgb_110",
            "tum": f"{root}/data/tum/{seq}/rgb_all_stride30"}[ds]


def natural(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--depth", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    a = ap.parse_args()
    bad = []
    for seq in a.seqs:
        n = len(glob.glob(f"{img_dir(a.root, a.dataset, seq)}/*.png"))
        d = f"{a.pred}/{seq}"
        traj = f"{d}/pred_traj.txt"
        if not os.path.exists(traj):
            bad.append(f"{seq}: no pred_traj.txt")
            continue
        rows = np.loadtxt(traj, ndmin=2)
        if rows.shape != (n, 8):
            bad.append(f"{seq}: pred_traj {rows.shape} for {n} frames")
        q = rows[:, 4:8]
        if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3):
            bad.append(f"{seq}: quaternions not unit norm (column order?)")
        if a.depth and os.path.isdir(f"{a.depth}/{seq}"):
            src = sorted((f for f in glob.glob(f"{a.depth}/{seq}/*.npy") if "conf" not in os.path.basename(f)),
                         key=natural)
            if len(src) != n:
                bad.append(f"{seq}: {len(src)} depth maps for {n} frames")
                continue
            for i, f in enumerate(src):
                x = np.load(f)
                x = x[..., 2] if x.ndim == 3 and x.shape[-1] == 3 else np.squeeze(x)  # point map -> Z
                np.save(f"{d}/frame_{i:04d}.npy", x.astype(np.float32))
        print(f"{a.model} {a.dataset}/{seq}: {n} frames ok" if not any(b.startswith(seq) for b in bad) else "")
    if a.depth and os.path.isdir(a.depth) and not bad:
        shutil.rmtree(a.depth, ignore_errors=True)  # keep raw outputs for debugging when something is off
    if bad:
        raise SystemExit("normalize_preds problems:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
