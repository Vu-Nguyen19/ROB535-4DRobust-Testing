"""Image-corruption datasets for 4D-reconstruction robustness (Sintel 14, Bonn 5, TUM 8 scenes; 6 corruptions x 3 levels).

Pixels are degraded but never moved, so GT depth/poses stay valid. For `drop` (removed views) the kept frames
keep their original names and a GT-subset root ($AUG_DATA/corrupt_gt/drop_<l>/, a fake Easi3R repo root) lets the
team's unmodified rescore_pose.py / video_depth_eval.py score exactly the kept frames.

  lowres  : /2, /4, /8 (INTER_AREA down, INTER_LINEAR back up to the original size)
  mask    : 10/25/50 % area in 1-4 black boxes, re-drawn every frame
  corrupt : 10/25/50 % of frames fully replaced (uniform noise / black / grey / frame of another sequence)
  drop    : 25/50/75 % of frames removed at random (first and last kept)
  noise   : Gaussian sigma 10/25/50 (0-255), new every frame
  blur    : linear motion blur, length 1/2.5/5 % of width, angle = smooth per-video random walk
Each clip has its own seed: crc32("<ds>__<seq>|<corr>|<level>").

Usage: python corrupt_images.py [--only ds__seq,...] [--corrs lowres,mask,...] [--jobs N]
Output: $AUG_DATA/corrupt/<corr>_<l>/<ds>/<seq>/<original filename>.png, previews/<id>_corrupt.jpg
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

from common import AUG, EASI3R, EDATA, all_scenes, scene_paths
from physics_weather import video_seed

cv2.setNumThreads(1)
CORRS = ["lowres", "mask", "corrupt", "drop", "noise", "blur"]
LEVELS = {
    "lowres": {1: 2, 2: 4, 3: 8},
    "mask": {1: 0.10, 2: 0.25, 3: 0.50},
    "corrupt": {1: 0.10, 2: 0.25, 3: 0.50},
    "drop": {1: 0.25, 2: 0.50, 3: 0.75},
    "noise": {1: 10.0, 2: 25.0, 3: 50.0},
    "blur": {1: 0.01, 2: 0.025, 3: 0.05},
}


def frame_paths(ds, seq):
    rgb_dir, _, rg, _ = scene_paths(ds, seq)
    return sorted(glob.glob(f"{rgb_dir}/{rg}"))


# ------------------------------------------------------------------ per-frame corruptions
def c_lowres(frames, f, rng):
    h, w = frames[0].shape[:2]
    return [cv2.resize(cv2.resize(x, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA), (w, h),
                       interpolation=cv2.INTER_LINEAR) for x in frames]


def c_mask(frames, area, rng):
    h, w = frames[0].shape[:2]
    out = []
    for x in frames:
        x = x.copy()
        nb = rng.integers(1, 5)
        shares = rng.dirichlet(np.ones(nb)) * area * h * w
        for a in shares:
            asp = np.exp(rng.uniform(np.log(0.4), np.log(2.5)))
            bw = int(min(w, np.sqrt(a * asp)))
            bh = int(min(h, a / max(bw, 1)))
            x0, y0 = rng.integers(0, w - bw + 1), rng.integers(0, h - bh + 1)
            x[y0:y0 + bh, x0:x0 + bw] = 0
        out.append(x)
    return out


def c_corrupt(frames, frac, rng, other_pool):
    h, w = frames[0].shape[:2]
    n = len(frames)
    k = max(1, int(round(frac * n)))
    bad = set(rng.choice(n, k, replace=False).tolist())
    out = []
    for i, x in enumerate(frames):
        if i not in bad:
            out.append(x)
            continue
        kind = rng.integers(0, 4)
        if kind == 0:
            y = rng.integers(0, 256, x.shape, dtype=np.uint8)
        elif kind == 1:
            y = np.zeros_like(x)
        elif kind == 2:
            y = np.full_like(x, 128)
        else:
            p = other_pool[rng.integers(len(other_pool))]
            y = cv2.resize(np.asarray(Image.open(p).convert("RGB")), (w, h), interpolation=cv2.INTER_AREA)
        out.append(y)
    return out, sorted(bad)


def c_noise(frames, sigma, rng):
    return [np.clip(x.astype(np.float32) + rng.normal(0, sigma, x.shape), 0, 255).astype(np.uint8) for x in frames]


def c_blur(frames, frac, rng):
    h, w = frames[0].shape[:2]
    ang = rng.uniform(0, np.pi)
    out = []
    for x in frames:
        ang += rng.normal(0, 0.15)  # smooth random walk of the motion direction
        length = max(3, int(round(frac * w * rng.uniform(0.7, 1.3))))
        k = np.zeros((length, length), np.float32)
        c = (length - 1) / 2
        dx, dy = np.cos(ang) * c, np.sin(ang) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1,
                 cv2.LINE_AA)
        out.append(cv2.filter2D(x, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT))
    return out


def drop_indices(n, frac, rng):
    k = int(round(frac * n))
    k = min(k, n - 2)
    removed = rng.choice(np.arange(1, n - 1), k, replace=False)
    return sorted(set(range(n)) - set(removed.tolist()))


# ------------------------------------------------------------------ GT subset for removed views
def build_gt_subset(level, ds, seq, kept):
    root = f"{AUG}/corrupt_gt/drop_{level}"
    os.makedirs(root, exist_ok=True)
    link = f"{root}/dust3r"
    if not os.path.islink(link):
        try:
            os.symlink(f"{EASI3R}/dust3r", link)
        except FileExistsError:
            pass
    if ds == "sintel":
        for sub, ext in (("camdata_left", "cam"), ("depth", "dpt")):
            src = sorted(glob.glob(f"{EDATA}/sintel/training/{sub}/{seq}/*.{ext}"))
            d = f"{root}/data/sintel/training/{sub}/{seq}"
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(f"{d}/*"):
                os.remove(f)
            for i in kept:
                os.symlink(src[i], f"{d}/{os.path.basename(src[i])}")
        return
    if ds == "bonn":
        sd, gtn, dsub = f"{EDATA}/bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}", "groundtruth_110.txt", "depth_110"
        dd = f"{root}/data/bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}"
    else:
        sd, gtn, dsub = f"{EDATA}/tum/{seq}", "groundtruth_all_stride30.txt", None
        dd = f"{root}/data/tum/{seq}"
    os.makedirs(dd, exist_ok=True)
    rows = [l for l in open(f"{sd}/{gtn}").read().splitlines() if l.strip() and not l.startswith("#")]
    assert len(rows) == len(frame_paths(ds, seq)), (ds, seq, len(rows))
    open(f"{dd}/{gtn}", "w").write("\n".join(rows[i] for i in kept) + "\n")
    if dsub:
        src = sorted(glob.glob(f"{sd}/{dsub}/*.png"))
        os.makedirs(f"{dd}/{dsub}", exist_ok=True)
        for f in glob.glob(f"{dd}/{dsub}/*"):
            os.remove(f)
        for i in kept:
            os.symlink(src[i], f"{dd}/{dsub}/{os.path.basename(src[i])}")


# ------------------------------------------------------------------ driver
def run_scene(args):
    ds, seq, corrs, other_pool = args
    sid = f"{ds}__{seq}"
    paths = frame_paths(ds, seq)
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    names = [os.path.basename(p) for p in paths]
    others = [p for p in other_pool if f"/{seq}/" not in p]
    log, tiles = [], []
    mid = len(frames) // 2
    for c in corrs:
        row = [frames[mid]]
        for lvl in (1, 2, 3):
            rng = np.random.default_rng(video_seed(sid, c, lvl))
            p = LEVELS[c][lvl]
            idx = list(range(len(frames)))
            meta = {}
            if c == "lowres":
                out = c_lowres(frames, p, rng)
            elif c == "mask":
                out = c_mask(frames, p, rng)
            elif c == "corrupt":
                out, bad = c_corrupt(frames, p, rng, others)
                meta = {"corrupted_frames": [names[i] for i in bad]}
            elif c == "noise":
                out = c_noise(frames, p, rng)
            elif c == "blur":
                out = c_blur(frames, p, rng)
            else:  # drop
                idx = drop_indices(len(frames), p, rng)
                out = [frames[i] for i in idx]
                meta = {"kept_indices": idx, "kept_frames": [names[i] for i in idx], "n_source": len(frames)}
                build_gt_subset(lvl, ds, seq, idx)
            d = f"{AUG}/corrupt/{c}_{lvl}/{ds}/{seq}"
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(f"{d}/*.png"):
                os.remove(f)
            for i, x in zip(idx, out):
                assert x.shape == frames[0].shape and x.dtype == np.uint8
                Image.fromarray(x).save(f"{d}/{names[i]}")
            if meta:
                os.makedirs(f"{AUG}/corrupt/{c}_{lvl}/meta", exist_ok=True)
                json.dump(meta, open(f"{AUG}/corrupt/{c}_{lvl}/meta/{sid}.json", "w"), indent=1)
            assert len(glob.glob(f"{d}/*.png")) == len(idx)
            # preview tile: middle source frame, or the nearest kept frame for drop
            j = min(range(len(idx)), key=lambda t: abs(idx[t] - mid))
            row.append(out[j])
            log.append(f"{c}_{lvl}:{len(idx)}")
        tiles.append(np.concatenate(row, 1))
    grid = np.concatenate(tiles, 0)
    im = Image.fromarray(grid)
    im.thumbnail((2400, 2400))
    im.save(f"{AUG}/previews/{sid}_corrupt.jpg", quality=88)
    msg = f"{sid} ({len(frames)} fr): " + " ".join(log)
    print(msg, flush=True)
    return len(corrs) * 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--corrs", default=",".join(CORRS))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    scenes = all_scenes()
    # pool of frames for the "frame from another sequence" corruption (all datasets)
    other_pool = [p for ds, seq in scenes for p in frame_paths(ds, seq)[::10]]
    if a.only:
        keep = set(a.only.split(","))
        scenes = [s for s in scenes if f"{s[0]}__{s[1]}" in keep]
    os.makedirs(f"{AUG}/previews", exist_ok=True)
    corrs = a.corrs.split(",")
    with Pool(min(a.jobs, len(scenes))) as pool:
        n = sum(pool.map(run_scene, [(ds, seq, corrs, other_pool) for ds, seq in scenes], chunksize=1))
    print(f"done: {n} clips")


if __name__ == "__main__":
    main()
