"""DAVIS-2016 (20 val seqs) version of Vu's corrupt_images.py, for the motion-segmentation robustness eval.

Reuses the corruption functions, levels and per-clip seeds from corrupt_images.py unchanged
(seed = crc32("davis__<seq>|<corr>|<level>")). Weather is not made: DAVIS has no GT depth / camera.
Frames are written as PNG (lossless) under their original stem.

Output, one data root per condition (usable as EASI3R_DATA_ROOT, and as VGGT4D input):
  $AUG_DATA/corrupt_davis/<corr>_<l>/davis/DAVIS/JPEGImages/480p/<seq>/<stem>.png   corrupted frames
  .../Annotations/480p/<seq>/      GT masks (symlinks; for drop only the kept frames, so the
                                   order-based davis_mask_eval.py scores exactly those frames)
  .../masked_images/480p/<seq>/<stem>.png -> clean masked_images/<stem>.jpg
                                   (Easi3R looks these up by the frame's own filename)
  $AUG_DATA/corrupt_davis/<corr>_<l>/meta/<seq>.json   corrupted / kept frames
  $AUG_DATA/corrupt_davis/previews/<seq>.jpg

Usage: source env.sh; $AUG_PY augment/corrupt_davis.py [--corrs lowres,...] [--jobs N]   (needs env.sh: TEAM, AUG_DATA)
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EDATA  # noqa: E402
from corrupt_images import (CORRS, LEVELS, c_blur, c_corrupt, c_lowres, c_mask, c_noise,  # noqa: E402
                            drop_indices)
from physics_weather import video_seed  # noqa: E402

DAVIS16 = ['blackswan', 'bmx-trees', 'breakdance', 'camel', 'car-roundabout', 'car-shadow', 'cows',
           'dance-twirl', 'dog', 'drift-chicane', 'drift-straight', 'goat', 'horsejump-high',
           'kite-surf', 'libby', 'motocross-jump', 'paragliding-launch', 'parkour',
           'scooter-black', 'soapbox']
SRC = f"{EDATA}/davis/DAVIS"
OUT = f"{os.environ['AUG_DATA']}/corrupt_davis"


def frames_of(seq):
    return sorted(glob.glob(f"{SRC}/JPEGImages/480p/{seq}/*.jpg"))


def link_list(src_files, dst_dir, rename_ext=None):
    os.makedirs(dst_dir, exist_ok=True)
    for f in glob.glob(f"{dst_dir}/*"):
        os.remove(f)
    for s in src_files:
        name = os.path.basename(s)
        if rename_ext:
            name = os.path.splitext(name)[0] + rename_ext
        os.symlink(s, f"{dst_dir}/{name}")


def run_seq(args):
    seq, corrs, other_pool = args
    sid = f"davis__{seq}"
    paths = frames_of(seq)
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    annos = sorted(glob.glob(f"{SRC}/Annotations/480p/{seq}/*.png"))
    masked = sorted(glob.glob(f"{SRC}/masked_images/480p/{seq}/*"))
    assert len(annos) == len(frames) == len(masked), (seq, len(annos), len(frames), len(masked))
    others = [p for p in other_pool if f"/{seq}/" not in p]
    mid = len(frames) // 2
    tiles, log = [], []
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
                meta = {"corrupted_frames": [stems[i] + ".png" for i in bad]}
            elif c == "noise":
                out = c_noise(frames, p, rng)
            elif c == "blur":
                out = c_blur(frames, p, rng)
            else:  # drop
                idx = drop_indices(len(frames), p, rng)
                out = [frames[i] for i in idx]
                meta = {"kept_indices": idx, "kept_frames": [stems[i] + ".png" for i in idx],
                        "n_source": len(frames)}
            root = f"{OUT}/{c}_{lvl}/davis/DAVIS"
            d = f"{root}/JPEGImages/480p/{seq}"
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(f"{d}/*"):
                os.remove(f)
            for i, x in zip(idx, out):
                assert x.shape == frames[0].shape and x.dtype == np.uint8
                Image.fromarray(x).save(f"{d}/{stems[i]}.png")
            link_list([annos[i] for i in idx], f"{root}/Annotations/480p/{seq}")
            link_list([masked[i] for i in idx], f"{root}/masked_images/480p/{seq}", rename_ext=".png")
            if meta:
                os.makedirs(f"{OUT}/{c}_{lvl}/meta", exist_ok=True)
                json.dump(meta, open(f"{OUT}/{c}_{lvl}/meta/{seq}.json", "w"), indent=1)
            assert len(glob.glob(f"{d}/*.png")) == len(idx) == len(os.listdir(f"{root}/Annotations/480p/{seq}"))
            j = min(range(len(idx)), key=lambda t: abs(idx[t] - mid))
            row.append(out[j])
            log.append(f"{c}_{lvl}:{len(idx)}")
        tiles.append(np.concatenate(row, 1))
    im = Image.fromarray(np.concatenate(tiles, 0))
    im.thumbnail((2400, 2400))
    im.save(f"{OUT}/previews/{seq}.jpg", quality=88)
    print(f"{seq} ({len(frames)} fr): " + " ".join(log), flush=True)
    return len(corrs) * 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrs", default=",".join(CORRS))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    corrs = a.corrs.split(",")
    os.makedirs(f"{OUT}/previews", exist_ok=True)
    # "frame from another sequence" pool: other DAVIS-2016 sequences
    other_pool = [p for s in DAVIS16 for p in frames_of(s)[::10]]
    with Pool(min(a.jobs, len(DAVIS16))) as pool:
        n = sum(pool.map(run_seq, [(s, corrs, other_pool) for s in DAVIS16], chunksize=1))
    print(f"done: {n} clips in {OUT}")


if __name__ == "__main__":
    main()
