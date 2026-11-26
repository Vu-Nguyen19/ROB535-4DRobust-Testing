"""Build one Easi3R/MonST3R/CUT3R-style data root per condition, made of symlinks only:

  $OUT/eval_roots/<cond>/
    dust3r -> manan/Easi3R/dust3r                (so rescore_pose.py can run from here)
    data/sintel/training/final/<seq>             -> condition frames
    data/sintel/training/{camdata_left,depth}/<seq> -> clean GT (kept-frame subset for drop_*)
    data/bonn/rgbd_bonn_dataset/rgbd_bonn_<seq>/{rgb_110, depth_110, groundtruth_110.txt}
    data/tum/<seq>/{rgb_all_stride30, groundtruth_all_stride30.txt}
                    + rgb_90 / groundtruth_90.txt aliases (TTT3R's 'tum' metadata key reads those names)

Every model reads images from here (Easi3R via EASI3R_DATA_ROOT, TTT3R via a data/ symlink, VGGT4D via
staged dirs) and every score reads GT from here, so pose/depth eval is identical across models.

Conditions: original | physics weather (fog/snow/rain _1.._3) | corruptions (lowres/mask/corrupt/drop/noise/blur
_1.._3), discovered from $AUG_DATA/{physics,corrupt}. Roots are written to $OUT/eval_roots.
Usage: python make_eval_roots.py [--sets original,physics,corrupt]
"""
import argparse
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "augment"))
from common import AUG, EASI3R, EDATA, all_scenes, scene_paths  # noqa: E402

OUT = os.environ["OUT"]
ROOTS = f"{OUT}/eval_roots"


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def conditions(sets):
    conds = {}
    if "original" in sets:
        conds["original"] = None
    for s, base in (("physics", f"{AUG}/physics"), ("corrupt", f"{AUG}/corrupt")):
        if s in sets:
            for d in sorted(glob.glob(f"{base}/*_[123]")):
                if os.path.basename(d).startswith("lowlight"):  # dropped (prototype only)
                    continue
                conds[os.path.basename(d)] = d
    return conds


def build(cond, base):
    root = f"{ROOTS}/{cond}"
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root)
    link(f"{EASI3R}/dust3r", f"{root}/dust3r")
    gt_base = f"{AUG}/corrupt_gt/{cond}/data" if cond.startswith("drop_") else EDATA
    n = 0
    for ds, seq in all_scenes():
        src_rgb = scene_paths(ds, seq)[0] if base is None else f"{base}/{ds}/{seq}"
        if not os.path.isdir(src_rgb) or not os.listdir(src_rgb):
            continue
        d = f"{root}/data"
        if ds == "sintel":
            link(src_rgb, f"{d}/sintel/training/final/{seq}")
            for sub in ("camdata_left", "depth"):
                link(f"{gt_base}/sintel/training/{sub}/{seq}", f"{d}/sintel/training/{sub}/{seq}")
        elif ds == "bonn":
            s = f"rgbd_bonn_dataset/rgbd_bonn_{seq}"
            link(src_rgb, f"{d}/bonn/{s}/rgb_110")
            link(f"{gt_base}/bonn/{s}/depth_110", f"{d}/bonn/{s}/depth_110")
            link(f"{gt_base}/bonn/{s}/groundtruth_110.txt", f"{d}/bonn/{s}/groundtruth_110.txt")
        else:
            link(src_rgb, f"{d}/tum/{seq}/rgb_all_stride30")
            link(f"{gt_base}/tum/{seq}/groundtruth_all_stride30.txt", f"{d}/tum/{seq}/groundtruth_all_stride30.txt")
            link(src_rgb, f"{d}/tum/{seq}/rgb_90")
            link(f"{gt_base}/tum/{seq}/groundtruth_all_stride30.txt", f"{d}/tum/{seq}/groundtruth_90.txt")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="original,physics,corrupt")
    a = ap.parse_args()
    conds = conditions(a.sets.split(","))
    for cond, base in conds.items():
        print(f"{cond:<22} {build(cond, base)} scenes")
    print(f"{len(conds)} condition roots in {ROOTS}")


if __name__ == "__main__":
    main()
