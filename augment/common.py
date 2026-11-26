"""Paths, scene list and GT readers shared by the augmentation and evaluation scripts.

Environment (set by env.sh):
  TEAM      team shared dir; clean data + GT are read from $TEAM/manan/Easi3R/data
  AUG_DATA  where the augmented datasets are written / read (physics/, corrupt/, corrupt_gt/, previews/)
"""
import glob
import os

import numpy as np
from PIL import Image

TEAM = os.environ["TEAM"]
EASI3R = f"{TEAM}/manan/Easi3R"
EDATA = f"{EASI3R}/data"
AUG = os.environ["AUG_DATA"]

# Evaluation subsets used by the team's scripts (manan/Easi3R/dust3r/eval_metadata.py)
SINTEL_SEQS = ["alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4", "market_2",
               "market_5", "market_6", "shaman_3", "sleeping_1", "sleeping_2", "temple_2", "temple_3"]
BONN_SEQS = ["balloon2", "crowd2", "crowd3", "person_tracking2", "synchronous"]
SINTEL_TAG = 202021.25


def all_scenes():
    """Sintel 14 + Bonn 5 (MonST3R rgb_110) + TUM 8 (fr3, stride 30, VGGT4D protocol) = 27 scenes."""
    tum = sorted(os.path.basename(p) for p in glob.glob(f"{EDATA}/tum/rgbd_dataset_freiburg3_*"))
    return [("sintel", s) for s in SINTEL_SEQS] + [("bonn", s) for s in BONN_SEQS] + [("tum", s) for s in tum]


def scene_paths(ds, seq):
    """-> (rgb dir, depth dir, rgb glob, depth glob) of the clean scene."""
    if ds == "sintel":
        return f"{EDATA}/sintel/training/final/{seq}", f"{EDATA}/sintel/training/depth/{seq}", "*.png", "*.dpt"
    if ds == "bonn":
        d = f"{EDATA}/bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}"
        return f"{d}/rgb_110", f"{d}/depth_110", "*.png", "*.png"
    d = f"{EDATA}/tum/{seq}"
    return f"{d}/rgb_all_stride30", f"{d}/depth_all_stride30", "*.png", "*.png"


def read_depth(ds, path):
    """Metric depth in meters, 0 where invalid (Sintel .dpt, Bonn/TUM 16-bit png / 5000)."""
    if ds == "sintel":
        with open(path, "rb") as f:
            assert np.fromfile(f, np.float32, 1)[0] == SINTEL_TAG, path
            w = int(np.fromfile(f, np.int32, 1)[0])
            h = int(np.fromfile(f, np.int32, 1)[0])
            return np.fromfile(f, np.float32, -1).reshape(h, w)
    d = np.asarray(Image.open(path)).astype(np.float32)
    assert d.max() > 255, f"expected 16-bit depth png: {path}"
    return d / 5000.0
