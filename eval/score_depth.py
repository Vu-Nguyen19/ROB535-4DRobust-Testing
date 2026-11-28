"""Score video depth for one condition/dataset with BOTH alignments (scale_shift, scale) in one process.

Same protocol and output files as the team's manan_easi3r/eval/video_depth_eval.py, whose GT readers and sequence
filter are imported (not copied), and the same dust3r.depth_eval.depth_evaluation call and arguments. Faster
because:
  - one interpreter and one `dust3r` import (~46 s on Great Lakes) instead of one per alignment;
  - each sequence is loaded and resized once;
  - the LAD scale&shift fit (1000 Adam steps over every valid pixel of the sequence) runs on the GPU when the
    scoring env can use it: ~140 s per Sintel sequence on CPU vs ~3 s on a V100, same numbers to ~1e-7.
Writes <pred_root>/video_depth_{scale_shift,scale}.json.
Usage: python score_depth.py --pred_root P --dataset sintel|bonn --data_root D --easi3r_repo E --team_eval DIR
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ALIGNS = ("scale_shift", "scale")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_root", required=True)
    ap.add_argument("--dataset", choices=["sintel", "bonn"], required=True)
    ap.add_argument("--data_root", required=True, help="folder containing sintel/ and bonn/ (GT is always clean)")
    ap.add_argument("--easi3r_repo", required=True)
    ap.add_argument("--team_eval", required=True, help="folder with the team's video_depth_eval.py")
    a = ap.parse_args()

    sys.path.insert(0, a.easi3r_repo)
    sys.path.insert(0, a.team_eval)
    import torch
    from dust3r.depth_eval import depth_evaluation
    import video_depth_eval as vde

    seqs = sorted(d for d in os.listdir(a.pred_root)
                  if os.path.isdir(os.path.join(a.pred_root, d)) and glob.glob(f"{a.pred_root}/{d}/frame_*.npy"))
    if a.dataset == "bonn":
        seqs = [s for s in seqs if s in vde.BONN_SEQS]
    use_gpu = torch.cuda.is_available()
    print(f"scoring {len(seqs)} {a.dataset} sequences on {'GPU' if use_gpu else 'CPU'}")

    per_seq = {al: {} for al in ALIGNS}
    for seq in seqs:
        gfiles, reader = vde.gt_files(a.dataset, a.data_root, seq)
        pfiles = sorted(glob.glob(f"{a.pred_root}/{seq}/frame_*.npy"))
        if not gfiles:
            print(f"[skip] no GT for {seq}")
            continue
        n = min(len(gfiles), len(pfiles))
        if len(gfiles) != len(pfiles):
            print(f"[warn] {seq}: {len(pfiles)} pred vs {len(gfiles)} GT frames, using first {n}")
        gt = np.stack([reader(f) for f in gfiles[:n]])
        pr = np.stack([cv2.resize(np.load(f), (gt.shape[2], gt.shape[1]), interpolation=cv2.INTER_CUBIC)
                       for f in pfiles[:n]])
        for al in ALIGNS:
            kw = dict(max_depth=70, use_gpu=use_gpu)
            if a.dataset == "sintel":
                kw["post_clip_max"] = 70
            if al == "scale_shift":
                kw["align_with_lad2"] = True
            res, *_ = depth_evaluation(pr.copy(), gt.copy(), **kw)
            res = {k: float(v) for k, v in res.items()}
            per_seq[al][seq] = res
            print(f"{seq:<20} {al:<11} AbsRel={res['Abs Rel']:.4f} d<1.25={res['δ < 1.25']:.4f}")

    for al in ALIGNS:
        ps = per_seq[al]
        if not ps:
            print(f"{a.dataset} ({al}): no sequences scored")
            continue
        keys = [k for k in next(iter(ps.values())) if k != "valid_pixels"]
        w = [m["valid_pixels"] for m in ps.values()]
        avg = {k: float(np.average([m[k] for m in ps.values()], weights=w)) for k in keys}
        print(f"{a.dataset} ({al}, {len(ps)} seqs):", json.dumps(avg))
        out = os.path.join(a.pred_root, f"video_depth_{al}.json")
        with open(out, "w") as f:
            json.dump({"dataset": a.dataset, "align": al, "n_seqs": len(ps), "average": avg, "per_sequence": ps},
                      f, indent=2)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
