"""Collect every model x condition x dataset result under $OUT/results/models into one table.

Per (model, condition, dataset): mean over sequences of ATE / RPE_t / RPE_r (rescore_pose.py) and
valid-pixel-weighted AbsRel / delta<1.25 (video_depth_eval.py, scale&shift), plus the ratio to the same
model's `original` on the SAME sequences (so partial runs still compare like with like).
Writes $OUT/results/models/summary.csv (long format) and summary.md (one table per dataset).
Usage: python summarize_models.py
"""
import csv
import glob
import json
import os

OUT = os.environ["OUT"]
RES = f"{OUT}/results/models"
FAMILY = ["original", "fog", "snow", "rain", "lowres", "mask", "corrupt", "drop", "noise", "blur"]
METRICS = [("ATE", "pose", "ATE"), ("RPE_t", "pose", "RPE_trans"), ("RPE_r", "pose", "RPE_rot"),
           ("AbsRel", "depth", "Abs Rel"), ("d1.25", "depth", "δ < 1.25")]


def cond_key(c):
    base = c.split("_")[0]
    return (FAMILY.index(base) if base in FAMILY else len(FAMILY), c)


def load(model, cond, ds):
    d = f"{RES}/{model}/{cond}/{ds}"
    per = {}
    p = f"{d}/pose_metrics.json"
    if os.path.exists(p):
        for s, v in json.load(open(p))["per_sequence"].items():
            if "ATE" in v:
                per.setdefault(s, {}).update(ATE=v["ATE"], RPE_t=v["RPE_trans"], RPE_r=v["RPE_rot"])
    p = f"{d}/video_depth_scale_shift.json"
    if os.path.exists(p):
        for s, v in json.load(open(p))["per_sequence"].items():
            per.setdefault(s, {}).update(AbsRel=v["Abs Rel"], **{"d1.25": v["δ < 1.25"]}, _w=v.get("valid_pixels", 1))
    return per


def agg(per, seqs, key):
    vals = [(per[s][key], per[s].get("_w", 1)) for s in seqs if s in per and key in per[s]]
    if not vals:
        return None
    if key in ("AbsRel", "d1.25"):
        return sum(v * w for v, w in vals) / sum(w for _, w in vals)
    return sum(v for v, _ in vals) / len(vals)


def main():
    rows = []
    for mdir in sorted(glob.glob(f"{RES}/*/")):
        model = os.path.basename(mdir.rstrip("/"))
        conds = sorted((os.path.basename(c.rstrip("/")) for c in glob.glob(f"{mdir}*/")), key=cond_key)
        for ds in ("sintel", "bonn", "tum"):
            base = load(model, "original", ds)
            for cond in conds:
                per = load(model, cond, ds)
                if not per:
                    continue
                seqs = sorted(per)
                row = dict(model=model, dataset=ds, condition=cond, n_seq=len(seqs))
                for name, _, _ in METRICS:
                    # baseline over the sequences that have THIS metric here (pose and depth can differ mid-run)
                    have = [s for s in seqs if name in per[s]]
                    v = agg(per, have, name)
                    b = agg(base, have, name) if base else None
                    row[name] = v
                    row[name + "_ratio"] = (v / b) if (v is not None and b) else None
                rows.append(row)
    if not rows:
        print("no results yet")
        return
    keys = list(rows[0])
    with open(f"{RES}/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "" if v is None else f"{v:.4f}"
    lines = ["# Robustness of VGGT4D / Easi3R / TTT3R on augmented Sintel, Bonn, TUM",
             "", "Each cell: metric (ratio to the same model on `original`, same sequences). "
             "Depth = scale&shift aligned; TUM has pose only.", ""]
    models = sorted({r["model"] for r in rows})
    for ds in ("sintel", "bonn", "tum"):
        sub = [r for r in rows if r["dataset"] == ds]
        if not sub:
            continue
        mets = [m for m, kind, _ in METRICS if ds != "tum" or kind == "pose"]
        lines += [f"## {ds}", "", "| condition | " + " | ".join(f"{m} {k}" for m in models for k in mets) + " |",
                  "|---|" + "---|" * (len(models) * len(mets))]
        for cond in sorted({r["condition"] for r in sub}, key=cond_key):
            cells = []
            for m in models:
                r = next((x for x in sub if x["model"] == m and x["condition"] == cond), None)
                for k in mets:
                    if r is None or r[k] is None:
                        cells.append("")
                    else:
                        ratio = r[k + "_ratio"]
                        cells.append(fmt(r[k]) + (f" ({ratio:.2f}x)" if ratio and cond != "original" else ""))
            lines.append(f"| {cond} | " + " | ".join(cells) + " |")
        lines.append("")
    open(f"{RES}/summary.md", "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {RES}/summary.md and summary.csv")


if __name__ == "__main__":
    main()
