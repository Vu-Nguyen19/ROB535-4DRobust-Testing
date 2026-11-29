"""Idempotent fix for VGGT4D's dynamic-mask refinement on corrupted input.

    python setup/patch_vggt4d.py $TEAM/manan/VGGT4D

refine_dyn_mask.py clusters each frame's coarse dynamic points with KMeans(n_clusters=30). A frame replaced by
black or noise (the `corrupt` condition) can have fewer than 30 such points, and KMeans then raises
"Found array with 0 sample(s)", which aborts the whole run. Such a frame has nothing dynamic to refine, so it now
gets an empty mask. Frames with >= 30 points take the unchanged path, so clean results are not affected.
"""
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
path = os.path.join(root, "vggt4d", "masks", "refine_dyn_mask.py")
src = open(path).read()
MARK = "nothing dynamic to refine"
old = """        n_clusters = 30
        kmeans = KMeans("""
new = """        n_clusters = 30
        if dyn_pts.shape[0] < n_clusters:  # e.g. a replaced (black/noise) frame: nothing dynamic to refine
            return torch.zeros(h_img, w_img, dtype=torch.bool)
        kmeans = KMeans("""

if MARK in src:
    print("refine_dyn_mask already patched")
elif src.count(old) == 1:
    open(path, "w").write(src.replace(old, new))
    print("patched", path)
else:
    sys.exit(f"WARNING: KMeans call not found in {path}, not patched")
