"""Patch a TTT3R checkout so its eval launchers run in our envs. Running it twice is a no-op.
Usage: python patch_ttt3r.py <TTT3R repo>

1. RoPE fallback accepts negative positions.
   CUT3R/TTT3R put the pose token at position -1. The compiled cuRoPE kernel computes cos/sin(pos * freq) directly,
   so -1 is fine there. The PyTorch fallback (used whenever curope isn't built for the GPU) instead looks positions
   up in a cos/sin table with F.embedding, and row -1 is out of range:
       Indexing.cu: indexSelectLargeIndex ... Assertion `srcIndex < srcSelectDimSize` failed.
   We append a forward() that computes cos/sin from the positions (identical values for positions >= 0). It only
   touches the fallback class, not cuRoPE2D.
2. matplotlib >= 3.9 removed matplotlib.cm.get_cmap, which TTT3R's colorize helpers call (video_depth's
   save_depth_maps crashes with "module 'matplotlib.cm' has no attribute 'get_cmap'"). We swap in
   matplotlib.colormaps[name], available since matplotlib 3.5.
"""
import pathlib
import sys

MARK = "# ROB535 patch: RoPE fallback accepts negative positions"
PATCH = f'''

{MARK}
if hasattr(RoPE2D, "get_cos_sin"):  # PyTorch fallback only; cuRoPE2D handles negatives already

    def _rope2d_forward_any_pos(self, tokens, positions):
        assert tokens.size(3) % 2 == 0, "number of dimensions should be a multiple of two"
        assert positions.ndim == 3 and positions.shape[-1] == 2  # Batch, Seq, 2
        D = tokens.size(3) // 2
        inv_freq = 1.0 / (self.base ** (torch.arange(0, D, 2, device=tokens.device).float() / D))

        def rope1d(t, p):
            f = p.float()[..., None] * inv_freq  # B, N, D/2
            f = torch.cat((f, f), dim=-1).to(t.dtype)[:, None]  # B, 1, N, D
            return t * f.cos() + self.rotate_half(t) * f.sin()

        y, x = tokens.chunk(2, dim=-1)
        return torch.cat((rope1d(y, positions[:, :, 0]), rope1d(x, positions[:, :, 1])), dim=-1)

    RoPE2D.forward = _rope2d_forward_any_pos
'''
OLD_CMAP = "cm.get_cmap(cmap_name)"
NEW_CMAP = '__import__("matplotlib").colormaps[cmap_name]'
CMAP_FILES = ["eval/video_depth/utils.py", "eval/relpose/utils.py", "src/dust3r/viz.py", "viser_utils.py"]


def patch_rope(repo):
    f = repo / "src/croco/models/pos_embed.py"
    src = f.read_text()
    if MARK in src:
        print(f"rope: already patched {f}")
        return
    assert "class RoPE2D" in src and "def get_cos_sin" in src, f"unexpected layout, not patching {f}"
    f.write_text(src + PATCH)
    print(f"rope: patched {f}")


def patch_cmap(repo):
    for rel in CMAP_FILES:
        f = repo / rel
        if not f.exists():
            continue
        src = f.read_text()
        n = src.count(OLD_CMAP)
        if n:
            f.write_text(src.replace(OLD_CMAP, NEW_CMAP))
        print(f"cmap: {rel}: {n} call(s) replaced")


if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    patch_rope(root)
    patch_cmap(root)
