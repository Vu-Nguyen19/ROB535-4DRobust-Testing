"""Physics-based fog / snow / rain for Sintel, Bonn and TUM clips (GT depth + GT camera; pixels never move,
so GT depth and poses stay exact).

Per video (scene x condition x level) everything random is drawn from its own seed (crc32 of the name), so no
two videos share a falling pattern: particle positions, wind direction/speed, fall speed, flake/drop sizes,
lens flakes/drops are all re-drawn.

Camera: Sintel camdata_left (world Z up). TUM groundtruth = colour-camera pose (world Z up, verified by
reprojecting GT depth). Bonn groundtruth = mocap marker pose -> camera via the official T_ros @ T_m (matches a
reprojection fit to a few degrees). Gravity = world -Z when the cameras are roughly upright in it, otherwise the
mean camera-down direction. Particles live in a box around all camera frusta and wrap around its edges, so
long clips (TUM stride 30 = ~1 s between frames) keep a steady-state snowfall.
Indoor scenes (Bonn/TUM, a few metres deep) use visibilities x0.25 so the levels stay meaningful.

Usage: python physics_weather.py [--only ds__seq,...] [--conds fog,snow,rain] [--jobs N] [--no-preview]
Output: $AUG_DATA/physics/<cond>_<level>/<ds>/<seq>/<original filename>.png, previews/<id>_physics.mp4/.jpg
"""
import argparse
import glob
import os
import zlib
from multiprocessing import Pool

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from common import AUG, EDATA, all_scenes, read_depth, scene_paths

cv2.setNumThreads(1)
APERTURE = 0.02
BLUR_BINS = [0.0, 1.0, 3.0, 8.0, 20.0, 60.0]

FOG = {1: 150.0, 2: 50.0, 3: 18.0}                                                        # visibility m
SNOW = {1: (0.5, 300.0, 0, 0.3), 2: (1.5, 100.0, 3, 0.55), 3: (4.0, 40.0, 8, 0.8)}        # /m^3, vis, lens, grade
RAIN = {1: (30.0, 600.0, 0, 0.3, 0.30), 2: (100.0, 200.0, 2, 0.55, 0.38), 3: (300.0, 70.0, 5, 0.8, 0.45)}
FOG_AIR = np.array([196.0, 199.0, 203.0])
SNOW_AIR = np.array([205.0, 210.0, 218.0])
RAIN_AIR = np.array([150.0, 156.0, 162.0])
FLAKE_RGB = np.array([248.0, 250.0, 255.0])
RAIN_RGB = np.array([225.0, 230.0, 236.0])

K_INDOOR = {"bonn": (542.822841, 542.576870, 315.593520, 237.756098), "tum": (535.4, 539.2, 320.1, 247.6)}
_T_ROS = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
_T_M = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098],
                 [-0.3009, 0.6147, -0.8085, 0.0111], [0, 0, 0, 1.0]])
BONN_FIX = _T_ROS @ _T_M
_u, _, _vt = np.linalg.svd(BONN_FIX[:3, :3])
BONN_FIX[:3, :3] = _u @ _vt  # T_m is slightly non-orthonormal


# ------------------------------------------------------------------ scene loading
def read_sintel_cam(path):
    with open(path, "rb") as f:
        assert abs(np.fromfile(f, np.float32, 1)[0] - 202021.25) < 1e-3, path
        k = np.fromfile(f, np.float64, 9).reshape(3, 3)
        n = np.fromfile(f, np.float64, 12).reshape(3, 4)
    return k, n  # x_cam = n @ [x_world, 1]


def fill_holes(dep):
    """Kinect holes (0): inpaint inverse depth at 1/4 resolution, only inside holes."""
    valid = dep > 0
    if valid.all():
        return dep
    disp = np.where(valid, 1.0 / np.maximum(dep, 1e-3), 0).astype(np.float32)
    small = cv2.resize(disp, (dep.shape[1] // 4, dep.shape[0] // 4), interpolation=cv2.INTER_NEAREST)
    smask = cv2.resize((~valid).astype(np.uint8), (dep.shape[1] // 4, dep.shape[0] // 4), interpolation=cv2.INTER_NEAREST)
    lo, hi = disp[valid].min(), disp[valid].max()
    f = cv2.inpaint(small, smask, 3, cv2.INPAINT_NS)
    f = np.clip(cv2.resize(f, (dep.shape[1], dep.shape[0]), interpolation=cv2.INTER_LINEAR), lo, hi)
    return np.where(valid, dep, 1.0 / f).astype(np.float32)


def load_scene(ds, seq):
    rgb_dir, dep_dir, rg, dg = scene_paths(ds, seq)
    fpaths, dpaths = sorted(glob.glob(f"{rgb_dir}/{rg}")), sorted(glob.glob(f"{dep_dir}/{dg}"))
    assert fpaths and len(fpaths) == len(dpaths), (ds, seq)
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in fpaths]
    depths = np.stack([fill_holes(read_depth(ds, p).astype(np.float32)) for p in dpaths])
    if ds == "sintel":
        cams = [read_sintel_cam(p) for p in sorted(glob.glob(f"{EDATA}/sintel/training/camdata_left/{seq}/*.cam"))]
        times = np.arange(len(frames)) / 24.0
        shutter, vis_scale = 0.5 / 24.0, 1.0
    else:
        d = os.path.dirname(rgb_dir)
        gt = np.loadtxt(f"{d}/groundtruth_110.txt" if ds == "bonn" else f"{d}/groundtruth_all_stride30.txt")
        assert len(gt) == len(frames), (ds, seq, len(gt), len(frames))
        fx, fy, cx, cy = K_INDOOR[ds]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        cams = []
        for row in gt:
            c2w = np.eye(4)
            c2w[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
            c2w[:3, 3] = row[1:4]
            if ds == "bonn":
                c2w = c2w @ BONN_FIX
            cams.append((k, np.linalg.inv(c2w)[:3]))
        times = np.array([float(os.path.splitext(os.path.basename(p))[0]) for p in fpaths])
        times -= times[0]
        shutter, vis_scale = 1 / 60.0, 0.25
    assert len(cams) == len(frames)
    # gravity: world -Z if the cameras are upright in it, else the mean camera-down direction
    down = np.mean([n[:, :3].T @ np.array([0, 1.0, 0]) for _, n in cams], 0)
    down /= np.linalg.norm(down)
    g = np.array([0, 0, -1.0]) if down @ np.array([0, 0, -1.0]) > 0.5 else down
    rg_, _ = Rotation.align_vectors([[0, 0, -1.0]], [g])
    rgm = rg_.as_matrix()  # x' = rgm @ x has gravity along -Z
    cams = [(k, np.concatenate([n[:, :3] @ rgm.T, n[:, 3:]], 1)) for k, n in cams]
    return dict(ds=ds, seq=seq, id=f"{ds}__{seq}", fpaths=fpaths, frames=frames, depths=depths, cams=cams,
                times=times, shutter=shutter, vis_scale=vis_scale, gravity=g)


# ------------------------------------------------------------------ shared pieces
def project(k, n, xw):
    xc = xw @ n[:, :3].T + n[:, 3]
    z = xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k[0, 0] * xc[:, 0] / z + k[0, 2]
        v = k[1, 1] * xc[:, 1] / z + k[1, 2]
    return u, v, z


def frustum_box(cams, zmax):
    pts = []
    for k, n in cams:
        r, t = n[:, :3], n[:, 3]
        w, h = 2 * k[0, 2], 2 * k[1, 2]
        for z in (0.05, zmax):
            for u, v in ((0, 0), (w, 0), (0, h), (w, h)):
                xc = np.array([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z])
                pts.append(r.T @ (xc - t))
    lo, hi = np.min(pts, 0) - 0.5, np.max(pts, 0) + 0.5
    return lo, hi


def haze(x, dep, vis, air):
    t = np.exp(-3.912 / vis * dep)[..., None]
    return x * t + air * (1 - t), t


def grade(x, g, sat=0.45, con=0.3, wb=(0.97, 0.99, 1.04), expo=1.0):
    gray = x.mean(2, keepdims=True)
    x = gray + (x - gray) * (1 - sat * g)
    x = x.mean() + (x - x.mean()) * (1 - con * g)
    return x * np.array(wb) ** g * expo


def video_seed(sid, cond, level):
    return zlib.crc32(f"{sid}|{cond}|{level}".encode())


def wind_vec(rng, speed):
    a = rng.uniform(0, 2 * np.pi)
    return np.array([np.cos(a), np.sin(a)]) * speed


class Particles:
    """Particles in a wrapping world box (gravity = -Z)."""

    def __init__(self, lo, hi, count, vel, rng, flutter=0.0):
        self.lo, self.size = lo, hi - lo
        self.p0 = lo + rng.random((count, 3)) * self.size
        self.vel, self.flutter = vel, flutter
        self.phase = rng.random((count, 2)) * 2 * np.pi
        self.freq = rng.uniform(0.5, 1.5, count)

    def pos(self, t):
        q = self.lo + np.mod(self.p0 + self.vel * t - self.lo, self.size)
        if self.flutter:
            q[:, 0] += self.flutter * np.sin(2 * np.pi * self.freq * t + self.phase[:, 0])
            q[:, 1] += self.flutter * np.cos(2 * np.pi * self.freq * t + self.phase[:, 1])
        return q


def sweep(sc, parts, i, zmax):
    """Projected particle positions at frame i and at shutter open (camera motion blended in)."""
    k, n = sc["cams"][i]
    t, sh = sc["times"][i], sc["shutter"]
    q, qp = parts.pos(t), parts.pos(t - sh)
    jump = np.any(np.abs(q - qp) > 0.5 * parts.size, 1)  # wrapped during the exposure
    u, v, z = project(k, n, q)
    if i > 0:
        kp, np_ = sc["cams"][i - 1]
        up, vp, _ = project(kp, np_, qp)
        u0, v0, _ = project(k, n, qp)
        frac = min(1.0, sh / max(t - sc["times"][i - 1], 1e-6))
        up, vp = u0 + (up - u0) * frac, v0 + (vp - v0) * frac
    else:
        up, vp, _ = project(k, n, qp)
    h, w = sc["depths"].shape[1:]
    ok = ~jump & (z > 0.08) & (z < zmax) & (u > -60) & (u < w + 60) & (v > -60) & (v < h + 60)
    ui, vi = np.clip(u.astype(int), 0, w - 1), np.clip(v.astype(int), 0, h - 1)
    ok &= z < sc["depths"][i][vi, ui]
    idx = np.nonzero(ok)[0]
    return idx, u[idx], v[idx], up[idx], vp[idx], z[idx], k[0, 0]


def draw(h, w, u, v, up, vp, width, a, sigma, aa=False):
    alpha = np.zeros((h, w), np.float32)
    for lo_b, hi_b in zip(BLUR_BINS[:-1], BLUR_BINS[1:]):
        sel = np.nonzero((sigma >= lo_b) & (sigma < hi_b))[0]
        if not len(sel):
            continue
        layer = np.zeros((h, w), np.float32)
        for j in sel:
            th = max(1, int(round(width[j])))
            if aa:
                cv2.line(layer, (int(up[j] * 4), int(vp[j] * 4)), (int(u[j] * 4), int(v[j] * 4)), float(a[j]), th,
                         cv2.LINE_AA, shift=2)
            else:
                cv2.line(layer, (int(up[j]), int(vp[j])), (int(u[j]), int(v[j])), float(a[j]), th)
        s = max(0.5 if aa else 0.6, 0.5 * (lo_b + hi_b))
        alpha = np.maximum(alpha, cv2.GaussianBlur(layer, (0, 0), s) * (1 + s * (0.1 if aa else 0.15)))
    return alpha


# ------------------------------------------------------------------ conditions
def render_fog(sc, level, seed):
    vis = FOG[level] * sc["vis_scale"]
    g = level / 3
    out = []
    for img, dep in zip(sc["frames"], sc["depths"]):
        x, t = haze(img.astype(np.float32), dep, vis, FOG_AIR)
        glow = cv2.GaussianBlur(np.clip(x - 200, 0, None), (0, 0), 25)
        x = grade(x + 0.6 * g * glow * (1 - t), g, sat=0.35, con=0.15, wb=(0.99, 1.0, 1.02))
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out, f"vis {vis:.1f} m"


def render_snow(sc, level, seed):
    density, vis, n_lens, g = SNOW[level]
    vis *= sc["vis_scale"]
    rng = np.random.default_rng(seed)
    depths, frames = sc["depths"], sc["frames"]
    h, w = depths.shape[1:]
    zmax = float(min(60.0, np.percentile(depths, 99.5)))
    lo, hi = frustum_box(sc["cams"], zmax)
    hi[2] += 1.5
    # shallow (indoor) scenes hold far less air in view: scale density so on-screen snow matches Sintel's
    density *= float(np.clip((40.0 / zmax) ** 2, 1.0, 64.0))
    count = int(density * np.prod(hi - lo))
    size_scale = rng.uniform(0.8, 1.25)
    rad = np.clip(rng.exponential(1.2e-3 * size_scale, count) + 0.8e-3, 0.8e-3, 6e-3)
    wind = wind_vec(rng, rng.uniform(0.1, 0.7))
    fall = rng.uniform(0.85, 1.2)
    vel = np.stack([wind[0] + rng.normal(0, 0.15, count), wind[1] + rng.normal(0, 0.15, count),
                    -rng.uniform(0.7, 1.4, count) * fall], 1)
    parts = Particles(lo, hi, count, vel, rng, flutter=0.12)
    bright = rng.uniform(0.75, 1.0, count)
    beta = 3.912 / vis
    z_focus = float(np.median(depths))
    T = sc["times"][-1] + 1e-3
    lens = [(rng.uniform(-0.8, T), rng.uniform(0.6, 1.9), rng.uniform(0, w), rng.uniform(0, h),
             rng.uniform(0.02, 0.06) * w, rng.uniform(0.6, 1.0)) for _ in range(int(n_lens * max(1, T / 2.0)))]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = []
    for i, (img, dep) in enumerate(zip(frames, depths)):
        x, _ = haze(img.astype(np.float32), dep, vis, SNOW_AIR)
        x = grade(x, g)
        idx, u, v, up, vp, z, f = sweep(sc, parts, i, zmax)
        r_px = np.maximum(f * rad[idx] / z, 0.9)
        coc = np.clip(f * APERTURE * np.abs(1 / z - 1 / z_focus), 0, 60)
        sigma = np.sqrt((0.5 * coc) ** 2 + 0.3)
        a = bright[idx] * np.clip(1.6 * (2 * r_px + 0.6) ** 2 / (2 * r_px + 0.6 + coc) ** 2, 0.25, 1.0)
        a *= 0.6 + 0.4 * np.exp(-beta * z)
        alpha = np.clip(draw(h, w, u, v, up, vp, 2 * r_px, a, sigma), 0, 0.95)[..., None]
        x = x * (1 - alpha) + FLAKE_RGB * alpha
        if lens:
            t = sc["times"][i]
            blurred = cv2.GaussianBlur(x, (0, 0), 9)
            m = np.zeros((h, w), np.float32)
            for s0, life, cx, cy, rr, asp in lens:
                age = t - s0
                if 0 <= age < life:
                    s = min(1.0, age / 0.12) * min(1.0, (life - age) / 0.33)
                    m = np.maximum(m, s * np.exp(-2.5 * (((xx - cx) / rr) ** 2 + ((yy - cy) / (rr * asp)) ** 2)))
            x = x * (1 - m[..., None]) + (0.6 * blurred + 0.4 * 245.0) * m[..., None]
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out, f"{count} flakes, vis {vis:.1f} m, wind {np.linalg.norm(wind):.2f} m/s"


def render_rain(sc, level, seed):
    density, vis, n_lens, g, opacity = RAIN[level]
    vis *= sc["vis_scale"]
    rng = np.random.default_rng(seed)
    depths, frames = sc["depths"], sc["frames"]
    h, w = depths.shape[1:]
    zmax = float(min(12.0, np.percentile(depths, 99.5)))
    lo, hi = frustum_box(sc["cams"], zmax)
    lo[2] -= 1.0
    hi[2] += 1.0
    count = int(density * np.prod(hi - lo))
    diam = np.clip(rng.exponential(0.8e-3 * rng.uniform(0.8, 1.25), count) + 0.5e-3, 0.5e-3, 5e-3)
    vt = np.clip(9.65 - 10.3 * np.exp(-600 * diam), 1.5, 9.5)  # Atlas et al. 1973
    wind = wind_vec(rng, rng.uniform(0.3, 2.5) * (0.5 + 0.5 * g))
    vel = np.stack([wind[0] + rng.normal(0, 0.2, count), wind[1] + rng.normal(0, 0.2, count), -vt], 1)
    parts = Particles(lo, hi, count, vel, rng)
    bright = rng.uniform(0.6, 1.0, count)
    beta = 3.912 / vis
    z_focus = float(np.median(depths))
    T = sc["times"][-1] + 1e-3
    lens = [(rng.uniform(-T, T), rng.uniform(0, w), rng.uniform(-0.1 * h, h), rng.uniform(0.015, 0.045) * w,
             rng.uniform(0.0, 36.0)) for _ in range(int(n_lens * max(1, T / 2.0)))]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = []
    for i, (img, dep) in enumerate(zip(frames, depths)):
        x, _ = haze(img.astype(np.float32), dep, vis, RAIN_AIR)
        x = grade(x, g, sat=0.4, con=0.15, wb=(0.97, 0.99, 1.03), expo=1 - 0.3 * g)
        idx, u, v, up, vp, z, f = sweep(sc, parts, i, zmax)
        width = f * diam[idx] / z
        coc = np.clip(f * APERTURE * np.abs(1 / z - 1 / z_focus), 0, 60)
        sigma = np.sqrt((0.5 * coc) ** 2 + 0.25)
        a = opacity * bright[idx] * np.clip(width / 0.6, 0.35, 1.0) * np.clip(1.5 / (1 + coc), 0.15, 1.0)
        a *= 0.5 + 0.5 * np.exp(-beta * z)
        alpha = np.clip(draw(h, w, u, v, up, vp, width, a, sigma, aa=True), 0, 0.8)[..., None]
        x = x * (1 - alpha) + RAIN_RGB * alpha
        if lens:
            t = sc["times"][i]
            blurred = cv2.GaussianBlur(x, (0, 0), 14)
            mapx, mapy = xx.copy(), yy.copy()
            m = np.zeros((h, w), np.float32)
            rim = np.zeros((h, w), np.float32)
            for s0, cx, cy, rr, speed in lens:
                age = t - s0
                if age < 0:
                    continue
                cyy = cy + speed * age
                ang = np.arctan2(yy - cyy, xx - cx)
                wob = 1 + 0.12 * np.sin(3 * ang + cx) + 0.08 * np.sin(5 * ang + cy)
                d = np.sqrt(((xx - cx) / rr) ** 2 + ((yy - cyy) / (rr * 1.15)) ** 2) / wob
                if not (d < 1.2).any():
                    continue
                s = min(1.0, (age + 0.04) / 0.16)
                mm = 0.85 * s * np.clip((1.1 - d) / 0.6, 0, 1) ** 1.5
                sel = mm > m
                mapx[sel] = cx - (xx[sel] - cx) * 1.6
                mapy[sel] = cyy - (yy[sel] - cyy) * 1.6
                m = np.maximum(m, mm)
                rim = np.maximum(rim, s * np.exp(-((d - 0.95) / 0.08) ** 2))
            refr = cv2.remap(blurred, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            refr = cv2.GaussianBlur(refr, (0, 0), 4) * 1.05 + 5
            m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
            rim = cv2.GaussianBlur(rim, (0, 0), 3)[..., None]
            x = (x * (1 - m) + refr * m) * (1 - 0.08 * rim)
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out, f"{count} drops, vis {vis:.1f} m, wind {np.linalg.norm(wind):.2f} m/s"


RENDER = {"fog": render_fog, "snow": render_snow, "rain": render_rain}


# ------------------------------------------------------------------ driver
def save_preview(sc, conds, results):
    """Grid video: rows = conditions, columns = original | level 1 | level 2 | level 3 (half size)."""
    orig = np.stack(sc["frames"])
    rows = [np.concatenate([orig] + [np.stack(results[(c, l)]) for l in (1, 2, 3)], 2) for c in conds]
    vid = np.concatenate(rows, 1)
    vid = np.stack([cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA) for f in vid])
    vid = vid[:, : vid.shape[1] // 16 * 16, : vid.shape[2] // 16 * 16]
    fps = {"sintel": 12, "bonn": 15, "tum": 3}[sc["ds"]]
    iio.imwrite(f"{AUG}/previews/{sc['id']}_physics.mp4", vid, fps=fps, codec="libx264")
    Image.fromarray(vid[len(vid) // 2]).save(f"{AUG}/previews/{sc['id']}_physics.jpg", quality=90)


def run_scene(args):
    ds, seq, conds, preview = args
    sc = load_scene(ds, seq)
    results, log = {}, []
    for c in conds:
        for lvl in (1, 2, 3):
            frames, info = RENDER[c](sc, lvl, video_seed(sc["id"], c, lvl))
            d = f"{AUG}/physics/{c}_{lvl}/{ds}/{seq}"
            os.makedirs(d, exist_ok=True)
            for fr, p in zip(frames, sc["fpaths"]):
                assert fr.shape == sc["frames"][0].shape
                Image.fromarray(fr).save(f"{d}/{os.path.basename(p)}")
            results[(c, lvl)] = frames
            log.append(f"{c}_{lvl}: {info}")
    if preview:
        save_preview(sc, conds, results)
    msg = f"{sc['id']} ({len(sc['frames'])} fr, gravity {np.round(sc['gravity'], 2)}): " + "; ".join(log)
    print(msg, flush=True)
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--conds", default="fog,snow,rain")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args()
    scenes = all_scenes()
    if a.only:
        keep = set(a.only.split(","))
        scenes = [s for s in scenes if f"{s[0]}__{s[1]}" in keep]
    os.makedirs(f"{AUG}/previews", exist_ok=True)
    conds = a.conds.split(",")
    jobs = [(ds, seq, conds, not a.no_preview) for ds, seq in scenes]
    with Pool(min(a.jobs, len(jobs))) as pool:
        msgs = pool.map(run_scene, jobs, chunksize=1)
    with open(f"{AUG}/physics/render_log.txt", "a") as f:
        f.write("\n".join(msgs) + "\n")


if __name__ == "__main__":
    main()
