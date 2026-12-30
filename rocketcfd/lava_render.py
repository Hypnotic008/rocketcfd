"""Decoupled LAVA renderer: snapshots -> OpenVDB -> headless Blender Cycles.

  python -m rocketcfd.lava_render results/run --preset reentry_lava --out results/run/lava
  python -m rocketcfd.lava_render results/hot --preset hotstage_lava --frames 8 --samples 32

The solver is not imported. Volumes are written first, then Blender renders
offline so the 6 GB GPU is free for Cycles.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

from .vdb_export import export_frame, export_sequence, _snap_files


def find_blender(explicit=None):
    if explicit:
        return explicit
    env = os.environ.get("BLENDER")
    if env and os.path.exists(env):
        return env
    for name in ("blender", "blender.exe"):
        hit = shutil.which(name)
        if hit:
            return hit
    home = os.path.expanduser("~/blender/blender")
    if os.path.exists(home):
        return home
    return None


def _write_stl(path, verts, faces):
    """Binary STL from vertices (N, 3) and triangles (M, 3)."""
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int32)
    n = len(faces)
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80)
        fh.write(np.uint32(n).tobytes())
        for tri in faces:
            p = verts[tri]
            nrm = np.cross(p[1] - p[0], p[2] - p[0])
            ln = np.linalg.norm(nrm)
            if ln > 0:
                nrm = nrm / ln
            fh.write(np.asarray(nrm, np.float32).tobytes())
            fh.write(p.astype(np.float32).tobytes())
            fh.write(np.uint16(0).tobytes())


def _bell_mesh(exit_c, direction, exit_r, top_r, length, n=28, rings=10):
    """Open bell from the nozzle exit toward the gimbal, aligned with the solver exit."""
    exit_c = np.asarray(exit_c, float)
    axis = -np.asarray(direction, float)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a1 = np.cross(axis, tmp)
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(axis, a1)
    verts = []
    for i in range(rings + 1):
        t = i / rings
        # same profile as geometry.bell_profile: nearly parallel at the exit
        rad = top_r + (exit_r - top_r) * (1.0 - t ** 2.2)
        c = exit_c + axis * (t * length)
        for k in range(n):
            th = 2.0 * np.pi * k / n
            verts.append(c + rad * (np.cos(th) * a1 + np.sin(th) * a2))
    faces = []
    for i in range(rings):
        for k in range(n):
            a = i * n + k
            b = i * n + (k + 1) % n
            c = (i + 1) * n + k
            d = (i + 1) * n + (k + 1) % n
            faces.append((a, c, b))
            faces.append((b, c, d))
    return np.asarray(verts, float), np.asarray(faces, np.int32)


def _run_gap(folder, gap):
    if gap is not None:
        return float(gap)
    path = os.path.join(folder, "run_args.json")
    if os.path.exists(path):
        import json
        args = json.load(open(path))
        if isinstance(args, list) and "--gap" in args:
            return float(args[args.index("--gap") + 1])
    return 0.0


def export_cad(mesh_dir, preset, gap=0.0):
    """Write studio CAD meshes (STL) for the preset. Uses the reference models when present."""
    os.makedirs(mesh_dir, exist_ok=True)
    wrote = []
    try:
        from . import refcad
    except Exception as e:
        print(f"CAD export skipped ({type(e).__name__}: {e})", flush=True)
        refcad = None
    if refcad is not None:
        try:
            if preset == "hotstage_lava":
                ship = refcad.starship_mesh(x_aft=72.3 + float(gap), verbose=False)
                boost = refcad.booster_mesh(verbose=False)
                if boost is not None:
                    p = os.path.join(mesh_dir, "booster.stl")
                    faces = np.asarray(boost.faces).reshape(-1, 4)[:, 1:]
                    _write_stl(p, boost.points, faces)
                    wrote.append(p)
                if ship is not None:
                    p = os.path.join(mesh_dir, "starship.stl")
                    faces = np.asarray(ship.faces).reshape(-1, 4)[:, 1:]
                    _write_stl(p, ship.points, faces)
                    wrote.append(p)
            else:
                boost = refcad.booster_mesh(verbose=False)
                if boost is not None:
                    p = os.path.join(mesh_dir, "booster.stl")
                    faces = np.asarray(boost.faces).reshape(-1, 4)[:, 1:]
                    _write_stl(p, boost.points, faces)
                    wrote.append(p)
        except Exception as e:
            print(f"CAD export skipped ({type(e).__name__}: {e})", flush=True)
    if not wrote:
        wrote.extend(_cad_fallback(mesh_dir, preset, gap=gap))
    if preset in ("reentry_lava", "hotstage_lava"):
        wrote.extend(_export_grid_fins(mesh_dir))
    if preset == "hotstage_lava":
        wrote.extend(_export_ship_bells(mesh_dir, gap))
    return wrote


def _export_ship_bells(mesh_dir, gap):
    """Six Raptor bells at the solver's nozzle-exit coordinates, visible under the aft skirt."""
    from .vehicles.starship import StarshipParams, engine_frames
    S = StarshipParams(sep_gap=float(gap))
    wrote = []
    for i, e in enumerate(engine_frames(S)):
        verts, faces = _bell_mesh(e["exit"], e["dir"], e["exit_r"], e["top_r"], e["length"])
        path = os.path.join(mesh_dir, f"raptor_bell_{i}.stl")
        _write_stl(path, verts, faces)
        wrote.append(path)
    return wrote


def _export_grid_fins(mesh_dir):
    """Place the three V3 reference grid fins in body coordinates, without pyvista."""
    from .refcad import _find, _sh_transform
    from .vehicles.super_heavy import SuperHeavyParams, _az
    src = _find("Upgraded V3 Grid Fin.stl")
    if not src:
        return []
    verts, faces = _read_stl(src)
    body = _sh_transform(verts.astype(float))
    x_center = float(0.5 * (body[:, 0].min() + body[:, 0].max()))
    local = np.stack([body[:, 0] - x_center, -body[:, 1], body[:, 2] - 4.5], 1)
    P = SuperHeavyParams()
    wrote = []
    a, t, zr = local[:, 0], local[:, 1], local[:, 2]
    for k, az in enumerate(P.fin_azimuths):
        th = _az(az)
        r = P.radius + zr
        placed = np.stack([x_center + a, r * np.cos(th) - t * np.sin(th),
                           r * np.sin(th) + t * np.cos(th)], 1)
        path = os.path.join(mesh_dir, f"grid_fin_{k}.stl")
        if not os.path.exists(path):
            _write_stl(path, placed, faces)
        wrote.append(path)
    return wrote


def _read_stl(path):
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw[80:84], np.uint32)[0])
    verts = np.empty((n * 3, 3), np.float32)
    faces = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    off = 84
    for i in range(n):
        tri = np.frombuffer(raw[off + 12:off + 48], np.float32).reshape(3, 3)
        verts[3 * i:3 * i + 3] = tri
        off += 50
    return verts, faces


def _cad_fallback(mesh_dir, preset, gap=0.0):
    """Place the reference booster STL without pyvista, so a render still has a body."""
    from .refcad import _find, _sh_transform
    wrote = []
    src = _find("Booster V3 Whole Booster.stl")
    if src:
        v, f = _read_stl(src)
        p = os.path.join(mesh_dir, "booster.stl")
        _write_stl(p, _sh_transform(v.astype(float)), f)
        wrote.append(p)
    if preset == "hotstage_lava":
        npz = os.path.join(os.path.dirname(__file__), "..", "cad", "starship_export", "starship_v3_parts.npz")
        if os.path.exists(npz):
            vs, fs, base = [], [], 0
            with np.load(npz) as z:
                for name in sorted({k[:-2] for k in z.files}):
                    V = z[name + "_v"].astype(float)
                    F = z[name + "_f"].astype(np.int32)
                    # model frame: z up the axis, belly -y -> body x, y, z
                    P = np.stack([V[:, 2] + 72.3 + float(gap), V[:, 1], -V[:, 0]], 1)
                    vs.append(P)
                    fs.append(F + base)
                    base += len(P)
            p = os.path.join(mesh_dir, "starship.stl")
            _write_stl(p, np.concatenate(vs), np.concatenate(fs))
            wrote.append(p)
    return wrote


def _channels(preset):
    if preset == "hotstage_lava":
        return ["density", "T", "exhaust", "grad_rho", "mach"]
    return ["density", "mach", "vorticity", "Q", "grad_rho"]


def render_frame(blender, preset, vdb, png, mesh_dir, width, height, samples, device, aoa=15.0,
                 close_up=False, gap=0.0):
    script = os.path.join(os.path.dirname(__file__), "blender", "lava_scene.py")
    cmd = [blender, "--background", "--python", script, "--",
           "--preset", preset, "--vdb", vdb, "--out", png,
           "--mesh-dir", mesh_dir, "--width", str(width), "--height", str(height),
           "--samples", str(samples), "--device", device, "--aoa", str(aoa), "--vertical", "1",
           "--close-up", "1" if close_up else "0", "--gap", str(gap)]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def assemble_mp4(frame_glob, mp4, fps=24):
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [ffmpeg, "-y", "-framerate", str(fps), "-pattern_type", "glob", "-i", frame_glob,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4]
    subprocess.check_call(cmd)
    return mp4


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="results folder with snapshots/")
    ap.add_argument("--preset", default="reentry_lava", choices=["reentry_lava", "hotstage_lava"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--frames", type=int, default=1, help="how many snapshots to render, spaced through the run")
    ap.add_argument("--max-dim", type=int, default=160, help="longest volume side in voxels (6 GB default)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--device", default="auto", choices=["auto", "optix", "cuda", "cpu"])
    ap.add_argument("--blender", default=None)
    ap.add_argument("--skip-render", action="store_true", help="write VDB files only")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--aoa", type=float, default=15.0, help="reentry_lava: tilt the vertical booster by this angle of attack [deg]")
    ap.add_argument("--gap", type=float, default=None, help="hotstage_lava: ship separation [m] (default: the run's --gap)")
    ap.add_argument("--close-up", action="store_true", help="hotstage_lava: frame the gap, the vents, and the engine bells")
    ap.add_argument("--roi", type=float, nargs=6, default=None, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="export only this box [m]; --close-up sets the hot-stage box when this is omitted")
    a = ap.parse_args(argv)

    out = a.out or os.path.join(a.run, "lava_" + a.preset)
    os.makedirs(out, exist_ok=True)
    files, _ = _snap_files(a.run)
    n = len(files)
    count = max(1, min(a.frames, n))
    picks = np.unique(np.linspace(0, n - 1, count).astype(int))
    gap = _run_gap(a.run, a.gap)
    roi = None if a.roi is None else ((a.roi[0], a.roi[1], a.roi[2]), (a.roi[3], a.roi[4], a.roi[5]))
    if a.close_up and roi is None:
        roi = ((58.0, -8.0, -8.0), (72.3 + gap + 8.0, 8.0, 8.0))
    mesh_dir = os.path.join(out, "cad")
    export_cad(mesh_dir, a.preset, gap=gap)
    blender = None if a.skip_render else find_blender(a.blender)
    if not a.skip_render and not blender:
        raise SystemExit("Blender not found. Install Blender 4.2+ and put it on PATH, or pass --blender.")
    pngs = []
    for k, idx in enumerate(picks):
        vdb = os.path.join(out, f"frame_{idx:04d}.vdb")
        export_frame(a.run, vdb, index=int(idx), max_dim=a.max_dim, channels=_channels(a.preset), roi=roi)
        if a.skip_render:
            continue
        png = os.path.join(out, f"frame_{idx:04d}.png")
        render_frame(blender, a.preset, vdb, png, mesh_dir, a.width, a.height, a.samples, a.device, aoa=a.aoa,
                     close_up=a.close_up, gap=gap)
        pngs.append(png)
    if len(pngs) > 1:
        assemble_mp4(os.path.join(out, "frame_*.png"), os.path.join(out, a.preset + ".mp4"), fps=a.fps)
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
