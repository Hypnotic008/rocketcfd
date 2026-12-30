"""Four-stage slow-motion Super Heavy reentry render in the NASA LAVA look.

Verified settings, kept as the defaults:
  h = 0.15 m, AoA 15 deg, --fins cad_filled, WENO5-Z + SSP-RK3 LES
  4800 steps, 240 snapshots, vorticity VDB with one locked global scale
  1080x1350, 32 samples, OptiX, 24 fps H.264 CRF 17

Stages:
  1. CFD snapshots
  2. Parallel OpenVDB export of normalized vorticity
  3. One Blender Cycles session
  4. FFmpeg MP4

Paths come from the command line or the environment. Nothing is tied to one machine:

  python scripts/run_slowmo_pipeline.py
  python scripts/run_slowmo_pipeline.py --run-dir results/reentry_slowmo_h015_aoa15 --blender blender

Environment overrides: ROCKETCFD_RUN_DIR, ROCKETCFD_OUT_DIR, ROCKETCFD_CAD_DIR, BLENDER.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Verified render and solver parameters.
STEPS = 4800
SNAPSHOTS = 240
MAX_DIM = 256
WIDTH = 1080
HEIGHT = 1350
SAMPLES = 32
AOA = 15.0
FPS = 24
CRF = 17
H_CELL = 0.15
CPU_WORKERS = 10


def _export_one(args):
    i, run_dir, out_dir, max_dim, global_scale = args
    dest = os.path.join(out_dir, f"frame_{i:04d}.vdb")
    sibling = os.path.join(out_dir, f"frame_{i:04d}_vorticity.vdb")
    if (os.path.exists(dest) and os.path.getsize(dest) > 5000) or (
            os.path.exists(sibling) and os.path.getsize(sibling) > 5000):
        return i, True
    sys.path.insert(0, ROOT)
    from rocketcfd.vdb_export import load_frame, resample_uniform
    from rocketcfd.vdb import write_volume_set
    fields, x, y, z, _ = load_frame(run_dir, i)
    uni, sp, origin = resample_uniform({"vorticity": fields["vorticity"]}, x, y, z, max_dim=max_dim)
    arr = np.nan_to_num(uni["vorticity"], nan=0.0)
    norm = (arr / max(global_scale, 1e-12)).astype(np.float32)
    write_volume_set(dest, {"vorticity": norm}, voxel_size=sp, origin=origin)
    return i, False


def _ffmpeg():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _blender(explicit):
    if explicit:
        return explicit
    env = os.environ.get("BLENDER")
    if env:
        return env
    for name in ("blender", "blender.exe"):
        hit = shutil.which(name)
        if hit:
            return hit
    raise SystemExit("Blender not found. Pass --blender or set BLENDER.")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=os.environ.get(
        "ROCKETCFD_RUN_DIR", os.path.join(ROOT, "results", "reentry_slowmo_h015_aoa15")))
    ap.add_argument("--out-dir", default=os.environ.get("ROCKETCFD_OUT_DIR", ""))
    ap.add_argument("--cad-dir", default=os.environ.get("ROCKETCFD_CAD_DIR", ""),
                    help="folder of booster and grid-fin STLs; default writes them under --out-dir/cad")
    ap.add_argument("--blender", default=None)
    ap.add_argument("--workers", type=int, default=CPU_WORKERS)
    ap.add_argument("--device", default="optix", choices=["optix", "cuda", "cpu", "auto"])
    ap.add_argument("--skip-sim", action="store_true", help="reuse snapshots already in --run-dir")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    run_dir = os.path.abspath(a.run_dir)
    out_dir = os.path.abspath(a.out_dir or os.path.join(run_dir, "lava_movie"))
    os.makedirs(out_dir, exist_ok=True)
    t_all = time.time()

    # Lower process priority on Windows so the desktop stays responsive.
    try:
        import ctypes
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
    except Exception:
        pass

    snap_dir = os.path.join(run_dir, "snapshots")
    existing = 0
    if os.path.isdir(snap_dir):
        existing = len([f for f in os.listdir(snap_dir) if f.startswith("snap_") and f.endswith(".npz")])
    if a.skip_sim or existing >= SNAPSHOTS:
        print(f"=== STAGE 1/4: SKIPPING CFD SIM ({existing} snapshots already exist) ===", flush=True)
    else:
        print(f"=== STAGE 1/4: CFD SIM ({STEPS} steps, {SNAPSHOTS} snapshots) ===", flush=True)
        sim_cmd = [
            sys.executable, "-u", os.path.join(ROOT, "cases", "super_heavy_descent.py"),
            "--h", str(H_CELL), "--aoa", str(AOA), "--fins", "cad_filled",
            "--les", "--scheme", "weno5z", "--rk", "3", "--time-accurate",
            "--steps", str(STEPS), "--tol", "0",
            "--snapshots", str(SNAPSHOTS), "--snap-volume", "1",
            "--snap-roi", "-6", "-16", "-16", "88", "16", "16",
            "--snap-derived", "--out", run_dir,
        ]
        subprocess.check_call(sim_cmd, cwd=ROOT)

    sys.path.insert(0, ROOT)
    from rocketcfd.vdb_export import _snap_files, load_frame
    from rocketcfd.lava_render import export_cad

    files, _ = _snap_files(run_dir)
    n = min(len(files), SNAPSHOTS)
    print(f"=== STAGE 2/4: VDB EXPORT ({n} frames, {a.workers} workers) ===", flush=True)

    # One scale from the developed final frame, so brightness does not flicker.
    f_last, _, _, _, _ = load_frame(run_dir, n - 1)
    v_last = np.nan_to_num(f_last["vorticity"], nan=0.0)
    global_scale = float(np.percentile(np.abs(v_last), 99.5)) if np.any(v_last) else 1708.0
    print(f"Locked global vorticity 99.5th-pct scale = {global_scale:.3f} 1/s", flush=True)

    t_vdb = time.time()
    tasks = [(i, run_dir, out_dir, MAX_DIM, global_scale) for i in range(n)]
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, skipped in ex.map(_export_one, tasks):
            done += 1
            if done % 20 == 0 or done == n:
                print(f"vdb {done}/{n} ({time.time() - t_vdb:.1f}s)", flush=True)

    cad_dir = os.path.abspath(a.cad_dir) if a.cad_dir else os.path.join(out_dir, "cad")
    if not a.cad_dir:
        export_cad(cad_dir, "reentry_lava")

    print(f"=== STAGE 3/4: BLENDER CYCLES RENDER ({n} frames @ {WIDTH}x{HEIGHT}, {SAMPLES} spp) ===", flush=True)
    blender = _blender(a.blender)
    scene_dir = os.path.join(ROOT, "rocketcfd", "blender")
    driver = os.path.join(out_dir, "_batch_render_slowmo.py")
    with open(driver, "w", encoding="utf-8") as fh:
        fh.write(f'''
import math, os, sys, time
sys.path.insert(0, {scene_dir!r})
import bpy
import lava_scene as ls

out_dir = {out_dir!r}
cad_dir = {cad_dir!r}
n_frames = {n}

ls._clear()
ls._device({a.device!r})
scene = bpy.context.scene
scene.render.resolution_x = {WIDTH}
scene.render.resolution_y = {HEIGHT}
scene.render.resolution_percentage = 100
scene.cycles.samples = {SAMPLES}
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.025
scene.cycles.volume_step_rate = 0.75
scene.cycles.volume_bounces = 3
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Punchy"
except Exception:
    pass
scene.view_settings.exposure = 0.25
ls._world((0.52, 0.82, 0.98), 1.25)

mat = ls._white_material()
meshes = ls._import_meshes(cad_dir, mat)

bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
root = bpy.context.object
root.name = "vehicle_root"
for o in meshes:
    o.parent = root
root.rotation_euler = (0.0, math.radians(-90.0 + {AOA}), 0.0)
bpy.context.view_layer.update()

centre, span = ls._bounds(meshes)
ls._studio_lights(centre, span)
ls._camera("reentry_lava", meshes, vertical=1)

t_start = time.time()
for i in range(n_frames):
    png = os.path.join(out_dir, f"frame_{{i:04d}}.png")
    if os.path.exists(png) and os.path.getsize(png) > 10000:
        continue
    vpath = os.path.join(out_dir, f"frame_{{i:04d}}_vorticity.vdb")
    if not os.path.exists(vpath):
        vpath = os.path.join(out_dir, f"frame_{{i:04d}}.vdb")
    v = ls._load_volume(vpath, f"vort_{{i:04d}}")
    if v is not None:
        v.parent = root
        ls._reentry_vorticity_material(v)
    bpy.context.view_layer.update()
    scene.render.filepath = png
    tf = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - tf
    elapsed = time.time() - t_start
    if (i + 1) % 5 == 0 or i < 3 or (i + 1) == n_frames:
        print(f"rendered {{i+1}}/{{n_frames}} in {{dt:.1f}}s (elapsed {{elapsed/60:.1f}} min)", flush=True)
    if v is not None:
        vdata = v.data
        bpy.data.objects.remove(v, do_unlink=True)
        if vdata.users == 0:
            bpy.data.volumes.remove(vdata)
''')

    rc = subprocess.call([blender, "--background", "--python", driver])
    if rc != 0:
        raise SystemExit(f"Blender exited with {rc}")

    print("=== STAGE 4/4: FFMPEG MP4 ENCODE ===", flush=True)
    mp4 = os.path.join(out_dir, "reentry_aoa15_h015_slowmo_10s.mp4")
    cmd = [
        _ffmpeg(), "-y", "-framerate", str(FPS),
        "-i", os.path.join(out_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(CRF),
        "-movflags", "+faststart", mp4,
    ]
    subprocess.check_call(cmd)
    print(f"DONE_SLOWMO_MP4: {mp4} ({os.path.getsize(mp4)/1e6:.2f} MB) in {(time.time()-t_all)/60:.1f} min", flush=True)
    return mp4


if __name__ == "__main__":
    main()
