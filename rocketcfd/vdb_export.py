"""Turn rocketcfd snapshots into OpenVDB volumes for the Blender LAVA renderer.

Reads `<run>/snapshots/snap_XXXX.npz` (+ mesh.npz), resamples the recorded
fields onto one uniform box, and writes `.vdb` grids. Derived fields that the
snapshot does not already store are computed here on the CPU.
"""
from __future__ import annotations

import glob
import os

import numpy as np

from . import derived
from .vdb import write_volume_set, backend_name


def _snap_files(folder):
    d = os.path.join(folder, "snapshots")
    files = sorted(glob.glob(os.path.join(d, "snap_*.npz")))
    if not files:
        raise SystemExit(f"no snapshots in {d}")
    mesh = dict(np.load(os.path.join(d, "mesh.npz")))
    return files, mesh


def _axes(mesh):
    if "vx" not in mesh:
        raise SystemExit("snapshots have no 3-D volume: rerun with --snap-volume 1")
    return np.asarray(mesh["vx"], float), np.asarray(mesh["vy"], float), np.asarray(mesh["vz"], float)


def load_frame(folder, index=-1):
    """Return (fields dict, x, y, z, mesh) for one snapshot. index -1 = last frame."""
    files, mesh = _snap_files(folder)
    path = files[index]
    snap = dict(np.load(path))
    x, y, z = _axes(mesh)
    rho = np.asarray(snap["vol_rho"], np.float32)
    u = np.asarray(snap["vol_u"], np.float32)
    v = np.asarray(snap["vol_v"], np.float32)
    w = np.asarray(snap["vol_w"], np.float32)
    p = np.asarray(snap["vol_dp"], np.float32) + np.float32(mesh["p_inf"])
    gam = float(mesh.get("gamma", 1.4))
    fields = dict(rho=rho, u=u, v=v, w=w, p=p)
    if "vol_Y" in snap:
        fields["exhaust"] = np.asarray(snap["vol_Y"], np.float32)
    need = ["T", "mach", "speed", "vorticity", "Q", "grad_rho"]
    got = derived.compute(fields, x, y, z, need, gamma=gam)
    fields.update(got)
    # prefer stored derived fields when the run wrote them
    for src, dst in (("vol_T", "T"), ("vol_mach", "mach"), ("vol_vort", "vorticity"),
                     ("vol_Q", "Q"), ("vol_grad_rho", "grad_rho"), ("vol_exhaust", "exhaust")):
        if src in snap:
            fields[dst] = np.asarray(snap[src], np.float32)
    solid = np.asarray(mesh["vol_solid"]) if "vol_solid" in mesh else None
    if solid is not None and solid.shape == rho.shape:
        for k in list(fields):
            fields[k] = np.where(solid, 0.0, fields[k])
    fields["_t"] = float(snap.get("t", 0.0))
    fields["_path"] = path
    return fields, x, y, z, mesh


def resample_uniform(fields, x, y, z, spacing=None, roi=None, max_dim=192):
    """Trilinear resample onto a uniform box. Caps the longest side at max_dim."""
    from scipy.interpolate import RegularGridInterpolator
    if roi is None:
        lo = np.array([x[0], y[0], z[0]], float)
        hi = np.array([x[-1], y[-1], z[-1]], float)
    else:
        lo = np.array(roi[0], float)
        hi = np.array(roi[1], float)
    extent = np.maximum(hi - lo, 1e-6)
    if spacing is None:
        spacing = float(np.max(extent) / max(max_dim - 1, 1))
    dims = np.maximum(np.round(extent / spacing).astype(int) + 1, 2)
    # keep the cap even if the caller asked for a finer spacing
    scale = max(1.0, float(np.max(dims)) / max_dim)
    if scale > 1.0:
        spacing *= scale
        dims = np.maximum(np.round(extent / spacing).astype(int) + 1, 2)
    xs = lo[0] + spacing * np.arange(dims[0])
    ys = lo[1] + spacing * np.arange(dims[1])
    zs = lo[2] + spacing * np.arange(dims[2])
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    out = {}
    for name, arr in fields.items():
        if name.startswith("_") or not isinstance(arr, np.ndarray) or arr.shape != (len(x), len(y), len(z)):
            continue
        fn = RegularGridInterpolator((x, y, z), np.nan_to_num(arr, nan=0.0), bounds_error=False, fill_value=0.0)
        out[name] = fn(pts).reshape(tuple(dims)).astype(np.float32)
    return out, float(spacing), (float(lo[0]), float(lo[1]), float(lo[2]))


def export_frame(folder, out_vdb, index=-1, spacing=None, roi=None, max_dim=192, channels=None):
    fields, x, y, z, mesh = load_frame(folder, index)
    uni, sp, origin = resample_uniform(fields, x, y, z, spacing=spacing, roi=roi, max_dim=max_dim)
    if channels is None:
        channels = [k for k in ("density", "mach", "vorticity", "Q", "grad_rho", "T", "exhaust", "speed")
                    if (k if k != "density" else "rho") in uni or k in uni]
    grids = {}
    for name in channels:
        key = "rho" if name == "density" else name
        if key in uni:
            arr = np.nan_to_num(uni[key], nan=0.0)
            # Cycles density attributes read best near 0..1; keep a little headroom
            scale = float(np.percentile(np.abs(arr), 99.5)) if np.any(arr) else 1.0
            grids[name] = (arr / max(scale, 1e-12)).astype(np.float32)
    if not grids:
        raise SystemExit("no volume channels to export")
    os.makedirs(os.path.dirname(os.path.abspath(out_vdb)) or ".", exist_ok=True)
    write_volume_set(out_vdb, grids, voxel_size=sp, origin=origin)
    meta = dict(spacing=sp, origin=origin, shape=list(next(iter(grids.values())).shape),
                channels=list(grids), backend=backend_name(), t=fields["_t"], source=fields["_path"])
    return meta


def export_sequence(folder, out_dir, spacing=None, roi=None, max_dim=192, channels=None, stride=1):
    files, _ = _snap_files(folder)
    os.makedirs(out_dir, exist_ok=True)
    metas = []
    for i in range(0, len(files), max(int(stride), 1)):
        dest = os.path.join(out_dir, f"frame_{i:04d}.vdb")
        metas.append(export_frame(folder, dest, index=i, spacing=spacing, roi=roi,
                                  max_dim=max_dim, channels=channels))
        print(f"vdb {i+1}/{len(files)} -> {dest}", flush=True)
    return metas
