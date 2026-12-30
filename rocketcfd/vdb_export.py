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


def _primitives(snap, mesh, prefix="vol_"):
    """rho, u, v, w, p and exhaust from a snapshot volume (base grid or one patch)."""
    rho = np.asarray(snap[prefix + "rho"], np.float32)
    fields = dict(rho=rho,
                  u=np.asarray(snap[prefix + "u"], np.float32),
                  v=np.asarray(snap[prefix + "v"], np.float32),
                  w=np.asarray(snap[prefix + "w"], np.float32),
                  p=np.asarray(snap[prefix + "dp"], np.float32) + np.float32(mesh["p_inf"]))
    ykey = "vol_Y" if prefix == "vol_" else prefix + "Y"
    if ykey in snap:
        fields["exhaust"] = np.asarray(snap[ykey], np.float32)
    return fields


def load_frame(folder, index=-1):
    """Return (fields dict, x, y, z, mesh) for one snapshot. index -1 = last frame.

    The base volume is the coarse grid. Refinement patches (the nozzle exits and the
    hot stage) are returned on the mesh as `_patches` so the exporter can sample the
    finest grid at each point. Without that, six Raptor exits collapse into one aft blob.
    """
    files, mesh = _snap_files(folder)
    path = files[index]
    snap = dict(np.load(path))
    x, y, z = _axes(mesh)
    fields = _primitives(snap, mesh)
    gam = float(mesh.get("gamma", 1.4))
    need = ["T", "mach", "speed", "vorticity", "Q", "grad_rho"]
    got = derived.compute(fields, x, y, z, need, gamma=gam)
    fields.update(got)
    # prefer stored derived fields when the run wrote them
    for src, dst in (("vol_T", "T"), ("vol_mach", "mach"), ("vol_vort", "vorticity"),
                     ("vol_Q", "Q"), ("vol_grad_rho", "grad_rho"), ("vol_exhaust", "exhaust")):
        if src in snap:
            fields[dst] = np.asarray(snap[src], np.float32)
    solid = np.asarray(mesh["vol_solid"]) if "vol_solid" in mesh else None
    if solid is not None and solid.shape == fields["rho"].shape:
        for k in list(fields):
            fields[k] = np.where(solid, 0.0, fields[k])
    patches = []
    for k in range(int(mesh.get("n_patches", 0))):
        if f"p{k}_rho" not in snap or f"p{k}_x" not in mesh:
            continue
        px = np.asarray(mesh[f"p{k}_x"], float)
        py = np.asarray(mesh[f"p{k}_y"], float)
        pz = np.asarray(mesh[f"p{k}_z"], float)
        if min(len(px), len(py), len(pz)) < 2:
            continue
        pf = _primitives(snap, mesh, prefix=f"p{k}_")
        solid_p = np.asarray(mesh[f"p{k}_solid"]) if f"p{k}_solid" in mesh else None
        if solid_p is not None and solid_p.shape == pf["rho"].shape:
            for name in list(pf):
                pf[name] = np.where(solid_p, 0.0, pf[name])
        h = float(min(np.min(np.diff(px)), np.min(np.diff(py)), np.min(np.diff(pz))))
        patches.append(dict(fields=pf, x=px, y=py, z=pz, h=h))
    # finest last, so a later overwrite wins
    patches.sort(key=lambda p: -p["h"])
    fields["_t"] = float(snap.get("t", 0.0))
    fields["_path"] = path
    fields["_patches"] = patches
    fields["_gamma"] = gam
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
    prim = ("rho", "u", "v", "w", "p", "exhaust")
    for name in prim:
        arr = fields.get(name)
        if not isinstance(arr, np.ndarray) or arr.shape != (len(x), len(y), len(z)):
            continue
        fn = RegularGridInterpolator((x, y, z), np.nan_to_num(arr, nan=0.0), bounds_error=False, fill_value=0.0)
        out[name] = fn(pts).reshape(tuple(dims)).astype(np.float32)
    # overwrite with each refinement patch, coarsest first. The nozzle exits live on the
    # wall shell; sampling only the base grid smears the six bells into one plume.
    for patch in fields.get("_patches") or []:
        px, py, pz = patch["x"], patch["y"], patch["z"]
        inside = ((pts[:, 0] >= px[0]) & (pts[:, 0] <= px[-1])
                  & (pts[:, 1] >= py[0]) & (pts[:, 1] <= py[-1])
                  & (pts[:, 2] >= pz[0]) & (pts[:, 2] <= pz[-1]))
        if not np.any(inside):
            continue
        sub = pts[inside]
        for name in prim:
            arr = patch["fields"].get(name)
            if arr is None or name not in out:
                continue
            fn = RegularGridInterpolator((px, py, pz), np.nan_to_num(arr, nan=0.0),
                                         bounds_error=False, fill_value=None)
            sampled = fn(sub).astype(np.float32)
            flat = out[name].reshape(-1)
            flat[inside] = sampled
            out[name] = flat.reshape(tuple(dims))
    if "rho" in out:
        gam = float(fields.get("_gamma", 1.4))
        derived_fields = derived.compute(out, xs, ys, zs,
                                         ["T", "mach", "speed", "vorticity", "Q", "grad_rho"], gamma=gam)
        out.update({k: np.asarray(v, np.float32) for k, v in derived_fields.items()})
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
