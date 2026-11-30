"""Reference CAD models for pictures: third-party surface models placed in rocketcfd's body frame.

The CFD keeps its own parametric surfaces (vehicles/super_heavy.py, vehicles/starship.py): they are
watertight, every dimension is a parameter, and the resumable runs depend on them. These reference
models are far more detailed (engine plumbing, panel lines, truss joints) and are used where only
the look matters: the films, stills and CatchSim.

Super Heavy V3 (cad/spacex-v3-superheavy*/.../Booster V3 Whole Booster.stl, a 3D-print model):
  * millimetres, about 1:148: hull radius 30.5 mm -> 4.5 m (scale 4.5 / 30.5)
  * its z axis is the vehicle axis, engine exits at z = -249.9 mm, hot-stage top at 230.7 mm:
    70.9 m at that scale, stretched along the axis to rocketcfd's 72.3 m (2 %) so the ship sits
    on it where the CFD puts it
  * its azimuth + 270 deg = rocketcfd's body angle (its chines and its grid fin then match ours
    to ~5 deg): x = z', y = y', z = -x'
  * no grid fins in the whole-booster file: the films add theirs (Upgraded V3 Grid Fin.stl when
    present) at the model's fin station, deflected as the run recorded

Set ROCKETCFD_REF_CAD=0 to draw rocketcfd's own surfaces instead.
"""
import glob
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CAD = os.path.join(ROOT, "cad")
CACHE = os.path.join(ROOT, "results")

SH_R_MM = 30.5                 # hull radius in the model
SH_EXIT_MM = -249.9            # engine exit plane
SH_TOP_MM = 230.7              # top of the hot-stage ring
SH_LENGTH_M = 72.3             # rocketcfd: engine exits to the hot-stage top
SH_CENTRE_MM = (0.0, -4.0)     # hull axis (x', y') in the model


def enabled():
    return os.environ.get("ROCKETCFD_REF_CAD", "1") not in ("0", "no", "false")


def _find(name):
    hits = glob.glob(os.path.join(CAD, "**", name), recursive=True)
    return hits[0] if hits else None


def _sh_transform(P):
    """Model millimetres (x', y', z') -> rocketcfd body metres (x along the axis from the exits)."""
    s = 4.5 / SH_R_MM
    k = SH_LENGTH_M / ((SH_TOP_MM - SH_EXIT_MM) * s)          # axial stretch (~1.02)
    xp, yp, zp = P[:, 0] - SH_CENTRE_MM[0], P[:, 1] - SH_CENTRE_MM[1], P[:, 2]
    return np.stack([(zp - SH_EXIT_MM) * s * k, yp * s, -xp * s], 1)


_MEM = {}


def booster_mesh(verbose=True):
    """The reference Super Heavy (body, engines, hot stage) in body coordinates, or None (kept in
    memory after the first call: callers get a shallow copy)."""
    if "booster" in _MEM:
        return None if _MEM["booster"] is None else _MEM["booster"].copy(deep=False)
    _MEM["booster"] = _booster_mesh(verbose)
    return None if _MEM["booster"] is None else _MEM["booster"].copy(deep=False)


def _booster_mesh(verbose=True):
    import pyvista as pv
    src = _find("Booster V3 Whole Booster.stl")
    if not (enabled() and src):
        return None
    cache = os.path.join(CACHE, "_ref_booster_v1.vtp")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(src):
        return pv.read(cache)
    if verbose:
        print(f"reference booster: {os.path.relpath(src, ROOT)} -> body frame (once)", flush=True)
    m = pv.read(src).clean(tolerance=1e-6)
    m.points = _sh_transform(np.asarray(m.points, float))
    m = m.compute_normals(split_vertices=True, feature_angle=35.0, auto_orient_normals=False)
    os.makedirs(CACHE, exist_ok=True)
    m.save(cache)
    return m


def booster_fin_x():
    """Axial station [m] of the grid fins' mid-depth on the reference booster (its fin file)."""
    import pyvista as pv
    src = _find("Upgraded V3 Grid Fin.stl")
    if not src:
        return None
    b = pv.read(src).bounds
    return float(_sh_transform(np.array([[0.0, 0.0, 0.5 * (b[4] + b[5])]]))[0, 0])


def grid_fin_local():
    """The reference grid fin in fin-local coordinates (a: axial, t: across, zr: out from the
    hull), the frame rocketcfd.viewer.fin_meshes places and deflects. None when absent."""
    import pyvista as pv
    src = _find("Upgraded V3 Grid Fin.stl")
    if not (enabled() and src):
        return None
    m = pv.read(src).clean()
    P = np.asarray(m.points, float)
    B = _sh_transform(P)                                    # the rudder fin: body angle 90 deg (+z)
    b = m.bounds
    xc = float(_sh_transform(np.array([[0.0, 0.0, 0.5 * (b[4] + b[5])]]))[0, 0])
    a = B[:, 0] - xc
    zr = B[:, 2] - 4.5                                       # out from the hull (+z at the rudder)
    t = -B[:, 1]                                             # fin_meshes: y = r cos - t sin at 90 deg
    m.points = np.stack([a, t, zr], 1)
    return m


def _ship_parts():
    """{name: PolyData} of the exported Starship (cad/starship_export/starship_v3_parts.npz, made
    from the Blender file by tools/export_blend.py), in the model's own frame (metres, z up the
    axis from the aft end, the belly on -y)."""
    import pyvista as pv
    src = os.path.join(CAD, "starship_export", "starship_v3_parts.npz")
    if not (enabled() and os.path.exists(src)):
        return None
    out = {}
    with np.load(src) as z:
        for n in sorted({k[:-2] for k in z.files}):
            V, F = z[n + "_v"].astype(float), z[n + "_f"]
            out[n] = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
    return out


def _rotate_about(P, p0, axis, ang):
    """Points P rotated by ang [rad] about the line through p0 along the unit vector axis."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    Q = P - p0
    c, s_ = np.cos(ang), np.sin(ang)
    return p0 + Q * c + np.cross(k, Q) * s_ + np.outer(Q @ k, k) * (1 - c)


def _fold(m, side, ang):
    """Fold one flap (the half of the mesh with sign(x) == side) about its root line toward the
    belly (-y) by ang [rad]. The root line: the flap's points nearest the hull, fitted in (z, x)."""
    P = np.asarray(m.points, float)
    sel = np.sign(P[:, 0]) == side
    if not sel.any() or ang == 0.0:
        return P
    Q = P[sel]
    ax_ = np.abs(Q[:, 0])
    root = Q[ax_ <= np.quantile(ax_, 0.03)]
    zc = np.polyfit(root[:, 2], root[:, 0], 1)              # x(z) along the root
    z0, z1 = Q[:, 2].min(), Q[:, 2].max()
    p0 = np.array([np.polyval(zc, z0), np.median(root[:, 1]), z0])
    p1 = np.array([np.polyval(zc, z1), np.median(root[:, 1]), z1])
    # positive ang swings the tip toward -y: about the root line, sense set by the side
    axis = (p1 - p0) * (-side)
    P = P.copy()
    P[sel] = _rotate_about(Q, p0, axis, ang)
    return P


def _outer_skin(m, x_from=4.0, depth=0.35):
    """Drop the model's insides (tank plumbing, downcomers) above x_from [m, model z]: keep the
    triangles within `depth` of the outer envelope r_max(z) (binned every 0.25 m)."""
    P = np.asarray(m.points, float)
    F = np.asarray(m.faces).reshape(-1, 4)[:, 1:]
    c = P[F].mean(1)
    r = np.hypot(c[:, 0], c[:, 1])
    zb = np.floor(c[:, 2] / 0.25).astype(int)
    rmax = np.zeros(zb.max() + 2)
    np.maximum.at(rmax, np.clip(zb, 0, None), r)
    # the envelope of the hull, not of the flaps: cap each bin at the hull radius there
    keep = (c[:, 2] < x_from) | (r > np.minimum(rmax[np.clip(zb, 0, None)], 4.6) - depth)
    out = m.extract_cells(np.flatnonzero(keep)).extract_surface()
    return out


def starship_mesh(x_aft=0.0, flaps=(0.0, 0.0, 0.0, 0.0), verbose=True):
    """Cached per (x_aft, flaps): see _starship_mesh."""
    key = ("ship", float(x_aft), tuple(float(f) for f in flaps))
    if key not in _MEM:
        _MEM[key] = _starship_mesh(x_aft, flaps, verbose)
    return None if _MEM[key] is None else _MEM[key].copy(deep=False)


def _starship_mesh(x_aft=0.0, flaps=(0.0, 0.0, 0.0, 0.0), verbose=True):
    """The reference Starship in rocketcfd's body frame (x up the axis from x_aft, belly -y, the
    flaps at +/-z), the flaps folded toward the belly by `flaps` [deg] (aft +z, aft -z, fwd +z,
    fwd -z, as StarshipParams.flap_deflection). One merged PolyData, or None."""
    parts = _ship_parts()
    if parts is None:
        return None
    import pyvista as pv
    merged = None
    for n, m in parts.items():
        m = m.copy()
        if n == "Starship_V3":
            m = _outer_skin(m)
        P = np.asarray(m.points, float)
        if n == "Lower_flap":
            # model +x is body -z: the aft flap on body +z is the model's -x half
            for side, d in ((-1.0, flaps[0]), (1.0, flaps[1])):
                m.points = P = _fold(m, side, np.radians(d))
        elif n.startswith("Upper_flaps"):
            for side, d in ((-1.0, flaps[2]), (1.0, flaps[3])):
                m.points = P = _fold(m, side, np.radians(d))
        m.points = np.stack([P[:, 2] + x_aft, P[:, 1], -P[:, 0]], 1)
        merged = m if merged is None else merged.merge(m)
    return merged.compute_normals(split_vertices=True, feature_angle=35.0)
