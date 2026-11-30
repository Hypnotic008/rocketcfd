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


def booster_mesh(verbose=True):
    """The reference Super Heavy (body, engines, hot stage) in body coordinates, or None."""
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


def starship_mesh(verbose=True):
    """The reference Starship (an STL / OBJ / GLB export under cad/), or None. Not placed yet:
    the Blender file has to be exported first (see README, Reference CAD)."""
    return None
