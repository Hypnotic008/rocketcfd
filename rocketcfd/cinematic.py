"""Cinematic renders and movies in the style of NASA's LAVA / Fun3D launch-vehicle videos:
black background, metallic body (or surface pressure), vortex surfaces (Q-criterion) coloured
by Mach number, a greyscale numerical-schlieren plane, soft lighting, slow camera moves.

Works on
  * a steady result (flow.vtk): camera orbit / fly-by around the frozen flow;
  * a run recorded with --snapshots N --snap-volume S: the flow evolving in time.

  python -m rocketcfd.cinematic results/glide_patch --mode orbit
  python -m rocketcfd.cinematic results/les_wake --mode evolve --style lava
  python -m rocketcfd.cinematic results/x --mode still --style schlieren --width 3840 --height 2160

Styles: lava (vortices coloured by Mach + schlieren plane), schlieren (schlieren plane only,
shadowgraph look), mach (Mach plane + vortices), pressure (surface Cp + Mach plane).
"""
import argparse
import glob
import json
import os

import numpy as np
import pyvista as pv

from . import derived
from .flowdata import FlowData

STYLES = ("lava", "schlieren", "mach", "pressure", "plume")


# ---------------------------------------------------------------- data
def _pressure(dp, rho, u, v, w, mesh, gam=1.4, v_inf=None):
    """Pressure from a snapshot's p - p_inf. Snapshots recorded before Nov 27 stored it as
    float16, which overflows (inf) above 65504 Pa: behind a Mach 2.8 bow shock the stagnation
    region reaches ~220 kPa. Those cells are rebuilt from the total enthalpy, which is the same
    everywhere in adiabatic flow (shocks included): p = rho (g-1)/g (H0 - |u|^2 / 2)."""
    p_inf = float(mesh["p_inf"])
    p = np.asarray(dp, float) + p_inf
    bad = ~np.isfinite(p)
    if bad.any():
        rho_inf = float(mesh.get("rho_inf", np.nan))
        U2 = u * u + v * v + w * w
        if v_inf is None:
            v_inf = float(np.sqrt(np.nanpercentile(U2[np.isfinite(U2)], 95)))
        if not np.isfinite(rho_inf):
            rho_inf = float(np.nanmedian(rho[np.isfinite(rho)]))
        H0 = gam / (gam - 1.0) * p_inf / rho_inf + 0.5 * v_inf * v_inf
        p[bad] = np.maximum(rho[bad] * (gam - 1.0) / gam * (H0 - 0.5 * U2[bad]), 1e-3 * p_inf)
    return p


def _snap_grid(mesh, snap):
    x, y, z = mesh["vx"], mesh["vy"], mesh["vz"]
    g = pv.RectilinearGrid(x, y, z)
    p_inf = float(mesh["p_inf"])
    f = dict(rho=snap["vol_rho"].astype(np.float32), u=snap["vol_u"].astype(np.float32),
             v=snap["vol_v"].astype(np.float32), w=snap["vol_w"].astype(np.float32),
             p=_pressure(snap["vol_dp"].astype(np.float32), snap["vol_rho"].astype(np.float32),
                         snap["vol_u"].astype(np.float32), snap["vol_v"].astype(np.float32),
                         snap["vol_w"].astype(np.float32), mesh).astype(np.float32))
    solid = mesh["vol_solid"]
    for k in f:
        if k in ("u", "v", "w"):
            f[k] = np.where(solid, 0.0, f[k])
    gam = float(mesh.get("gamma", 1.4))
    f["mach"] = np.sqrt(f["u"] ** 2 + f["v"] ** 2 + f["w"] ** 2) / np.sqrt(gam * np.maximum(f["p"], 1e-6) / np.maximum(f["rho"], 1e-9))
    f["phi"] = np.where(solid, -1.0, 1.0).astype(np.float32)
    for k, a in f.items():
        g.point_data[k] = np.ascontiguousarray(a.transpose(2, 1, 0)).reshape(-1)
    g.point_data["velocity"] = np.column_stack([g.point_data["u"], g.point_data["v"], g.point_data["w"]])
    return g


def load_steady(folder):
    meta = {}
    mp = os.path.join(folder, "loads.json")
    if os.path.exists(mp):
        with open(mp) as fh:
            meta = json.load(fh)
    c = meta.get("condition") or {}
    fs = dict(rho=c["rho"], p=c["p"], u=c["V"], v=0.0, w=0.0) if {"rho", "p", "V"} <= set(c) else None
    g = FlowData(folder, fs)                   # base grid + refinement patches (finest wins)
    surf = None
    sp = os.path.join(folder, "surface_cp.vtk")
    if os.path.exists(sp):
        surf = pv.read(sp)
    elif "phi" in g.base.point_data:
        surf = g.base.contour([0.0], scalars="phi")
    return g, surf, fs


def _surface_from_mesh(mesh, cp=None):
    xyz, faces = mesh["xyz"], mesh["faces"]
    f = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel()
    s = pv.PolyData(np.asarray(xyz, float), f)
    if cp is not None:
        s.point_data["Cp"] = np.asarray(cp, np.float32)
    return s


# ---------------------------------------------------------------- scene
def auto_q(g, frac=0.985):
    q = g.values("Q") if isinstance(g, FlowData) else np.asarray(g.point_data["Q"])
    pos = q[q > 0]
    return float(np.quantile(pos, frac)) if pos.size else 0.0


def build(pl, flow, surf, style, q_level=None, plane_y=None, mach_range=None, cp_range=(-1.0, 1.0), fs=None,
          plane_axis=1, t_range=None):
    """Add the actors for one frame. Returns the Q level used. flow: a FlowData or one grid."""
    fd = flow if isinstance(flow, FlowData) else FlowData.from_grid(flow, fs)
    for n in (["schlieren", "Q"] if style != "pressure" else ["schlieren"]):
        fd.ensure(n)
    mrange = mach_range or [0.0, float(np.nanpercentile(fd.values("mach"), 99.5))]
    b = fd.bounds()
    # the plane: through the axis (or at plane_y), cut by the body
    normal = [0, 0, 0]
    normal[plane_axis] = 1
    origin = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
    origin[plane_axis] = 0.0 if plane_y is None else plane_y
    sl = fd.slice(normal, origin)
    if surf is not None and surf.n_points:          # frame the plane around the vehicle
        sb = surf.bounds
        L = max(sb[1] - sb[0], sb[3] - sb[2], sb[5] - sb[4])
        box = [sb[0] - 0.25 * L, sb[1] + 0.45 * L, sb[2] - 0.35 * L, sb[3] + 0.35 * L, sb[4] - 0.35 * L, sb[5] + 0.35 * L]
        box[2 * plane_axis], box[2 * plane_axis + 1] = b[2 * plane_axis], b[2 * plane_axis + 1]
        sl = sl.clip_box(box, invert=False)
    if "phi" in sl.point_data and np.any(np.asarray(sl.point_data["phi"]) < 0):
        sl = sl.threshold(0.0, scalars="phi")
    if style in ("lava", "schlieren", "plume"):
        pl.add_mesh(sl, scalars="schlieren", cmap="gray", clim=[0.05, 1.0], show_scalar_bar=False,
                    ambient=0.55, diffuse=0.45, specular=0.0, opacity=0.92 if style != "schlieren" else 1.0)
    else:
        pl.add_mesh(sl, scalars="mach", cmap="turbo", clim=mrange, show_scalar_bar=True,
                    scalar_bar_args=dict(title="Mach", color="white", vertical=True, position_x=0.92,
                                         position_y=0.2, height=0.6, width=0.03, fmt="%.2f"))
    ql = q_level
    if style in ("lava", "mach"):
        ql = q_level if q_level is not None else auto_q(fd)
        if ql > 0:
            iso = fd.contour(ql, "Q")
            if iso.n_points:
                if "mach" not in iso.point_data:
                    iso = fd.sample_onto(iso)
                iso = iso.smooth(n_iter=20) if iso.n_points < 3_000_000 else iso
                pl.add_mesh(iso, scalars="mach", cmap="turbo", clim=mrange, smooth_shading=True,
                            specular=0.5, specular_power=25, show_scalar_bar=(style == "lava"),
                            scalar_bar_args=dict(title="Mach", color="white", vertical=True, position_x=0.92,
                                                 position_y=0.2, height=0.6, width=0.03, fmt="%.2f"))
    if style == "plume":
        # hot exhaust: glowing temperature volume, and a hot-gas surface coloured by Mach
        fd.ensure("T")
        T_inf = (fs["p"] / (fs["rho"] * derived.R_AIR)) if fs else float(np.nanpercentile(fd.values("T"), 5))
        if fs and not getattr(fd, "_t_masked", False):
            # gas far thinner than the plume (the near-vacuum round a plume at staging altitude)
            # has a meaningless p / rho: tens of thousands of K in a few almost empty cells, which
            # set the whole colour scale. Count it as ambient.
            rho_cut = 30.0 * float(fs["rho"])
            for g in fd.grids:
                if "rho" in g.point_data and "T" in g.point_data:
                    g.point_data["T"] = np.where(np.asarray(g.point_data["rho"]) < rho_cut, T_inf,
                                                 np.asarray(g.point_data["T"])).astype(np.float32)
            fd._vis = None
            fd._t_masked = True
        T_lo, T_hi = t_range if t_range is not None else plume_t_range(fd, T_inf)
        if T_hi > 1.5 * T_inf and T_hi > T_lo:
            box = [b[0], b[1], b[2], b[3], b[4], b[5]]
            n = 170
            ext = np.array([box[1] - box[0], box[3] - box[2], box[5] - box[4]])
            h = ext.max() / n
            dims = np.maximum((ext / h).astype(int) + 1, 2)
            img = pv.ImageData(dimensions=dims, spacing=(h, h, h), origin=(box[0], box[2], box[4]))
            img = fd.sample_onto(img)
            a_ = np.asarray(img.point_data["T"], float)
            a_[~np.isfinite(a_)] = T_inf
            img.point_data["T"] = np.clip(a_, T_inf, None)
            # glowing exhaust: transparent below T_lo, brighter and more opaque toward T_hi
            pl.add_volume(img, scalars="T", cmap="inferno", clim=[T_lo, T_hi],
                          opacity=[0.0, 0.03, 0.08, 0.16, 0.28, 0.45, 0.65], show_scalar_bar=False)
            # two nested surfaces: a translucent outer one and a bright hot core. With an exhaust
            # fraction ("plumef": the tracer, or an estimate from the total enthalpy) the outer one
            # is the plume's edge (15 % exhaust), however thin and cold the expanding gas gets; a
            # temperature level stopped short of it (expanding exhaust cools to a few hundred K)
            has_f = all("plumef" in g_.point_data for g_ in fd.grids)
            for frac, op in ((0.2, 0.3), (0.65, 0.85)):
                if frac < 0.5 and has_f:
                    hot = fd.contour(0.15, "plumef")
                    if hot.n_points:
                        pl.add_mesh(hot, color="#b03a8c", opacity=0.28, smooth_shading=True, ambient=0.45,
                                    specular=0.2)
                    continue
                hot = fd.contour(T_lo + frac * (T_hi - T_lo), "T")
                if hot.n_points:
                    if "T" not in hot.point_data:
                        hot = fd.sample_onto(hot)
                    pl.add_mesh(hot, scalars="T", cmap="inferno", clim=[T_lo - 0.3 * (T_hi - T_lo), T_hi],
                                opacity=op, smooth_shading=True, ambient=0.45, specular=0.2,
                                show_scalar_bar=(frac > 0.5),
                                scalar_bar_args=dict(title="T [K] (one-gas model)", color="white", vertical=True, position_x=0.92,
                                                     position_y=0.2, height=0.6, width=0.03, fmt="%.0f"))
    if surf is not None and surf.n_points:
        if style == "pressure" and "Cp" in surf.point_data:
            pl.add_mesh(surf, scalars="Cp", cmap="coolwarm", clim=list(cp_range), smooth_shading=True,
                        scalar_bar_args=dict(title="Cp", color="white", vertical=True, position_x=0.04,
                                             position_y=0.2, height=0.6, width=0.03))
        else:
            pl.add_mesh(surf, color="#d6dae0", ambient=0.22, diffuse=0.75, specular=0.55, specular_power=30,
                        smooth_shading=True)
    return ql


def plume_t_range(fd, T_inf):
    """Temperature range for the plume style: from the hot exhaust's upper end."""
    fd.ensure("T")
    Tv = fd.values("T")
    Tv = Tv[np.isfinite(Tv)]
    return max(1.5 * T_inf, float(np.percentile(Tv, 90))), float(np.percentile(Tv, 99.7))


def focus_bounds(fd, surf, style, fs=None):
    """Bounds the camera frames: the vehicle, plus the hot exhaust for the plume style."""
    bb = list(surf.bounds if surf is not None else fd.bounds())
    if style == "plume":
        T_inf = (fs["p"] / (fs["rho"] * derived.R_AIR)) if fs else None
        if T_inf is None:
            fd.ensure("T")
            T_inf = float(np.nanpercentile(fd.values("T"), 5))
        lo_T, _ = plume_t_range(fd, T_inf)
        pts = []
        for v in fd.visible():
            if "T" in v.point_data:
                m = np.asarray(v.point_data["T"]) > lo_T
                if m.any():
                    pts.append(np.asarray(v.points)[m])
        if pts:
            P = np.concatenate(pts)
            lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
            for d in range(3):
                bb[2 * d] = min(bb[2 * d], lo[d])
                bb[2 * d + 1] = max(bb[2 * d + 1], hi[d])
    return tuple(bb)


def setup_plotter(width, height):
    pl = pv.Plotter(off_screen=True, window_size=(width, height))
    pl.set_background("black")
    try:
        pl.enable_anti_aliasing("ssaa")
    except Exception:                       # noqa: BLE001
        pass
    pl.remove_all_lights()
    pl.add_light(pv.Light(position=(-60, -80, 60), focal_point=(36, 0, 0), intensity=0.9))
    pl.add_light(pv.Light(position=(120, 60, 40), focal_point=(36, 0, 0), intensity=0.5, color="#bcd4ff"))
    pl.add_light(pv.Light(light_type="headlight", intensity=0.25))
    return pl


def orbit_cameras(n, bb, elev=0.28, radius=1.25, start_deg=-120.0, sweep_deg=240.0):
    c = np.array([(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2, (bb[4] + bb[5]) / 2])
    L = max(bb[1] - bb[0], bb[3] - bb[2], bb[5] - bb[4])
    cams = []
    for i in range(n):
        a = np.radians(start_deg + sweep_deg * i / max(n - 1, 1))
        pos = c + radius * L * np.array([np.sin(a) * 0.55, -np.cos(a), elev])
        cams.append([tuple(pos), tuple(c), (0, 0, 1)])
    return cams


def title_text(pl, text):
    if text:
        pl.add_text(text, position="upper_left", font_size=11, color="#c8ccd4")


# ---------------------------------------------------------------- products
def render_still(folder, out, style="lava", width=1920, height=1080, q=None, title=None, camera=None):
    flow, surf, fs = load_steady(folder)
    pl = setup_plotter(width, height)
    build(pl, flow, surf, style, q_level=q, fs=fs)
    bb = focus_bounds(flow, surf, style, fs)
    pl.camera_position = camera or orbit_cameras(1, bb, start_deg=-35, sweep_deg=0)[0]
    title_text(pl, title)
    pl.screenshot(out)
    pl.close()
    return out


def render_orbit(folder, out, style="lava", width=1920, height=1080, frames=240, fps=30, q=None, title=None):
    flow, surf, fs = load_steady(folder)
    pl = setup_plotter(width, height)
    build(pl, flow, surf, style, q_level=q, fs=fs)
    title_text(pl, title)
    bb = focus_bounds(flow, surf, style, fs)
    pl.open_movie(out, framerate=fps, quality=8)
    for cam in orbit_cameras(frames, bb):
        pl.camera_position = cam
        pl.write_frame()
    pl.close()
    return out


def render_evolve(folder, out, style="lava", width=1920, height=1080, fps=30, q=None, title=None, every=1,
                  orbit_deg=40.0, progress=None):
    sd = os.path.join(folder, "snapshots")
    mesh = dict(np.load(os.path.join(sd, "mesh.npz")))
    if "vx" not in mesh:
        raise SystemExit("these snapshots have no 3-D fields: rerun with --snapshots N --snap-volume 2")
    files = sorted(glob.glob(os.path.join(sd, "snap_*.npz")))[::every]
    if not files:
        raise SystemExit("no snapshots found")
    rho_inf = float(mesh.get("rho_inf", np.nan))

    hs_th = None
    for fn in ("snapshots/hotstage_mesh.npz", "hotstage_peaks.npz"):
        if os.path.exists(os.path.join(folder, fn)):
            with np.load(os.path.join(folder, fn)) as d_:
                if "h0_jet" in d_.files:
                    hs_th = (float(d_["h0_inf"]), float(d_["h0_jet"]))
            break

    def thin_gas_T(g_, snap_=None):
        """Temperature with gas far thinner than the plume (rho < 30 rho_inf: the near vacuum round a
        plume at staging altitude, where p / rho is meaningless) counted as ambient; and the exhaust
        fraction "plumef" (the tracer, or estimated from the total enthalpy where the gas is at
        least twice as dense as the ambient) for the plume's edge."""
        if not np.isfinite(rho_inf) or style != "plume":
            return g_
        rho_ = np.asarray(g_.point_data["rho"], float)
        pp_ = np.asarray(g_.point_data["p"], float)
        T_ = pp_ / (np.maximum(rho_, 1e-30) * derived.R_AIR)
        T_a = float(mesh["p_inf"]) / (rho_inf * derived.R_AIR)
        g_.point_data["T"] = np.where(rho_ < 30.0 * rho_inf, T_a, T_).astype(np.float32)
        f_ = None
        if snap_ is not None and "vol_Y" in snap_:
            f_ = np.ascontiguousarray(np.asarray(snap_["vol_Y"], np.float32).transpose(2, 1, 0)).reshape(-1)
        elif hs_th is not None:
            V2 = sum(np.asarray(g_.point_data[c], float) ** 2 for c in ("u", "v", "w"))
            h0 = 3.5 * pp_ / np.maximum(rho_, 1e-30) + 0.5 * V2
            f_ = np.clip((h0 - hs_th[0]) / (hs_th[1] - hs_th[0]), 0.0, 1.0)
        if f_ is not None:
            g_.point_data["plumef"] = np.where(rho_ < 2.0 * rho_inf, 0.0, f_).astype(np.float32)
        return g_

    _last = np.load(files[-1])
    last = thin_gas_T(_snap_grid(mesh, _last), _last)
    derived.add_to_grid(last, ["Q"])
    ql = q if q is not None else auto_q(last)               # one level for the whole movie
    mrange = [0.0, float(np.nanpercentile(np.asarray(last.point_data["mach"]), 99.5))]
    trange = None
    if style == "plume":                                     # one temperature range for the whole movie
        fd_last = FlowData.from_grid(last)
        T_inf = float(mesh["p_inf"]) / (float(mesh.get("rho_inf", 1.0)) * derived.R_AIR)
        trange = plume_t_range(fd_last, T_inf)
    pl = setup_plotter(width, height)
    bb = (float(mesh["xyz"][:, 0].min()), float(mesh["xyz"][:, 0].max()), float(mesh["xyz"][:, 1].min()),
          float(mesh["xyz"][:, 1].max()), float(mesh["xyz"][:, 2].min()), float(mesh["xyz"][:, 2].max()))
    cams = orbit_cameras(len(files), bb, start_deg=-60.0, sweep_deg=orbit_deg)
    pl.open_movie(out, framerate=fps, quality=8)
    for i, fpath in enumerate(files):
        snap = np.load(fpath)
        g = thin_gas_T(_snap_grid(mesh, snap), snap)
        surf = _surface_from_mesh(mesh, snap["cp"].astype(np.float32) if "cp" in snap else None)
        pl.clear_actors()
        build(pl, g, surf, style, q_level=ql, mach_range=mrange, t_range=trange)
        title_text(pl, (title or "") + f"   t = {float(snap['t']):.3f} s")
        pl.camera_position = cams[i]
        pl.write_frame()
        if progress:
            progress(i + 1, len(files))
    pl.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--mode", choices=["still", "orbit", "evolve", "schlieren", "flow", "flow-orbit", "buffet", "hotstage"],
                    default="still",
                    help="schlieren: 2-D side-on schlieren film of the snapshots (no model); flow: the 3-D model "
                         "with tracer streaks through the recorded flow; flow-orbit: the same on a steady result")
    ap.add_argument("--plane", choices=["xz", "xy"], default=None,
                    help="schlieren: plane through the axis (default xz); hotstage: the side panels' plane "
                         "(default xy, through a sea-level engine and an RVac)")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("X0", "X1"),
                    help="schlieren: zoom to this axial window [m] (x from the engine end)")
    ap.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("Y0", "Y1"),
                    help="schlieren: zoom to this cross window [m] (recorded out to +/-15 m)")
    ap.add_argument("--camera", choices=["three-quarter", "fins", "flyby", "cutaway", "outside", "orbit", "stack", "closeup"], default=None,
                    help="flow: framing (three-quarter (default), fins, flyby: wide, then a push in along the hull "
                         "to the fins); hotstage: cutaway (default), outside, orbit, closeup (the gap, the bells, the vents)")
    ap.add_argument("--quantity", choices=["temperature", "pressure"], default="temperature",
                    help="hotstage: surface colouring")
    ap.add_argument("--no-volume", action="store_true", help="hotstage: no plume volume rendering (faster)")
    ap.add_argument("--plume", choices=["speed", "temperature", "glow", "lava", "streams", "air"], default="speed",
                    help="hotstage: what the plume volume shows: gas speed (the jets from the nozzle exits, "
                         "default), gas temperature (hottest where the gas stopped: dome, aft cavity) or glow "
                         "(the exhaust glowing by temperature, with bloom: the film look) or lava (exhaust mass fraction "
                         "purple to yellow with the 90 %% exhaust surface, as NASA LAVA shows plumes)")
    ap.add_argument("--compare", default=None,
                    help="hotstage: a second run's folder, rendered side by side with the first (same options)")
    ap.add_argument("--labels", nargs=2, default=None, help="hotstage --compare: a label under each run")
    ap.add_argument("--no-ghost", action="store_true",
                    help="hotstage cutaway: leave the near half out instead of drawing it see-through")
    ap.add_argument("--diagnose", action="store_true",
                    help="hotstage: print what the first frame draws (wall values, plume voxels, versions)")
    ap.add_argument("--panels", choices=["temperature-pressure", "schlieren"], default="temperature-pressure",
                    help="hotstage: side panels (schlieren: density-gradient schlieren over gas temperature)")
    ap.add_argument("--no-vortices", action="store_true", help="flow: no vortex surfaces")
    ap.add_argument("--surface", choices=["cp", "metal"], default="cp", help="flow: vehicle coloured by Cp, or steel")
    ap.add_argument("--flow-plane", choices=["schlieren", "mach", "none"], default="schlieren",
                    help="flow: backdrop plane through the axis")
    ap.add_argument("--no-shocks", action="store_true", help="flow: no shock surfaces")
    ap.add_argument("--trail", type=int, default=14, help="flow: streak length in frames")
    ap.add_argument("--no-streaks", action="store_true", help="flow: no tracer streaks")
    ap.add_argument("--q-frac", type=float, default=0.97,
                    help="flow: vortex-surface level as a quantile of positive Q (lower = more vortex tubes)")
    ap.add_argument("--shock-opacity", type=float, default=0.08, help="flow: opacity of the shock sheets")
    ap.add_argument("--tween", type=int, default=1,
                    help="flow: frames per snapshot interval, fields blended between snapshots (smoother motion)")
    ap.add_argument("--volume", action="store_true",
                    help="flow: volume-render the density jump (3-D schlieren smoke) instead of shock sheets")
    ap.add_argument("--oil-flow", action="store_true",
                    help="flow: surface oil-flow lines on the hull (near-wall flow, separation lines)")
    ap.add_argument("--start", type=int, default=0,
                    help="flow / schlieren: skip this many snapshots at the start (a start-up transient)")
    ap.add_argument("--refine", type=int, default=None,
                    help="flow: cut the shock / vortex surfaces from the flow resampled this many times finer "
                         "(default: 2 on volumes recorded coarser than 0.45 m, else 1)")
    ap.add_argument("--workers", type=int, default=1,
                    help="hotstage: render in this many processes at once, each a slice of the frames, joined at "
                         "the end (frames are independent; ~N times faster while the CPU has cores to spare)")
    ap.add_argument("--frame-range", type=int, nargs=2, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--still-frame", type=int, default=None, help="flow: write only this frame, as a PNG")
    ap.add_argument("--style", choices=STYLES, default="lava")
    ap.add_argument("--out", default=None, help="output file (default: in the results folder)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=240, help="orbit: number of frames")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--every", type=int, default=1, help="evolve: use every n-th snapshot")
    ap.add_argument("--q", type=float, default=None, help="Q-criterion level (default: automatic)")
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    if a.camera is None:
        a.camera = "cutaway" if a.mode == "hotstage" else "three-quarter"
    if a.plane is None:
        a.plane = "xy" if a.mode == "hotstage" else "xz"
    if a.mode == "hotstage" and a.compare:
        from .hotstage_movie import render_compare
        ext = "png" if a.still_frame is not None else "mp4"
        out = a.out or os.path.join(a.folder, f"hotstage_compare.{ext}")
        render_compare([a.folder, a.compare], out, labels=a.labels, title=a.title, still_frame=a.still_frame,
                       fps=a.fps, quantity=a.quantity, camera=a.camera, tween=max(a.tween, 1), plane=a.plane or "xy",
                       panels=a.panels, ghost=not a.no_ghost, plume=a.plume, volume=not a.no_volume)
        print(f"wrote {out}")
        return
    if a.mode == "hotstage":
        from .hotstage_movie import render_hotstage
        ext = "png" if a.still_frame is not None else "mp4"
        out = a.out or os.path.join(a.folder, f"hotstage_{a.quantity}_{a.camera}" +
                                    ("_schlieren" if a.panels == "schlieren" else "") +
                                    (f"_{a.plume}" if a.plume != "speed" else "") +
                                    (f"_f{a.still_frame}" if a.still_frame is not None else "") + f".{ext}")
        if a.workers > 1 and a.still_frame is None and not a.frame_range:
            return _parallel_hotstage(a, out)
        render_hotstage(a.folder, out, a.quantity, a.camera, a.width, a.height, a.fps, tween=max(a.tween, 1),
                        frame_range=a.frame_range,
                        start=a.start, still_frame=a.still_frame, title=a.title, volume=not a.no_volume, plane=a.plane, panels=a.panels,
                        ghost=not a.no_ghost, diagnose=a.diagnose, plume=a.plume,
                        progress=lambda i, n: print(f"frame {i}/{n}", flush=True))
        print(f"wrote {out}")
        return
    ext = "png" if a.mode in ("still", "buffet") else "mp4"
    tag = a.style if a.mode in ("still", "orbit", "evolve") else (a.plane if a.mode == "schlieren" else a.camera)
    out = a.out or os.path.join(a.folder, f"cinematic_{a.mode}_{tag}.{ext}")
    prog = lambda i, n: print(f"frame {i}/{n}", flush=True)
    if a.mode == "buffet":
        out = a.out or os.path.join(a.folder, "buffet_cp.png")
        print("wrote", render_buffet(a.folder, out, a.width, a.height, start=a.start, title=a.title))
        return
    if a.mode == "schlieren":
        if (a.xlim or a.ylim) and not a.out:
            out = out[:-4] + "_zoom.mp4"
        render_schlieren2d(a.folder, out, a.plane, a.width, a.height, a.fps, title=a.title, progress=prog,
                           xlim=a.xlim, ylim=a.ylim, start=a.start)
    elif a.mode in ("flow", "flow-orbit"):
        if a.still_frame is not None and not a.out:
            out = out[:-4] + f"_f{a.still_frame}.png"
        render_flow(a.folder, out, a.width, a.height, a.fps, a.q, a.title, a.frames,
                    "evolve" if a.mode == "flow" else "orbit", prog, not a.no_vortices, a.camera,
                    surface=a.surface, plane=a.flow_plane, shocks=not a.no_shocks, trail=a.trail,
                    still_frame=a.still_frame, streaks=not a.no_streaks, refine=a.refine, start=a.start,
                    oil=a.oil_flow, volume=a.volume, tween=a.tween, q_frac=a.q_frac,
                    shock_opacity=a.shock_opacity)
    elif a.mode == "still":
        render_still(a.folder, out, a.style, a.width, a.height, a.q, a.title)
    elif a.mode == "orbit":
        render_orbit(a.folder, out, a.style, a.width, a.height, a.frames, a.fps, a.q, a.title)
    else:
        render_evolve(a.folder, out, a.style, a.width, a.height, a.fps, a.q, a.title, a.every,
                      progress=lambda i, n: print(f"frame {i}/{n}", flush=True))
    print(f"wrote {out}")




# ---------------------------------------------------------------- vehicle model for movies
def vehicle_meshes(meta=None, h=0.06, reference=True):
    """High-resolution booster body (cached STL, made once from the geometry) plus the grid fins at
    their deflections (rocketcfd.viewer.fin_meshes). Returns (body, [fins])."""
    from .viewer import fin_meshes
    from . import refcad
    ref = refcad.booster_mesh() if reference else None
    if ref is not None:
        # the detailed reference model (engines, plumbing, hot stage): see rocketcfd/refcad.py
        fbase = refcad.grid_fin_local()
        fins = fin_meshes(meta or {"fins": {"model": "parametric"}}, base=fbase,
                          x_center=refcad.booster_fin_x() if fbase is not None else None)
        return ref, fins
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f"_body_v3b_h{h:g}.stl")
    if not os.path.exists(path):
        from .vehicles.super_heavy import super_heavy_sdf, v3_params
        from .output import write_stl_chunked
        P = v3_params(fin_model="none", bell_hollow=0.7)
        print(f"building the body model ({h} m, once) -> {path}", flush=True)
        write_stl_chunked(lambda X, Y, Z: super_heavy_sdf(X, Y, Z, P), (-0.8, -6.2, -6.2), (P.length + 0.2, 6.2, 6.2), h, path)
    body = pv.read(path).smooth(n_iter=15)
    # the V3 hot stage stays with the booster: the truss of round tubes and the dome's protection
    # plates, meshed over the top few metres only (cached alongside)
    hpath = os.path.join(root, f"_hotstage_v3_h{min(h, 0.05):g}.stl")
    try:
        if not os.path.exists(hpath):
            from .vehicles.starship import StarshipParams, interstage_sdf
            from .vehicles.super_heavy import v3_params
            from .output import write_stl_chunked
            P = v3_params(fin_model="none")
            S = StarshipParams(ring_style="v3_truss")
            print(f"building the hot-stage model (once) -> {hpath}", flush=True)
            write_stl_chunked(lambda X, Y, Z: interstage_sdf(X, Y, Z, S, P.tank_top_x, P.dome_rise),
                              (P.tank_top_x - 0.3, -4.8, -4.8), (S.x_aft + 0.3, 4.8, 4.8), min(h, 0.05), hpath)
        body = body.merge(pv.read(hpath).smooth(n_iter=10))
    except Exception as e:                                  # noqa: BLE001
        print("hot stage not drawn:", e)
    fins = fin_meshes(meta or {"fins": {"model": "parametric"}})
    return body, fins


def add_vehicle(pl, body, fins, color="#c9ced6"):
    pl.add_mesh(body, color=color, ambient=0.22, diffuse=0.75, specular=0.5, specular_power=30, smooth_shading=True)
    for f in fins:
        pl.add_mesh(f, color="#9aa2ad", ambient=0.25, diffuse=0.7, specular=0.3)


# ---------------------------------------------------------------- buffet maps (LES statistics)
def _parallel_hotstage(a, out):
    """Render a hotstage film in a.workers processes (contiguous frame slices of the same command),
    then join the pieces without re-encoding."""
    import shutil
    import subprocess
    import sys
    import tempfile
    from .hotstage_movie import hotstage_frame_count
    n = hotstage_frame_count(a.folder, max(a.tween, 1), a.start)
    w = max(1, min(a.workers, n))
    per = -(-n // w)
    tmp = tempfile.mkdtemp(prefix="hotstage_parts_", dir=os.path.dirname(os.path.abspath(out)))
    argv = [x for x in sys.argv[1:]]
    # drop --workers / --out from the original command; each worker gets its slice and its own file
    clean, skip = [], 0
    for x in argv:
        if skip:
            skip -= 1
            continue
        if x in ("--workers", "--out"):
            skip = 1
            continue
        clean.append(x)
    procs, segs = [], []
    for k in range(w):
        k0, k1 = k * per, min(n, (k + 1) * per)
        if k0 >= k1:
            continue
        seg = os.path.join(tmp, f"part{k:02d}.mp4")
        segs.append(seg)
        cmd = [sys.executable, "-m", "rocketcfd.cinematic"] + clean + ["--frame-range", str(k0), str(k1), "--out", seg]
        log = open(seg + ".log", "w")
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, k0, k1))
    print(f"{n} frames in {len(procs)} processes (logs in {tmp})", flush=True)
    bad = []
    for p_, log, k0, k1 in procs:
        if p_.wait() != 0:
            bad.append(f"frames {k0}-{k1} (see {log.name})")
        log.close()
    if bad:
        raise SystemExit("render failed: " + "; ".join(bad))
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as fh:
        fh.write("".join(f"file '{os.path.abspath(s_)}'\n" for s_ in segs))
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", out], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {out}")


def render_buffet(folder, out, width=1920, height=1080, start=0, title=None):
    """Mean surface pressure and its fluctuation (Cp_rms) over the recorded snapshots, on the
    windward and leeward sides: where an unsteady (LES) run buffets the hull and the fins'
    surroundings. Uses the surface Cp every snapshot records; skip a start-up transient with
    `start`. Cp_rms is the standard deviation over the snapshots, so it needs a run whose
    snapshots span at least a flow-through or two of developed flow."""
    from scipy.spatial import cKDTree
    from .vehicles.super_heavy import _az
    sd = os.path.join(folder, "snapshots")
    mesh = dict(np.load(os.path.join(sd, "mesh.npz")))
    files = sorted(glob.glob(os.path.join(sd, "snap_*.npz")))[start:]
    if len(files) < 3:
        raise SystemExit("buffet maps need at least 3 snapshots")
    cps = np.stack([np.load(f)["cp"].astype(np.float32) for f in files])
    ts = [float(np.load(f)["t"]) for f in (files[0], files[-1])]
    mean, rms = cps.mean(0), cps.std(0)
    meta = {}
    mp = os.path.join(folder, "loads.json")
    if os.path.exists(mp):
        with open(mp) as fh:
            meta = json.load(fh)
    body, fins = vehicle_meshes(meta)
    # the recorded surface is the base grid's (coarse): inverse-distance weights over the 6 nearest
    # of its points onto the display mesh, instead of nearest-point blocks
    dist, idx = cKDTree(mesh["xyz"].astype(float)).query(np.asarray(body.points), k=6)
    wts = 1.0 / np.maximum(dist, 1e-3) ** 2
    wts /= wts.sum(1, keepdims=True)
    body = body.copy()
    body.point_data["Cp mean"] = (mean[idx] * wts).sum(1)
    body.point_data["Cp rms"] = (rms[idx] * wts).sum(1)
    tw = _az(float(meta.get("condition_windward", 180.0)))
    wdir = np.array([0.0, np.cos(tw), np.sin(tw)])           # the side the air comes from
    up = np.array([0.0, -np.sin(tw), np.cos(tw)])
    bb = body.bounds
    fb = np.array([f_.bounds for f_ in fins]) if fins else np.array([bb])
    span = max(fb[:, 3].max(), fb[:, 5].max(), bb[3], bb[5]) - min(fb[:, 2].min(), fb[:, 4].min(), bb[2], bb[4])
    c = np.array([(bb[0] + bb[1]) / 2, 0.0, 0.0])
    D = 1.05 * (bb[1] - bb[0])
    hi_m = float(max(abs(np.percentile(mean, 2)), abs(np.percentile(mean, 98)), 0.05))
    hi_r = float(max(np.percentile(rms, 99.5), 1e-4))
    # four full-width rows (the booster is ~8:1): mean windward / leeward, rms windward / leeward
    pl = pv.Plotter(off_screen=True, window_size=(width, height), shape=(4, 1), border=False)
    rows = [("Cp mean", "coolwarm", [-hi_m, hi_m], "windward", 1.0), ("Cp mean", "coolwarm", [-hi_m, hi_m], "leeward", -1.0),
            ("Cp rms", "magma", [0.0, hi_r], "windward", 1.0), ("Cp rms", "magma", [0.0, hi_r], "leeward", -1.0)]
    for r_, (fld, cmap, clim, side, sgn) in enumerate(rows):
        pl.subplot(r_, 0)
        pl.set_background("#05070d", top="#141c2c")
        pl.add_mesh(body, scalars=fld, cmap=cmap, clim=clim, smooth_shading=True, ambient=0.35, diffuse=0.7,
                    specular=0.2, show_scalar_bar=True,
                    scalar_bar_args=dict(title=fld, color="white", vertical=True, height=0.72, width=0.018,
                                         position_x=0.95, position_y=0.12, fmt="%.2f", title_font_size=11,
                                         label_font_size=10, n_labels=3))
        for f_ in fins:
            pl.add_mesh(f_, color="#8d949e", ambient=0.3)
        pl.add_text(f"{fld}, {side} side", position="upper_left", font_size=9, color="#c8ccd4")
        pl.camera_position = [tuple(c + sgn * D * wdir), tuple(c), tuple(up)]
        pl.enable_parallel_projection()
        aspect = width / (height / 4.0)
        pl.camera.parallel_scale = 0.5 * max(1.08 * (bb[1] - bb[0]) / aspect, 1.08 * span)
    pl.subplot(3, 0)
    pl.add_text((title + "   " if title else "") + f"{len(files)} snapshots, t = {ts[0]*1e3:.0f}-{ts[1]*1e3:.0f} ms",
                position="lower_left", font_size=9, color="#9aa3b0")
    pl.screenshot(out)
    pl.close()
    return out


# ---------------------------------------------------------------- 2-D schlieren movie (no model)
def _schlieren_layers(mesh, plane, snap0):
    """Every grid that has data on the plane through the axis, coarsest first:
    (name, a axis, b axis, solid 2-D, cell size, getter(snap) -> field 2-D, kind)."""
    b_key = "y" if plane == "xy" else "z"
    dens = f"rho_{plane}" in snap0
    layers = []
    # base grid: full-resolution plane (density on new runs, Mach on older ones)
    a_ax, b_ax = mesh["x"].astype(float), mesh[b_key].astype(float)
    key = f"rho_{plane}" if dens else f"mach_{plane}"
    h0 = float(min(np.min(np.diff(a_ax)), np.min(np.diff(b_ax))))
    layers.append(("base", a_ax, b_ax, mesh[f"solid_{plane}"].astype(bool), h0,
                   (lambda sn, k=key: sn[k].astype(np.float32).astype(float))))
    n_pp = int(mesh.get("n_plane_patches", 0))
    if n_pp and dens:
        for k in range(n_pp):
            if f"pp{k}_{plane}_a" not in mesh:
                continue
            a_, b_ = mesh[f"pp{k}_{plane}_a"].astype(float), mesh[f"pp{k}_{plane}_b"].astype(float)
            h = float(min(np.min(np.diff(a_)), np.min(np.diff(b_))))
            layers.append((f"pp{k}", a_, b_, mesh[f"pp{k}_{plane}_solid"].astype(bool), h,
                           (lambda sn, k=k: sn[f"pp{k}_{plane}_rho"].astype(np.float32).astype(float))))
    else:
        # older runs: slice the recorded patch volumes (strided) where they reach the plane
        gam = float(mesh.get("gamma", 1.4))
        p_inf = float(mesh["p_inf"])
        for k in range(int(mesh.get("n_patches", 0))):
            c = mesh[f"p{k}_{'z' if plane == 'xy' else 'y'}"].astype(float)
            if len(c) < 2:
                continue
            j = int(np.argmin(np.abs(c)))
            if abs(c[j]) > 0.5 * float(np.max(np.diff(c))) + 1e-9:
                continue
            a_, b_ = mesh[f"p{k}_x"].astype(float), mesh[f"p{k}_{b_key}"].astype(float)
            take = (lambda A, j=j: A[:, :, j]) if plane == "xy" else (lambda A, j=j: A[:, j, :])
            h = float(min(np.min(np.diff(a_)), np.min(np.diff(b_))))

            def get(sn, k=k, take=take):
                r = take(sn[f"p{k}_rho"]).astype(float)
                if dens:
                    return r
                u, v, w = (take(sn[f"p{k}_{c_}"]).astype(float) for c_ in "uvw")
                pr = np.maximum(_pressure(take(sn[f"p{k}_dp"]).astype(float), r, u, v, w,
                                          dict(p_inf=p_inf, rho_inf=mesh.get("rho_inf", np.nan)), gam), 1e-6)
                return np.sqrt(u * u + v * v + w * w) / np.sqrt(gam * pr / np.maximum(r, 1e-9))
            layers.append((f"p{k}", a_, b_, take(mesh[f"p{k}_solid"]).astype(bool), h, get))
    layers.sort(key=lambda L: -L[4])
    return layers, ("density" if dens else "Mach number")


def render_schlieren2d(folder, out, plane="xz", width=1920, height=1080, fps=30, k=5.0, title=None,
                       progress=None, xlim=None, ylim=None, start=0):
    """Side-on numerical schlieren of the recorded snapshots, like a wind-tunnel schlieren film:
    gradient magnitude on the plane through the axis (dark = steep), the vehicle a black silhouette.

    Composites every grid on the plane, finest on top: the base grid at full resolution plus the
    refinement patches (e.g. 4 cm around the grid fins). Runs recorded before full-resolution
    density planes existed use the full-resolution Mach planes instead (shocks look the same)."""
    import imageio.v2 as iio
    from PIL import Image, ImageDraw, ImageFont
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import distance_transform_edt
    sd = os.path.join(folder, "snapshots")
    mesh = dict(np.load(os.path.join(sd, "mesh.npz")))
    files = sorted(glob.glob(os.path.join(sd, "snap_*.npz")))[start:]
    if not files:
        raise SystemExit(f"no snapshots in {sd}")
    layers, kind = _schlieren_layers(mesh, plane, np.load(files[0]))
    base = layers[0]
    a0, a1, b0, b1 = base[1][0], base[1][-1], base[2][0], base[2][-1]
    if xlim:                                                    # zoom: crop to this window [m]
        a0, a1 = max(a0, xlim[0]), min(a1, xlim[1])
    if ylim:
        b0, b1 = max(b0, ylim[0]), min(b1, ylim[1])
    hp = max((a1 - a0) / width, (b1 - b0) / height)            # metres per pixel, fit the frame
    A = a0 + hp * (np.arange(int((a1 - a0) / hp)) + 0.5)
    B = b0 + hp * (np.arange(int((b1 - b0) / hp)) + 0.5)
    print(f"schlieren ({kind} gradient, plane {plane}): {len(layers)} grids, finest "
          f"{min(L[4] for L in layers) * 100:.0f} cm, {hp * 100:.1f} cm per pixel")
    # per layer: the pixel rectangle it covers, and the nearest-fluid fill for its solid cells
    prep = []
    solid_img = np.zeros((len(A), len(B)))
    for name, a_, b_, sol, h, get in layers:
        h = round(h, 4)
        ia = slice(np.searchsorted(A, a_[0]), np.searchsorted(A, a_[-1], "right"))
        ib = slice(np.searchsorted(B, b_[0]), np.searchsorted(B, b_[-1], "right"))
        if ia.stop <= ia.start or ib.stop <= ib.start:
            continue
        AA, BB = np.meshgrid(A[ia], B[ib], indexing="ij")
        pts = np.stack([AA.ravel(), BB.ravel()], -1)
        fill = distance_transform_edt(sol, return_distances=False, return_indices=True) if sol.any() and (~sol).any() else None
        solid_img[ia, ib] = RegularGridInterpolator((a_, b_), sol.astype(float))(pts).reshape(AA.shape)
        prep.append((h, a_, b_, sol, get, fill, ia, ib, pts, AA.shape))
    # refinement levels (patches of one cell size), coarsest first. Each level is blended in over a
    # few of its own cells from the edge of its covered area, and the thin gaps between
    # neighbouring patches (interiors only are recorded) are filled from the nearest patch pixel,
    # so no patch outlines show
    from scipy.ndimage import binary_closing
    levels = []
    for h in sorted({P[0] for P in prep}, reverse=True):
        members = [P for P in prep if P[0] == h]
        cov = np.zeros((len(A), len(B)), bool)
        for P in members:
            cov[P[6], P[7]] = True
        if h == prep[0][0]:
            levels.append((members, None, None, None))
            continue
        gap = max(2, int(np.ceil(2.5 * h / hp)))
        closed = binary_closing(cov, iterations=gap) | cov
        near = distance_transform_edt(~cov, return_distances=False, return_indices=True)
        dist = distance_transform_edt(closed) * hp
        wgt = np.clip(dist / (3.0 * h), 0.0, 1.0)
        levels.append((members, cov, closed, (near, wgt)))

    def grad_image(snap):
        g_img = np.zeros((len(A), len(B)))
        for members, cov, closed, aux in levels:
            g_lev = g_img if cov is None else np.zeros_like(g_img)
            for h, a_, b_, sol, get, fill, ia, ib, pts, shp in members:
                f = get(snap)
                if fill is not None:
                    f = f[tuple(fill)]                            # walls: no step into solid values
                ga, gb = np.gradient(f, a_, b_)
                g_lev[ia, ib] = RegularGridInterpolator((a_, b_), np.hypot(ga, gb))(pts).reshape(shp)
            if cov is not None:
                near, wgt = aux
                g_lev = g_lev[tuple(near)]                         # gaps between patches
                g_img = np.where(closed, wgt * g_lev + (1.0 - wgt) * g_img, g_img)
        return g_img

    body = solid_img > 0.5
    ref = float(np.percentile(grad_image(np.load(files[-1]))[~body], 99.0)) or 1.0
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(14, height // 50))
    except OSError:
        font = ImageFont.load_default()
    ox, oy = (width - len(A)) // 2, (height - len(B)) // 2
    writer = iio.get_writer(out, fps=fps, codec="libx264", quality=9, macro_block_size=8)
    for i, fpath in enumerate(files):
        snap = np.load(fpath)
        img = np.exp(-k * np.minimum(grad_image(snap) / ref, 1.0))
        img *= np.clip(1.0 - (solid_img - 0.35) / 0.3, 0.0, 1.0)  # anti-aliased black silhouette
        frame = np.zeros((height, width), np.uint8)
        frame[oy:oy + len(B), ox:ox + len(A)] = (255 * img.T[::-1]).astype(np.uint8)
        im = Image.fromarray(frame).convert("RGB")
        txt = (title + "   " if title else "") + f"t = {float(snap['t']) * 1e3:.1f} ms"
        ImageDraw.Draw(im).text((width // 100, height // 60), txt, fill=(255, 255, 255), font=font,
                                stroke_width=max(2, height // 400), stroke_fill=(0, 0, 0))
        writer.append_data(np.asarray(im))
        if progress:
            progress(i + 1, len(files))
    writer.close()
    return out


# ---------------------------------------------------------------- particles through the flow
class Tracers:
    """Massless tracer particles emitted from a ring around the vehicle upstream and carried by the
    (possibly changing) velocity field; drawn as short streaks coloured by Mach."""

    def __init__(self, axes, bb, flow_dir, n_per_frame=110, tail=5, r_in=3.6, r_out=9.5, seed=1, target=None,
                 upstream=None, max_age=None):
        self.ax = axes
        self.rng = np.random.default_rng(seed)
        self.n = n_per_frame
        self.tail = tail
        self.dir = np.asarray(flow_dir, float) / np.linalg.norm(flow_dir)
        c = np.array([(bb[0] + bb[1]) / 2, 0.0, 0.0])
        L = bb[1] - bb[0]
        # emitter: a ring perpendicular to the flow, `upstream` metres before `target` along the flow
        # (default: just ahead of the vehicle), so the particles arrive where the camera looks
        if target is None:
            self.origin = c - self.dir * (0.5 * L + 4.0)
        else:
            self.origin = np.asarray(target, float) - self.dir * upstream
        tmp = np.array([0.0, 1.0, 0.0]) if abs(self.dir[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        self.e1 = np.cross(self.dir, tmp); self.e1 /= np.linalg.norm(self.e1)
        self.e2 = np.cross(self.dir, self.e1)
        self.r_in, self.r_out = r_in, r_out
        self.paths = np.zeros((0, tail, 3))
        self.age = np.zeros(0, int)
        self.max_age = max_age
        self.lo = np.array([a[0] for a in axes]); self.hi = np.array([a[-1] for a in axes])

    def emit(self):
        r = np.sqrt(self.rng.uniform(self.r_in ** 2, self.r_out ** 2, self.n))     # a ring around the hull
        th = self.rng.uniform(0, 2 * np.pi, self.n)
        p = self.origin + (r * np.cos(th))[:, None] * self.e1 + (r * np.sin(th))[:, None] * self.e2
        p += self.dir * self.rng.uniform(0.0, 2.0, self.n)[:, None]
        new = np.repeat(p[:, None, :], self.tail, 1)
        self.paths = np.concatenate([self.paths, new])
        self.age = np.concatenate([self.age, np.zeros(self.n, int)])

    def step(self, vel_interp, solid_interp, dt, substeps=4):
        self.emit()
        P = self.paths[:, -1].copy()
        h = dt / substeps
        for _ in range(substeps):
            v1 = vel_interp(np.clip(P, self.lo, self.hi))
            v2 = vel_interp(np.clip(P + 0.5 * h * v1, self.lo, self.hi))
            P = P + h * v2
        self.paths = np.concatenate([self.paths[:, 1:], P[:, None]], 1)
        self.age += 1
        inside = np.all((P > self.lo) & (P < self.hi), axis=1)
        ok = inside & (solid_interp(np.clip(P, self.lo, self.hi)) < 0.5)
        if self.max_age:
            ok &= self.age < self.max_age
        self.paths = self.paths[ok]
        self.age = self.age[ok]

    def polydata(self, mach_interp):
        n, t, _ = self.paths.shape
        if n == 0:
            return None
        pts = self.paths.reshape(-1, 3)
        lines = np.hstack([np.full((n, 1), t), np.arange(n * t).reshape(n, t)]).ravel()
        poly = pv.PolyData(pts, lines=lines)
        poly.point_data["mach"] = mach_interp(np.clip(pts, self.lo, self.hi))
        return poly


def _interps(x, y, z, u, v, w, mach, solid, plevels=()):
    if plevels:
        fg = _FinestGrid([((x, y, z), dict(u=u, v=v, w=w, mach=mach, solid=solid.astype(float)))]
                         + [(ax_, {k: f_[k] for k in ("u", "v", "w", "mach", "solid")}) for ax_, f_ in plevels])
        vel = lambda P: np.stack([fg("u", P), fg("v", P), fg("w", P)], -1)
        return vel, (lambda P: fg("mach", P)), (lambda P: fg("solid", P))
    from scipy.interpolate import RegularGridInterpolator as RGI
    ax = (x, y, z)
    iu, iv, iw = (RGI(ax, a, bounds_error=False, fill_value=0.0) for a in (u, v, w))
    vel = lambda P: np.stack([iu(P), iv(P), iw(P)], -1)
    im = RGI(ax, mach, bounds_error=False, fill_value=0.0)
    isd = RGI(ax, solid.astype(float), bounds_error=False, fill_value=0.0)
    return vel, im, isd


class _FinestGrid:
    """Point sampling over the base grid and its refinement patches: each point takes its value
    from the finest grid that contains it (patches applied coarse to fine)."""

    def __init__(self, levels):
        from scipy.interpolate import RegularGridInterpolator as RGI
        self.levels = []
        order = sorted(levels, key=lambda L: -min(float(np.min(np.diff(a))) for a in L[0]))
        for n_, (axes, fields) in enumerate(order):
            lo = np.array([a[0] for a in axes]); hi = np.array([a[-1] for a in axes])
            if n_ == 0:
                ints = {k: RGI(axes, a, bounds_error=False, fill_value=0.0) for k, a in fields.items()}
            else:
                # a recorded patch spans its cell centres only: half a cell short of its box on
                # every side, so points between two neighbouring patches fell back to the coarse
                # grid (stripes across the hull Cp at every patch edge). Each patch covers its
                # full box, extrapolating linearly over that half cell.
                h = np.array([float(np.min(np.diff(a))) if len(a) > 1 else 0.0 for a in axes])
                lo, hi = lo - 0.51 * h, hi + 0.51 * h
                ints = {k: RGI(axes, a, bounds_error=False, fill_value=None) for k, a in fields.items()}
            self.levels.append((lo, hi, ints))

    # which points fall in which patch: the same body / oil-flow points against the same patches
    # every frame, so cached (it was ~3.5 s of a 13 s frame with 74 patches and 1 M points)
    _inside_cache = {}

    def _inside(self, P):
        key = (P.shape, float(P[:, 0].sum()), float(P[:, 1].sum()),
               tuple((tuple(lo), tuple(hi)) for lo, hi, _ in self.levels[1:]))
        hit = _FinestGrid._inside_cache.get(key)
        if hit is None:
            hit = []
            for lo, hi, _ in self.levels[1:]:
                # cheap x test first, the full box test only on those points
                cand = np.flatnonzero((P[:, 0] > lo[0]) & (P[:, 0] < hi[0]))
                if cand.size:
                    sub = P[cand]
                    cand = cand[np.all((sub[:, 1:] > lo[1:]) & (sub[:, 1:] < hi[1:]), axis=1)]
                hit.append(cand)
            if len(_FinestGrid._inside_cache) > 8:
                _FinestGrid._inside_cache.clear()
            _FinestGrid._inside_cache[key] = hit
        return hit

    def __call__(self, name, P):
        P = np.asarray(P, float)
        out = self.levels[0][2][name](P)
        for (lo, hi, ints), idx in zip(self.levels[1:], self._inside(P)):
            if idx.size:
                out[idx] = ints[name](P[idx])
        return out


def _patch_level(x, y, z, u, v, w, rho, p, solid, gamma=1.4):
    """One refinement patch as a _FinestGrid level (velocity, Mach, solid, wall-filled pressure)."""
    u, v, w = (np.where(solid, 0.0, a) for a in (u, v, w))
    mach = np.sqrt(u * u + v * v + w * w) / np.sqrt(gamma * np.maximum(p, 1e-6) / np.maximum(rho, 1e-9))
    return ((x, y, z), dict(u=u, v=v, w=w, mach=mach, solid=solid.astype(float), pf=_fill_solid(p, solid),
                            rho=_fill_solid(rho, solid)))


def _refine_box(x, y, z, fields, box, factor=2):
    """Crop the fields to `box` and resample them `factor` times finer (cubic): the iso-surfaces
    cut from the result follow the data smoothly instead of in cell-sized facets."""
    from scipy.ndimage import zoom
    sl = []
    for a_, lo, hi in ((x, box[0], box[1]), (y, box[2], box[3]), (z, box[4], box[5])):
        i0 = max(int(np.searchsorted(a_, lo)) - 2, 0)
        i1 = min(int(np.searchsorted(a_, hi)) + 2, len(a_))
        sl.append(slice(i0, i1))
    sl = tuple(sl)
    axes = [a_[s_] for a_, s_ in zip((x, y, z), sl)]
    if factor <= 1:
        return axes, {k: a[sl] for k, a in fields.items()}
    new_axes = [zoom(a_, factor, order=1) for a_ in axes]
    out = {}
    for k, a in fields.items():
        out[k] = zoom(a[sl].astype(np.float32), factor, order=1 if k == "solid" else 3, mode="nearest")
    return new_axes, out


def _patch_boxes(plevels):
    return [(np.array([a[0] for a in ax_]), np.array([a[-1] for a in ax_])) for ax_, _ in plevels]


def _mask_boxes(axes, arr, boxes, value):
    """Set `arr` to `value` inside each box (where a finer patch draws its own surfaces)."""
    for lo, hi in boxes:
        ii = [slice(int(np.searchsorted(a_, lo[d], "right")), int(np.searchsorted(a_, hi[d], "left")))
              for d, a_ in enumerate(axes)]
        arr[tuple(ii)] = value
    return arr


def _rgrid(x, y, z, **fields):
    g = pv.RectilinearGrid(x, y, z)
    for nm, a in fields.items():
        g.point_data[nm] = np.ascontiguousarray(np.asarray(a, np.float32).transpose(2, 1, 0)).reshape(-1)
    return g


def _fill_solid(a, solid):
    """Values inside the body replaced by the nearest fluid value (so a surface sample is the wall value)."""
    if not solid.any():
        return a
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(solid, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def _shock_sensor(rho, x, y, z, solid, wall_cells=0):
    """Density jump per cell, |grad rho| h / rho: ~0.1-0.4 inside a captured shock, small elsewhere.
    wall_cells: also zero it this many cells from the body (the stair-stepped immersed wall reads
    as a jump there)."""
    gx, gy, gz = np.gradient(rho, x, y, z)
    hx, hy, hz = (np.gradient(c) for c in (x, y, z))
    h = np.maximum.reduce(np.meshgrid(hx, hy, hz, indexing="ij"))
    s = np.sqrt(gx * gx + gy * gy + gz * gz) * h / np.maximum(rho, 1e-9)
    if wall_cells > 0 and solid.any():
        from scipy.ndimage import binary_dilation
        s[binary_dilation(solid, iterations=wall_cells)] = 0.0
    s[solid] = 0.0
    return s


def _big_pieces(surf, frac=0.04, keep=6):
    """The largest connected pieces of an iso-surface (each at least `frac` of the biggest)."""
    if surf.n_points == 0:
        return surf
    con = surf.connectivity("all")
    rid = np.asarray(con.point_data["RegionId"])
    counts = np.bincount(rid)
    order = np.argsort(counts)[::-1][:keep]
    good = [r for r in order if counts[r] >= frac * counts[order[0]] and counts[r] > 50]
    if not good:
        return pv.PolyData()
    return con.extract_points(np.isin(rid, good), adjacent_cells=False).extract_surface()


class _Actors(list):
    """(mesh, add_mesh kwargs) pairs, built once and re-added to the plotter every frame."""

    def append_mesh(self, mesh, tag=None, **kw):
        # smooth shading: point normals computed once here (VTK shades with them), instead of
        # PyVista recomputing them every time the mesh is re-added
        if kw.pop("smooth_shading", False) and isinstance(mesh, pv.PolyData) and mesh.n_points:
            mesh = mesh.compute_normals(cell_normals=False, split_vertices=False, auto_orient_normals=False)
        kw["render"] = False
        self.append((mesh, kw, tag))


def _vehicle_actors(body, fins, color="#c9ced6"):
    acts = _Actors()
    acts.append_mesh(body, color=color, ambient=0.22, diffuse=0.75, specular=0.5, specular_power=30,
                     smooth_shading=True)
    for f in fins:
        acts.append_mesh(f, color="#9aa2ad", ambient=0.25, diffuse=0.7, specular=0.3)
    return acts


def _pitch_plane_normal(vdir):
    """Normal of the plane holding the vehicle axis and the crossflow (the plane of the shock pattern)."""
    c = np.array([0.0, vdir[1], vdir[2]])
    if np.linalg.norm(c) < 1e-3 * max(np.linalg.norm(vdir), 1e-9):
        return np.array([0.0, 1.0, 0.0])
    n = np.cross([1.0, 0.0, 0.0], c / np.linalg.norm(c))
    return n / np.linalg.norm(n)


def _streak_poly(tr, mach_interp, fade=1.6, m_inf=None, dm=0.3):
    """Tracer paths as polylines with a per-point opacity that fades toward the tail (comet streaks)
    and, given the freestream Mach, toward undisturbed flow: streaks are bright where the flow has
    been slowed or accelerated (shock layers, the fins, the wake) and faint in the freestream."""
    poly = tr.polydata(mach_interp)
    if poly is None:
        return None
    n, t = tr.paths.shape[:2]
    a = np.tile(0.05 + 0.95 * (np.arange(t) / max(t - 1, 1)) ** fade, n)
    if m_inf is not None:
        dev = np.abs(np.asarray(poly.point_data["mach"]) - m_inf) / dm
        a = a * (0.18 + 0.82 * np.clip(dev, 0.0, 1.0))
    poly.point_data["alpha"] = a.astype(np.float32)
    return poly


class _OilFlow:
    """Surface oil-flow lines: the velocity sampled a short distance off the wall along the
    surface normal, projected onto the surface, and integrated ON the surface from a fixed set of
    seed points (the same seeds every frame, so the pattern evolves rather than flickers)."""

    def __init__(self, body, n_seeds=2200, offset=0.45, seed=3):
        # body: a coarse (~0.25 m) hull surface; integrating on the 0.06 m display mesh is ~10x slower
        b = body.triangulate().clean()
        self.surf = b.compute_normals(cell_normals=False, split_vertices=False, auto_orient_normals=True)
        self.pts = np.asarray(self.surf.points)
        self.nrm = np.asarray(self.surf.point_data["Normals"])
        self.offset = offset
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.surf.n_points, size=min(n_seeds, self.surf.n_points), replace=False)
        self.source = pv.PolyData(self.pts[idx])

    def lines(self, vel, v_ref):
        V = vel(self.pts + self.offset * self.nrm)
        vt = V - np.sum(V * self.nrm, 1, keepdims=True) * self.nrm
        sp = np.linalg.norm(vt, axis=1)
        m = self.surf.copy()
        m.point_data["vt"] = vt
        m.point_data["speed"] = sp / max(v_ref, 1e-9)
        m.set_active_vectors("vt")
        try:
            sl = m.streamlines_from_source(self.source, vectors="vt", surface_streamlines=True,
                                           integration_direction="both", initial_step_length=0.3,
                                           step_unit="l", max_step_length=0.5, max_steps=300, max_length=7.0,
                                           terminal_speed=1e-3 * max(v_ref, 1e-9), compute_vorticity=False)
        except Exception:                   # noqa: BLE001
            return None
        if sl.n_points == 0:
            return None
        if "Normals" in sl.point_data:      # lift off the surface so the lines are not z-fought
            sl.points = np.asarray(sl.points) + 0.04 * np.asarray(sl.point_data["Normals"])
        return sl


def render_flow(folder, out, width=1920, height=1080, fps=30, q=None, title=None, frames=360, mode="evolve",
                progress=None, show_vortices=True, camera="three-quarter", surface="cp", plane="schlieren",
                shocks=True, trail=14, still_frame=None, streaks=True, refine=None, start=0, oil=False,
                volume=False, tween=1, q_frac=0.97, shock_opacity=0.08):
    """The full 3-D model (body + grid fins) with the flow around it, LAVA-style:

      * tracer streaks through the hull boundary layer and the fins, coloured by Mach, with fading
        comet tails and a soft glow;
      * the hull and fins coloured by surface pressure (Cp) sampled from the flow (surface='cp'),
        or polished steel (surface='metal');
      * a numerical-schlieren (or Mach) plane through the axis in the pitch plane behind the
        vehicle, carrying the shock pattern;
      * translucent shock surfaces (density jump per cell) and vortex surfaces (Q-criterion);
      * a graded background, depth-peeled transparency and a slow camera move.

    mode 'evolve': the recorded snapshots (particles carried by the changing flow); 'orbit': the
    steady flow.vtk with a slow camera move. still_frame=k: write frame k only, as a PNG (out).
    q_frac: the vortex-surface Q level is this quantile of the positive Q on the base grid (lower:
    more and fatter vortex tubes). shock_opacity: opacity of the glass shock sheets.
    tween=N: N frames per snapshot interval, the flow fields blended linearly between snapshots
    (smoother motion when snapshots are far apart in time; N times the render time).
    volume=True: volume rendering of the density jump per cell (numerical schlieren in 3-D: the
    shocks and expansion fans as glowing smoke, the LAVA density-gradient look) in place of the
    glass shock sheets.
    oil=True: surface oil-flow lines on the hull (streamlines of the near-wall velocity
    integrated on the surface, as in a wind-tunnel oil-flow test: separation and attachment
    lines, the flow around the chines). streaks=False: no tracer streaks. refine: the shock and vortex
    surfaces are cut from the flow resampled this many times finer (cubic), and from every
    refinement patch at its own resolution, so they follow the data instead of cell facets."""
    meta = {}
    mp = os.path.join(folder, "loads.json")
    if os.path.exists(mp):
        with open(mp) as fh:
            meta = json.load(fh)
    body, fins = vehicle_meshes(meta)
    bb = body.bounds
    cond = meta.get("condition") or {}
    if mode == "evolve":
        sd = os.path.join(folder, "snapshots")
        mesh = dict(np.load(os.path.join(sd, "mesh.npz")))
        if "vx" not in mesh:
            raise SystemExit("needs 3-D snapshots: run with --snapshots N --snap-volume 1")
        files = sorted(glob.glob(os.path.join(sd, "snap_*.npz")))[start:]
        x, y, z = (mesh[k].astype(float) for k in ("vx", "vy", "vz"))
        solid = mesh["vol_solid"].astype(bool)
        p_inf = float(mesh["p_inf"])

        n_p = int(mesh.get("n_patches", 0))
        gam = float(mesh.get("gamma", 1.4))
        v_cond = (meta.get("condition") or {}).get("V")

        def frame_fields(i):
            s = np.load(files[i])
            u, v, w = (s[k].astype(np.float32).astype(float) for k in ("vol_u", "vol_v", "vol_w"))
            u[solid], v[solid], w[solid] = 0, 0, 0
            rho = s["vol_rho"].astype(np.float32).astype(float)
            p = _pressure(s["vol_dp"].astype(np.float32), rho, u, v, w, mesh, gam, v_cond)
            return u, v, w, s["mach_vol"].astype(np.float32).astype(float), rho, p, float(s["t"])

        def patch_levels(i):
            if not n_p:
                return []
            s = np.load(files[i])
            out = []
            for k in range(n_p):
                if f"p{k}_u" not in s:
                    continue
                g = lambda n: s[f"p{k}_{n}"].astype(np.float32).astype(float)
                uk, vk, wk, rk = g("u"), g("v"), g("w"), g("rho")
                out.append(_patch_level(*(mesh[f"p{k}_{a}"].astype(float) for a in "xyz"), uk, vk, wk, rk,
                                        _pressure(g("dp"), rk, uk, vk, wk, mesh, gam, v_cond),
                                        mesh[f"p{k}_solid"].astype(bool), gam))
            return out
        nfr = len(files)
    else:
        fd = load_steady(folder)[0]
        f, x, y, z = derived.grid_arrays(fd.base)
        solid = f["phi"] < 0 if "phi" in f else np.zeros_like(f["rho"], bool)
        u, v, w = (np.where(solid, 0.0, f[c]) for c in "uvw")
        rho, p = f["rho"].astype(float), f["p"].astype(float)
        a_snd = np.sqrt(1.4 * np.maximum(p, 1e-6) / np.maximum(rho, 1e-9))
        mach = f.get("mach", np.sqrt(u * u + v * v + w * w) / a_snd)
        p_inf = float(cond.get("p", np.median(p[~solid])))
        frame_fields = lambda i: (u, v, w, mach, rho, p, 0.0)
        steady_patches = []
        for gp in fd.patches:
            fp, px, py, pz = derived.grid_arrays(gp)
            if not all(k in fp for k in ("u", "v", "w", "rho", "p")):
                continue
            ps = fp["phi"] < 0 if "phi" in fp else np.zeros_like(fp["rho"], bool)
            steady_patches.append(_patch_level(px, py, pz, fp["u"], fp["v"], fp["w"], fp["rho"].astype(float),
                                               fp["p"].astype(float), ps))
        patch_levels = lambda i: steady_patches
        nfr = frames
    u0, v0, w0, m0, rho0, p0, _ = frame_fields(nfr - 1)
    if refine is None:                    # auto: resample coarse (strided) volumes to ~0.3 m
        h_rec = float(np.median(np.diff(x)))
        refine = 2 if h_rec > 0.45 else 1
    fluid = ~solid
    vmean = np.array([np.mean(a[fluid]) for a in (u0, v0, w0)])
    Vinf = float(np.linalg.norm(vmean))
    vdir = vmean / max(Vinf, 1e-9)
    rho_inf = float(cond.get("rho", np.median(rho0[fluid])))
    m_inf = float(cond.get("mach", np.median(m0[fluid])))
    q_inf = 0.5 * rho_inf * float(cond.get("V", Vinf)) ** 2
    # colour ranges from the flow near the vehicle (the far field would make everything one colour)
    X3 = np.meshgrid(x, y, z, indexing="ij")
    near = fluid & (np.hypot(X3[1], X3[2]) < 12.0) & (X3[0] > bb[0] - 5) & (X3[0] < bb[1] + 10)
    # streak colours: the spread of Mach in the layer the particles fly through (near freestream
    # everywhere else), so the slowed and accelerated regions stand out
    band = fluid & (np.hypot(X3[1], X3[2]) < 10.5) & (X3[0] > bb[0] - 2) & (X3[0] < bb[1] + 4)
    mrange = [float(np.percentile(m0[band], 4)), float(np.percentile(m0[band], 99))]
    from .vehicles.super_heavy import SuperHeavyParams
    SP = SuperHeavyParams()
    R_hull = SP.radius
    close = camera == "fins"
    if close:
        tgt, up_d = (SP.fin_x_center, 0.0, 0.0), 14.0
    else:
        tgt, up_d = (bb[0], 0.0, 0.0), 8.0
    L_v = bb[1] - bb[0]
    tr = Tracers((x, y, z), bb, vmean, n_per_frame=80 if close else 40, tail=trail,
                 r_in=R_hull + 0.25, r_out=R_hull + (5.5 if close else 4.5), target=tgt, upstream=up_d,
                 max_age=int((up_d + 26.0) / 1.2) if close else int((up_d + L_v + 12.0) / 1.2))
    dt_draw = 1.2 / max(Vinf, 1e-6)             # particles move ~1.2 m per frame on screen
    # one Q level and one shock level for the whole movie
    g_last = _rgrid(x, y, z, u=u0, v=v0, w=w0, rho=np.ones_like(u0), p=np.ones_like(u0))
    g_last.point_data["velocity"] = np.column_stack([g_last.point_data[c] for c in "uvw"])
    ql = None
    if show_vortices:
        derived.add_to_grid(g_last, ["Q"])
        ql = q if q is not None else auto_q(g_last, frac=q_frac)
    s_lvl = 0.12
    # framing region for the plane and the shock surfaces
    L = bb[1] - bb[0]
    c = np.array([(bb[0] + bb[1]) / 2, 0.0, 0.0])
    nrm = _pitch_plane_normal(vdir)
    box = [bb[0] - 0.22 * L, bb[1] + 0.35 * L, -0.42 * L, 0.42 * L, -0.42 * L, 0.42 * L]

    fill_idx = None
    if solid.any():
        from scipy.ndimage import distance_transform_edt
        fill_idx = tuple(distance_transform_edt(solid, return_distances=False, return_indices=True))

    def surface_cp(p_field, plevels=()):
        pf = p_field[fill_idx] if fill_idx is not None else p_field
        fg = _FinestGrid([((x, y, z), dict(pf=pf))] + [(ax_, dict(pf=f_["pf"])) for ax_, f_ in plevels])
        out_m = []
        for m in [body] + list(fins):
            mm = m.copy()
            mm.point_data["Cp"] = ((fg("pf", np.asarray(mm.points)) - p_inf) / q_inf).astype(np.float32)
            out_m.append(mm)
        return out_m
    if surface == "cp":
        # colour range from the hull itself: the stagnation pressure on the engine bells (Cp ~1.2
        # at Mach 2.8) set it before, and the whole hull (Cp -0.1..0.3) came out white
        hull = surface_cp(p0, patch_levels(nfr - 1))[0]
        cph = np.asarray(hull.point_data["Cp"])[np.asarray(hull.points)[:, 0] > SP.skirt_bottom_x + 1.0]
        cp_hi = float(max(abs(np.percentile(cph, 2)), abs(np.percentile(cph, 98)), 0.03))
        cp_range = [-cp_hi, cp_hi]

    oilf = _OilFlow(vehicle_meshes(meta, h=0.25, reference=False)[0]) if oil else None
    pl = setup_plotter(width, height)
    try:
        pl.set_background("#02040a", top="#121c30")
        pl.enable_depth_peeling(number_of_peels=10, occlusion_ratio=0.0)
    except Exception:                       # noqa: BLE001
        pass
    if still_frame is None:
        pl.open_movie(out, framerate=fps, quality=8)
    # warm up the tracers so the first frame is already full of streaks
    u, v, w, m, rho, p, _ = frame_fields(0)
    vel, im, isd = _interps(x, y, z, u, v, w, m, solid, patch_levels(0))
    for _ in range(int(((26.0 if close else L) + up_d) / 1.2) + trail + 5 if streaks else 0):
        tr.step(vel, isd, dt_draw)
    bar = dict(color="white", vertical=True, height=0.55, width=0.022, position_y=0.22, fmt="%.1f",
               title_font_size=14, label_font_size=12)
    def field_layers(u, v, w, m, rho, p, plev=()):
        acts = _Actors()
        # vehicle
        if surface == "cp":
            ms = surface_cp(p, plev)
            for k, mm in enumerate(ms):
                acts.append_mesh(mm, scalars="Cp", cmap="coolwarm", clim=cp_range, smooth_shading=(k == 0),
                            ambient=0.25, diffuse=0.7, specular=0.35, specular_power=25,
                            show_scalar_bar=(k == 0), scalar_bar_args=dict(title="Cp", position_x=0.035, **bar))
        else:
            acts.extend(_vehicle_actors(body, fins))
        # backdrop plane through the axis (pitch plane), cut away around the camera side
        sens = _shock_sensor(rho, x, y, z, solid, wall_cells=2)
        from scipy.ndimage import gaussian_filter
        g = _rgrid(x, y, z, mach=m, phi=np.where(solid, -1.0, 1.0), sens=sens,
                   sch=np.exp(-14.0 * gaussian_filter(sens, 0.8)))      # plane: one-cell smoothing
        if plane != "none":
            sl = g.slice(normal=tuple(nrm), origin=tuple(c)).clip_box(box, invert=False)
            if sl.n_points:
                sl = sl.threshold(0.0, scalars="phi")
            if sl.n_points:
                if plane == "schlieren":       # shadowgraph glow: shocks light on a dark plane
                    acts.append_mesh(sl, scalars="sch", cmap="bone_r", clim=[0.1, 1.0], opacity=0.85,
                                show_scalar_bar=False, ambient=0.6, diffuse=0.4, specular=0.0)
                else:
                    acts.append_mesh(sl, scalars="mach", cmap="turbo", clim=mrange, opacity=0.6,
                                show_scalar_bar=False, ambient=0.6, diffuse=0.4, specular=0.0)
        # shock and vortex surfaces: from the base flow resampled finer, plus every patch at its own
        # resolution (the base draws nothing inside a patch)
        boxes = _patch_boxes(plev)
        grids_ = []
        ax_r, f_r = _refine_box(x, y, z, dict(u=u, v=v, w=w, mach=m, rho=_fill_solid(rho, solid),
                                              solid=solid.astype(float)), box, refine)
        grids_.append((ax_r, f_r, True))
        for ax_p, f_p in plev:
            grids_.append((list(ax_p), dict(u=f_p["u"], v=f_p["v"], w=f_p["w"], mach=f_p["mach"], rho=f_p["rho"],
                                            solid=f_p["solid"]), False))
        sh_all, vx_all, vol_levels = [], [], []
        for ax_, f_, is_base in grids_:
            sol_ = f_["solid"] > 0.5
            if volume:
                sv = _shock_sensor(f_["rho"], *ax_, sol_, wall_cells=2 * (refine if is_base else 1))
                if is_base:
                    sv *= max(refine, 1)
                vol_levels.append((tuple(ax_), dict(sens=sv)))
            if shocks and not volume:
                sn = _shock_sensor(f_["rho"], *ax_, sol_, wall_cells=2 * (refine if is_base else 1))
                if is_base:
                    sn *= max(refine, 1)           # per cell of the recorded grid, not the resampled one
                    _mask_boxes(ax_, sn, boxes, 0.0)
                gs = _rgrid(*ax_, sens=sn)
                sh = gs.contour([s_lvl], scalars="sens")
                if sh.n_points:
                    sh_all.append(sh)
            if show_vortices and ql:
                gq = _rgrid(*ax_, u=f_["u"], v=f_["v"], w=f_["w"], mach=f_["mach"],
                            rho=np.ones_like(f_["u"]), p=np.ones_like(f_["u"]))
                gq.point_data["velocity"] = np.column_stack([gq.point_data[cc] for cc in "uvw"])
                derived.add_to_grid(gq, ["Q"])
                if is_base and boxes:
                    qa = np.asarray(gq.point_data["Q"]).reshape(tuple(len(a_) for a_ in ax_[::-1])).transpose(2, 1, 0).copy()
                    _mask_boxes(ax_, qa, boxes, -1.0)
                    gq.point_data["Q"] = np.ascontiguousarray(qa.transpose(2, 1, 0)).reshape(-1)
                iso = gq.contour([ql], scalars="Q")
                if iso.n_points:
                    vx_all.append(iso)
        if vol_levels:
            # uniform voxels over the framing box, each from the finest grid there
            hv = max(0.35, (box[1] - box[0]) / 260.0)            # ~3 M voxels: ray casting is CPU-bound
            dims = [int((box[2 * d + 1] - box[2 * d]) / hv) + 1 for d in range(3)]
            img = pv.ImageData(dimensions=dims, spacing=(hv, hv, hv), origin=(box[0], box[2], box[4]))
            fgv = _FinestGrid(vol_levels)
            sv = fgv("sens", np.asarray(img.points))
            img.point_data["sens"] = np.clip(sv, 0.0, 0.5).astype(np.float32)
            acts.append((img, dict(scalars="sens", cmap="bone", clim=[0.03, 0.35],
                                   opacity=[0.0, 0.0, 0.015, 0.05, 0.13, 0.26], shade=False,
                                   mapper="fixed_point",     # CPU ray casting: renders headless too
                                   show_scalar_bar=False, render=False), "volume"))
        def _cap(surf, n_max=1_500_000):
            # full-resolution snapshots with 4 cm patches can give surfaces of many millions of
            # triangles: thin them before smoothing / drawing (frame time and memory)
            surf = surf.triangulate()
            if surf.n_cells > n_max:
                surf = surf.decimate(1.0 - n_max / surf.n_cells)
            return surf

        if sh_all:
            sh = _cap(_big_pieces(pv.merge(sh_all).clip_box(box, invert=False), keep=12))
            if sh.n_points:
                acts.append_mesh(sh.smooth_taubin(n_iter=30, pass_band=0.08), tag="shock", color="#d8ecff",
                                 opacity=shock_opacity, smooth_shading=True, specular=0.6, specular_power=40,
                                 ambient=0.3)
        if vx_all:
            iso = pv.merge(vx_all)
            if iso.n_points:
                iso = _cap(iso)
                acts.append_mesh(iso.smooth_taubin(n_iter=25, pass_band=0.1), scalars="mach", cmap="turbo",
                                 clim=mrange, opacity=0.65, smooth_shading=True, specular=0.4,
                                 show_scalar_bar=not streaks,
                                 scalar_bar_args=dict(title="Mach", position_x=0.94, **bar))
        return acts

    layer_cache = {}
    frames_to_draw = range(nfr) if still_frame is None else [min(still_frame, nfr - 1)]
    if mode == "evolve" and tween > 1 and still_frame is None and nfr > 1:
        sched = [(i_, f_) for i_ in range(nfr - 1) for f_ in np.arange(tween) / tween] + [(nfr - 1, 0.0)]
    else:
        sched = [(i_, 0.0) for i_ in frames_to_draw]
    loaded = {}

    def fields_at(i_, f_):
        """Snapshot i_ blended a fraction f_ toward i_ + 1 (fields and patch levels)."""
        def get(j):
            if j not in loaded:
                if len(loaded) >= 3:
                    loaded.pop(min(loaded))
                loaded[j] = (frame_fields(j), patch_levels(j))
            return loaded[j]
        a_, la = get(i_)
        if f_ <= 0.0:
            return a_, la
        b_, lb = get(i_ + 1)
        mix = tuple((1 - f_) * x_ + f_ * y_ for x_, y_ in zip(a_, b_))
        lev = [(axa, {k_: (1 - f_) * fa[k_] + f_ * fb[k_] for k_ in fa}) for (axa, fa), (_, fb) in zip(la, lb)]
        return mix, lev

    last_i = -1
    for n_fr, (i, frac) in enumerate(sched):
        (u, v, w, m, rho, p, t), plev = fields_at(i, frac)
        s_pos = (i + frac) / max(nfr - 1, 1)
        if streaks:
            vel, im, isd = _interps(x, y, z, u, v, w, m, solid, plev)
            for _ in range(max(1, i - last_i) if still_frame is not None else 1):
                tr.step(vel, isd, dt_draw)
        last_i = i
        # camera: slow drift around a three-quarter view (or a close-up of the fins)
        a = np.radians(-35 + 30 * s_pos)
        ctr_f = np.array([SP.fin_x_center - 2.0, 0.0, 2.0])
        pos_f = ctr_f + 26.0 * np.array([-0.55 * np.cos(a), -np.cos(a) * 0.6 + np.sin(a) * 0.4, 0.45])
        ctr_w, pos_w = c, c + 1.35 * L * np.array([np.sin(a) * 0.5, -np.cos(a), 0.3])
        shock_fade = 0.4 if close else 1.0
        if close:
            ctr, pos = ctr_f, pos_f
        elif camera == "flyby":
            # wide three-quarter view, then a push in along the hull to the fins
            k = np.clip((s_pos - 0.15) / 0.7, 0.0, 1.0)
            k = k * k * (3 - 2 * k)
            shock_fade = 1.0 - 0.85 * k
            ctr = (1 - k) * ctr_w + k * ctr_f
            pos = (1 - k) * pos_w + k * pos_f
        else:
            ctr, pos = ctr_w, pos_w
        pl.clear_actors()
        key = (i, frac) if mode == "evolve" else 0
        if layer_cache.get("key") != key:
            layer_cache.clear()
            layer_cache.update(key=key, actors=field_layers(u, v, w, m, rho, p, plev))
        for mesh_, kw, tag in layer_cache["actors"]:
            if tag == "volume":
                pl.add_volume(mesh_, **kw)
                continue
            if tag == "shock":
                kw = dict(kw, opacity=kw["opacity"] * shock_fade)
            pl.add_mesh(mesh_, **kw)
        if oilf is not None:
            if layer_cache.get("oil_key") != key:
                vel_o = _interps(x, y, z, u, v, w, m, solid, plev)[0]
                layer_cache["oil"] = oilf.lines(vel_o, Vinf)
                layer_cache["oil_key"] = key
            ol = layer_cache.get("oil")
            if ol is not None:
                # dark pigment lines, as in a wind-tunnel oil-flow test: they read against the
                # surface colouring instead of hiding it (white lines washed out a near-white hull)
                pl.add_mesh(ol, color="#0b0f17", line_width=1.0, opacity=0.5, lighting=False,
                            show_scalar_bar=False, render=False)
        # streaks: soft wide glow under a bright fading core
        poly = _streak_poly(tr, im, m_inf=m_inf) if streaks else None
        if poly is not None:
            lw = 2.2 if close else 1.4
            pl.add_mesh(poly, scalars="mach", cmap="turbo", clim=mrange, line_width=lw * 3.2, opacity=0.08,
                        show_scalar_bar=False, lighting=False, render=False)
            pl.add_mesh(poly, scalars="mach", cmap="turbo", clim=mrange, line_width=lw, opacity="alpha",
                        lighting=False, show_scalar_bar=True, render=False,
                        scalar_bar_args=dict(title="Mach", position_x=0.94, **bar))
        txt = (title + "   " if title else "")
        if mode == "evolve":
            txt += f"t = {t * 1e3:.1f} ms"
        if txt:
            pl.add_text(txt, position="upper_left", font_size=11, color="#c8ccd4")
        pl.camera_position = [tuple(pos), tuple(ctr), (0, 0, 1)]
        if still_frame is not None:
            pl.screenshot(out)
        else:
            pl.write_frame()
        if progress:
            progress(n_fr + 1, len(sched))
    pl.close()
    return out


if __name__ == "__main__":
    main()


def steel_texture(length=72.3, ring=1.8, size=(1024, 2048), seed=3):
    """A stainless-steel skin for the films: brushed sheen, weld rings every `ring` metres and
    staggered vertical seams, darker toward the engines. Returns (pyvista Texture, length)."""
    rng = np.random.default_rng(seed)
    h, w = size                                     # rows along the body (v), columns around (u)
    v = np.linspace(0, 1, h)[:, None]
    img = np.ones((h, w)) * (0.86 - 0.08 * np.clip(0.15 - v, 0, 1) / 0.15)
    sheen = 0.035 * np.sin(np.arange(w) / 37.0) + 0.03 * np.sin(np.arange(w) / 11.3) + rng.normal(0, 0.012, w)
    img = img + sheen[None, :]
    rows = int(round(length / ring))
    for r in range(rows):
        y = int(r / rows * h)
        img[y:y + 2] -= 0.06
        img[y + 2:y + 3] += 0.03
        off = (r % 2) * w // 12
        for k in range(6):
            x = (off + k * w // 6) % w
            img[y:y + max(h // rows, 1), x:x + 2] -= 0.035
    img = np.clip(img, 0, 1)
    rgb = np.stack([img * 0.98, img * 0.97, img * 0.95], -1)       # a faintly warm stainless
    return pv.Texture((rgb * 255).astype(np.uint8)), length


def with_steel_uv(mesh, x0, length):
    """Cylindrical texture coordinates (around the axis, along x) on a booster-like mesh."""
    P = np.asarray(mesh.points)
    u = (np.arctan2(P[:, 2], P[:, 1]) + np.pi) / (2 * np.pi)
    v = np.clip((P[:, 0] - x0) / length, 0, 1)
    m = mesh.copy()
    m.active_texture_coordinates = np.stack([u, v], -1).astype(np.float32)
    return m
