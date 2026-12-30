"""Hot-staging film: the ship's Raptors lighting on the booster's hot stage.

Left, 3-D: the booster's forward dome, each protection plate (white rims), the V3 truss and the
ship's aft end with its six engines, coloured by the gas temperature (or pressure) next to the
surface; the plume volume-rendered by gas temperature (exhaust-corrected, rocketcfd.hotstage).
Camera 'cutaway' (default): the near half of the truss, the ship's skirt and the plume removed, so
the plumes are seen hitting the dome and the plates; 'outside': the whole stack, the plume
venting between the truss tubes; 'orbit': once round the outside.
Right: gas temperature and pressure on a plane through the axis (default x-y: through a sea-level
engine and an RVac), from the finest grid.

  python -m rocketcfd.cinematic results/hot_staging --mode hotstage
  python -m rocketcfd.cinematic results/hot_staging --mode hotstage --quantity pressure --camera outside
"""
import os
import glob
import numpy as np
import pyvista as pv

from . import hotstage as HS

C_BG = "#07080b"


def _snaps(folder):
    return sorted(glob.glob(os.path.join(folder, "snapshots", "snap_*.npz")))


def _gas_T(rho, dp, u, v, w, p_inf, th, Y=None):
    p = np.asarray(dp, np.float64) + p_inf
    rho = np.asarray(rho, np.float64)
    Tm = p / (np.maximum(rho, 1e-9) * HS.R_AIR)
    f = None if Y is None else np.clip(np.asarray(Y, np.float64), 0.0, 1.0)
    T = HS.exhaust_temperature(Tm, u.astype(np.float64) ** 2 + v.astype(np.float64) ** 2 + w.astype(np.float64) ** 2,
                               f=f, **th)
    return np.where(rho >= th["rho_min"], T, th["T_inf"]), p


class _Field:
    """Gas temperature in the volume, from the base snapshot volume and the recorded patches."""

    def __init__(self, mesh, th):
        self.mesh, self.th = mesh, th
        self.np_ = int(mesh.get("n_patches", 0))

    def levels(self, snap):
        from .cinematic import _fill_solid
        m, th = self.mesh, self.th
        p_inf = float(m["p_inf"])
        out = []
        if "vol_rho" in snap:
            T, p = _gas_T(snap["vol_rho"], snap["vol_dp"], snap["vol_u"], snap["vol_v"], snap["vol_w"], p_inf, th,
                          snap.get("vol_Y"))
            sol = m["vol_solid"]
            out.append(((m["vx"], m["vy"], m["vz"]), dict(T=_fill_solid(T, sol), p=_fill_solid(p, sol),
                        V=self._speed(snap["vol_rho"], snap["vol_u"], snap["vol_v"], snap["vol_w"], sol),
                        G=self._glow(T, snap["vol_rho"], snap.get("vol_Y"), sol),
                        Y=self._yfrac(snap["vol_rho"], snap.get("vol_Y"), sol),
                        **self._vel(snap, "vol", sol))))
        for k in range(self.np_):
            if f"p{k}_rho" not in snap:
                continue
            T, p = _gas_T(snap[f"p{k}_rho"], snap[f"p{k}_dp"], snap[f"p{k}_u"], snap[f"p{k}_v"], snap[f"p{k}_w"], p_inf, th,
                          snap.get(f"p{k}_Y"))
            sol = m[f"p{k}_solid"]
            out.append(((m[f"p{k}_x"], m[f"p{k}_y"], m[f"p{k}_z"]), dict(T=_fill_solid(T, sol), p=_fill_solid(p, sol),
                        V=self._speed(snap[f"p{k}_rho"], snap[f"p{k}_u"], snap[f"p{k}_v"], snap[f"p{k}_w"], sol),
                        G=self._glow(T, snap[f"p{k}_rho"], snap.get(f"p{k}_Y"), sol),
                        Y=self._yfrac(snap[f"p{k}_rho"], snap.get(f"p{k}_Y"), sol),
                        **self._vel(snap, f"p{k}", sol))))
        return out

    def _glow(self, T, rho, Y, solid):
        """Temperature of the gas that glows: exhaust (fraction >= 0.15 with the tracer; without it
        all gas) dense enough to matter; 200 K elsewhere."""
        T = np.asarray(T, np.float64)
        ok = ~solid & (np.asarray(rho, np.float64) >= self.th["rho_min"])
        if Y is not None:
            ok &= np.asarray(Y, np.float64) >= 0.15
        return np.where(ok, T, 200.0)

    def _vel(self, snap, pre, solid):
        sep = "_" if pre == "vol" else "_"
        return {c: np.where(solid, 0.0, np.asarray(snap[f"{pre}{sep}{c}"], np.float64)) for c in "uvw"}

    def _yfrac(self, rho, Y, solid):
        """Exhaust mass fraction (0 without the tracer), 0 in solid cells and in gas too thin to
        matter."""
        if Y is None:
            return np.zeros(np.shape(rho))
        return np.where(solid | (np.asarray(rho, np.float64) < self.th["rho_min"]), 0.0,
                        np.clip(np.asarray(Y, np.float64), 0.0, 1.0))

    def _speed(self, rho, u, v, w, solid):
        """Gas speed, zero in solid cells and in gas too thin to matter (rho < rho_min)."""
        V = np.sqrt(np.asarray(u, np.float64) ** 2 + np.asarray(v, np.float64) ** 2 + np.asarray(w, np.float64) ** 2)
        return np.where(solid | (np.asarray(rho, np.float64) < self.th["rho_min"]), 0.0, V)


def _plane(mesh, snap, th, xr, zr, h=0.03, plane="xy"):
    """Gas temperature and pressure on a plane through the axis (x-y: z = 0, through a sea-level
    engine and an RVac; x-z: y = 0) on a uniform image, finest grid wins."""
    from scipy.interpolate import RegularGridInterpolator as RGI
    xs = np.arange(xr[0], xr[1], h)
    zs = np.arange(zr[0], zr[1], h)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    P = np.column_stack([X.ravel(), Z.ravel()])
    T_img = np.full(X.size, np.nan)
    p_img = np.full(X.size, np.nan)
    r_img = np.full(X.size, np.nan)
    y_img = np.full(X.size, np.nan)
    sol_img = np.zeros(X.size, bool)
    p_inf = float(mesh["p_inf"])

    def put(a_, b_, rho, pp, V, solid, hcell, Y=None):
        pp = np.asarray(pp, np.float64)
        rho = np.asarray(rho, np.float64)
        V = np.asarray(V, np.float64)
        f = None if Y is None else np.clip(np.asarray(Y, np.float64), 0.0, 1.0)
        T = HS.exhaust_temperature(pp / (np.maximum(rho, 1e-9) * HS.R_AIR), V * V, f=f, **th)
        T = np.where(rho >= th["rho_min"], T, th["T_inf"])
        lo = np.array([a_[0], b_[0]]) - 0.51 * hcell
        hi = np.array([a_[-1], b_[-1]]) + 0.51 * hcell
        sel = np.all((P >= lo) & (P <= hi), axis=1)
        if not sel.any():
            return
        for arr, img in ((T, T_img), (pp, p_img), (rho, r_img)) + (((f, y_img),) if f is not None else ()):
            img[sel] = RGI((a_, b_), arr, bounds_error=False, fill_value=None)(P[sel])
        sol_img[sel] = RGI((a_, b_), solid.astype(float), method="nearest", bounds_error=False, fill_value=None)(P[sel]) > 0.5

    pn = plane
    if f"p_{pn}" in snap:
        put(mesh["x"], mesh["y" if pn == "xy" else "z"], snap[f"rho_{pn}"], snap[f"p_{pn}"], snap[f"V_{pn}"],
            mesh[f"solid_{pn}"], 0.0, snap.get(f"Y_{pn}"))
    n = int(mesh.get("n_plane_patches", 0))
    order = []
    for k in range(n):
        if f"pp{k}_{pn}_p" in snap:
            a_ = mesh[f"pp{k}_{pn}_a"]
            order.append((-float(np.min(np.diff(a_))) if len(a_) > 1 else 0.0, k))
    for _, k in sorted(order):                                  # coarse first, finest last
        a_, b_ = mesh[f"pp{k}_{pn}_a"], mesh[f"pp{k}_{pn}_b"]
        put(a_, b_, snap[f"pp{k}_{pn}_rho"], snap[f"pp{k}_{pn}_p"], snap[f"pp{k}_{pn}_V"], mesh[f"pp{k}_{pn}_solid"],
            float(np.min(np.diff(a_))), snap.get(f"pp{k}_{pn}_Y"))
    sh = X.shape
    return xs, zs, T_img.reshape(sh), p_img.reshape(sh), sol_img.reshape(sh), r_img.reshape(sh), y_img.reshape(sh)


def _schlieren(rho, solid, h):
    """Numerical schlieren of a plane: |grad rho| / rho, log-scaled to 0..1 (white = steep)."""
    r = np.where(solid | ~np.isfinite(rho), np.nan, rho)
    fill = np.where(np.isfinite(r), r, np.nanmedian(r) if np.isfinite(r).any() else 1.0)
    gx, gy = np.gradient(fill, h)
    g = np.hypot(gx, gy) / np.maximum(fill, 1e-12)
    g = np.log10(np.maximum(g, 1e-3))
    lo, hi = np.nanpercentile(g, 40), np.nanpercentile(g, 99.7)
    return np.where(np.isfinite(r), np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1), np.nan)


def glow_cmap():
    """Emission colours for a methalox plume by gas temperature: transparent violet where it is
    cool, blue through lavender to a white core (CH / OH / H2O band glow of a soot-free methane
    flame, not a black body). An artistic map tied to the computed temperature, not radiative transfer."""
    import matplotlib.colors as mc
    return mc.LinearSegmentedColormap.from_list("methalox_glow", [
        (0.0, "#14062e"), (0.25, "#3a1f8f"), (0.5, "#4f63e8"), (0.72, "#8fb0ff"), (0.88, "#d9e4ff"), (1.0, "#ffffff")])


def bloom(img, strength=0.9, threshold=0.5):
    """Photographic bloom: blur the bright parts of an RGB uint8 image at two radii and add them
    back, so the plume core glows past its edge."""
    from scipy.ndimage import gaussian_filter
    f = img[..., :3].astype(np.float32) / 255.0
    lum = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    bright = f * np.clip((lum - threshold) / (1 - threshold), 0, 1)[..., None]
    w = img.shape[1]
    glow = 0.6 * np.stack([gaussian_filter(bright[..., c], 0.006 * w) for c in range(3)], -1) + \
        0.4 * np.stack([gaussian_filter(bright[..., c], 0.02 * w) for c in range(3)], -1)
    out = 1 - (1 - f) * (1 - np.clip(strength * glow, 0, 1))          # screen blend
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def _static_meshes(S, PB, cache=None, h=0.12, ship_whole=False):
    """The rest of the stack in plain steel, from the geometry: the booster from 30 m below the
    hot stage (chines, raceway) and the ship above its aft section (flaps, hinge fairings,
    aerocovers, nose). Built once (~1 min) and cached next to the snapshots."""
    import dataclasses
    from skimage.measure import marching_cubes
    from .vehicles.starship import starship_sdf
    from .vehicles.super_heavy import super_heavy_sdf
    key = f"stack_{S.sep_gap:.2f}_{S.sl_cant:.1f}_{S.vac_cant:.1f}_{h:.3f}_{S.flap_sweep}_cad{S.cad}_v3"
    from . import refcad
    rb = refcad.booster_mesh(verbose=False)
    rs = refcad.starship_mesh(S.x_ship_aft, tuple(S.flap_deflection), verbose=False)
    if rb is not None and rs is not None:
        # the detailed reference models, cut where the CFD's wall data takes over (the hot stage
        # and the ship's aft section are drawn from the run's own surfaces)
        out = [rb.clip("x", origin=(PB.tank_top_x + 0.02, 0, 0), invert=True),
               rs if ship_whole else rs.clip("x", origin=(S.x_ship_aft + S.skirt_height + 0.5, 0, 0), invert=False)]
        return out
    if cache and os.path.exists(cache):
        with np.load(cache) as d:
            if str(d.get("key", "")) == key:
                return [pv.PolyData(d[f"v{i}"], d[f"f{i}"]) for i in range(int(d["n"]))]
    xa = S.x_ship_aft
    PBn = dataclasses.replace(PB, fin_model="none") if dataclasses.is_dataclass(PB) else PB
    pieces = [
        (lambda X, Y, Z: np.maximum(super_heavy_sdf(X, Y, Z, PBn), X - (PB.tank_top_x + 0.02)),
         (PB.tank_top_x - 30.0, -10.0, -10.0), (PB.tank_top_x + 0.2, 10.0, 10.0)),
        (lambda X, Y, Z: np.maximum(starship_sdf(X, Y, Z, S), (xa + S.skirt_height + 0.5) - X),
         (xa + S.skirt_height + 0.3, -10.0, -10.0), (S.x_nose + 0.5, 10.0, 10.0)),
    ]
    out = []
    for sdf, lo, hi in pieces:
        ax = [np.arange(lo[d], hi[d] + h, h) for d in range(3)]
        F = np.empty([len(a_) for a_ in ax], np.float32)
        Yg, Zg = np.meshgrid(ax[1], ax[2], indexing="ij")
        for i, x in enumerate(ax[0]):                   # slab by slab (memory)
            F[i] = sdf(np.full_like(Yg, x), Yg, Zg)
        v, f, _, _ = marching_cubes(F, 0.0, spacing=(h, h, h))
        m = pv.PolyData(v + np.asarray(lo), np.column_stack([np.full(len(f), 3), f]).ravel())
        out.append(m.smooth_taubin(n_iter=15))
    if cache:
        np.savez_compressed(cache, key=key, n=len(out),
                            **{f"v{i}": np.asarray(m.points, np.float32) for i, m in enumerate(out)},
                            **{f"f{i}": np.asarray(m.faces) for i, m in enumerate(out)})
    return out


def _skin(mesh, ship=False, R=4.5):
    """Per-vertex colours for the stack: brushed stainless with faint weld rings every 1.8 m; on the
    ship the heat shield (the belly half, -y) and the flaps in black tiles."""
    P = np.asarray(mesh.points)
    x = P[:, 0]
    weld = np.exp(-((np.mod(x, 1.8) - 0.9) / 0.04) ** 2)            # a thin darker ring per course
    sheen = 0.03 * np.sin(np.arctan2(P[:, 2], P[:, 1]) * 9.0)
    base = 0.74 + sheen - 0.07 * weld
    rgb = np.stack([base * 0.98, base * 0.97, base * 0.95], -1)
    if ship:
        r = np.hypot(P[:, 1], P[:, 2])
        tiles = (P[:, 1] < -0.15) | (r > R + 0.25)                    # belly half and the flaps
        rgb[tiles] = np.array([0.12, 0.12, 0.13]) + 0.02 * np.sin(x[tiles] * 20)[:, None]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _plate_rims(S, PB):
    """The protection plates' edges as thin white tubes on the dome (they read as separate plates)."""
    from .vehicles.starship import dome_plate_outlines
    rims = []
    for cs in dome_plate_outlines(S, h=0.02).values():
        for c in cs:
            c = c[:: max(1, len(c) // 300)]
            y, z = c[:, 0], c[:, 1]
            rho = np.hypot(y, z) / S.radius
            x = PB.tank_top_x + PB.dome_rise * np.sqrt(np.clip(1 - rho ** 2, 0, 1)) + S.plate_standoff + 0.01
            pts = np.column_stack([x, y, z])
            line = pv.lines_from_points(np.vstack([pts, pts[:1]]))
            rims.append(line.tube(radius=0.03))
    return rims


def render_hotstage(folder, out, quantity="temperature", camera="cutaway", width=1920, height=1080, fps=30,
                    tween=3, start=0, still_frame=None, title=None, progress=None, volume=True, plane="xy",
                    panels="temperature-pressure", histories=True, ghost=True, diagnose=False, plume="speed",
                    frame_range=None):
    """panels: 'temperature-pressure' (the side panels) or 'schlieren' (density-gradient
    schlieren over gas temperature). histories: a small plot of the plates' pressure and gas
    temperature against time, with a cursor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .vehicles.starship import StarshipParams
    from .vehicles.super_heavy import v3_params
    from .cinematic import _FinestGrid
    files = _snaps(folder)[start:]
    if not files:
        raise SystemExit(f"no snapshots in {folder}/snapshots (run cases/hot_staging.py with --snapshots)")
    mesh = dict(np.load(os.path.join(folder, "snapshots", "mesh.npz")))
    hm = HS.load_mesh(os.path.join(folder, "snapshots")) if os.path.exists(
        os.path.join(folder, "snapshots", "hotstage_mesh.npz")) else HS.load_mesh(folder)
    th = {k: float(hm[k]) for k in ("h0_inf", "h0_jet", "cp_exh", "dh_exh", "rho_min", "T_inf")}
    th.update({k: float(hm[k]) for k in ("two", "R_exh") if k in hm})
    import json
    meta = {}
    if os.path.exists(os.path.join(folder, "loads.json")):
        with open(os.path.join(folder, "loads.json")) as fh:
            meta = json.load(fh)
    ring = meta.get("grid", {}).get("ring", "v3")
    geo = meta.get("geometry", {})
    S = StarshipParams(ring_style="v3_truss" if ring == "v3" else "vented", sl_cant=float(geo.get("sl_cant", 0.0)),
                       vac_cant=float(geo.get("vac_cant", 0.0)), sep_gap=float(geo.get("gap", 0.0)),
                       flap_sweep=str(geo.get("flap_sweep", "trailing")))      # (runs before the fix: mirrored)
    PB = v3_params(fin_model=str(meta.get("geometry", {}).get("fins", "none")))
    field = _Field(mesh, th)

    # surfaces (fixed): one PolyData per part
    parts = []
    for name, sl, f in HS.part_slices(hm):
        v = hm["v"][sl]
        if len(f) == 0:
            continue
        pd = pv.PolyData(v.astype(np.float64), np.column_stack([np.full(len(f), 3), f]).ravel())
        parts.append((name, sl, pd))
    rims = _plate_rims(S, PB) if ring == "v3" else []
    # outside views with the reference models: the ship whole, its own aft skirt sitting on the hot
    # stage (the CFD's plain skirt surface would read as a separate band between the stages); the
    # cutaway keeps the CFD's aft section, whose inside it shows
    from . import refcad
    ship_whole = camera != "cutaway" and refcad.booster_mesh(verbose=False) is not None \
        and refcad.starship_mesh(verbose=False) is not None
    if ship_whole:
        parts = [(n, sl, pd) for n, sl, pd in parts if n != "ship aft"]
    statics = _static_meshes(S, PB, cache=os.path.join(folder, "snapshots", "stack_meshes.npz"), ship_whole=ship_whole)
    for i_, m_ in enumerate(statics):
        m_.point_data["rgb"] = _skin(m_, ship=(i_ == 1), R=S.radius)
    if camera == "closeup":
        # the reference ship skin hides the recessed bells; draw each bell on the solver exit
        from .vehicles.starship import engine_frames
        from .lava_render import _bell_mesh
        bells = []
        for e in engine_frames(S):
            verts, faces = _bell_mesh(e["exit"], e["dir"], e["exit_r"], e["top_r"], e["length"])
            bells.append(pv.PolyData(verts, np.column_stack([np.full(len(faces), 3), faces]).ravel()))
        if bells:
            bell = bells[0].merge(bells[1:]) if len(bells) > 1 else bells[0]
            bell.point_data["rgb"] = np.tile(np.array([[210, 214, 220]], np.uint8), (bell.n_points, 1))
            statics.append(bell)
    cut = camera == "cutaway"
    ghosts = []
    if cut and not ghost:
        def keep_far(pd):
            return pd.clip(normal=(0, 1, 0), origin=(0, 0.0, 0), invert=False) if pd.n_points else pd
        parts = [(n, sl, keep_far(pd) if n in ("truss", "ship aft") else pd) for n, sl, pd in parts]
        statics = [keep_far(s_) for s_ in statics]
    elif cut:                                   # remove the near half (y < 0, camera side)
        def keep_far(pd):
            return pd.clip(normal=(0, 1, 0), origin=(0, 0.0, 0), invert=False) if pd.n_points else pd   # keeps y > 0

        def near(pd):
            return pd.clip(normal=(0, -1, 0), origin=(0, 0.0, 0), invert=False) if pd.n_points else pd  # keeps y < 0
        # the removed near half stays as a faint ghost: the ship's aft skirt round the engines, the truss
        ghosts = [near(pd) for n, sl, pd in parts if n in ("truss", "ship aft")] + [near(s_) for s_ in statics]
        parts = [(n, sl, keep_far(pd) if n in ("truss", "ship aft") else pd) for n, sl, pd in parts]
        statics = [keep_far(s_) for s_ in statics]
    # the grid fins as the real CAD lattice (the flow saw them solid; the colours come from the
    # nearest sampled points of that solid shape)
    fin_dx = 0.0
    if any(n == "grid fins" for n, _sl, _pd in parts) and getattr(PB, "fin_model", "none") != "none":
        try:
            from . import refcad
            fbase = refcad.grid_fin_local() if refcad.booster_mesh(verbose=False) is not None else None
            if fbase is not None:
                # with the reference booster: its own grid fins, in its sockets (the CFD's fins sat
                # fin_dx lower; their wall colours are looked up there)
                from .viewer import fin_meshes
                xs_ = refcad.booster_fin_x()
                cad = fin_meshes({"fins": {"model": "parametric", "deflection": list(PB.fin_deflection_deg)}},
                                 base=fbase, x_center=xs_)
                fin_dx = xs_ - PB.fin_x_center
            else:
                from .vehicles.super_heavy import grid_fin_cad_meshes
                cad = []
                for pts, tri in grid_fin_cad_meshes(PB):
                    cad.append(pv.PolyData(pts, np.column_stack([np.full(len(tri), 3), tri]).ravel()).clean())
            cadm = cad[0].merge(cad[1:]) if len(cad) > 1 else cad[0]
            if cut:
                cadm = cadm.clip(normal=(0, 1, 0), origin=(0, 0.0, 0), invert=False)
            parts = [(n, sl, cadm if n == "grid fins" else pd) for n, sl, pd in parts]
        except Exception as e:                            # noqa: BLE001
            print("film: grid-fin CAD not drawn:", e)
    # per-part vertex map after clipping (clip keeps 'vtkOriginalPointIds' only when asked: map by nearest)
    from scipy.spatial import cKDTree
    maps = []
    for name, sl, pd in parts:
        src = hm["v"][sl]
        q_ = np.asarray(pd.points, float)
        if name == "grid fins" and fin_dx:
            q_ = q_ - np.array([fin_dx, 0.0, 0.0])
        maps.append(cKDTree(src).query(q_)[1])

    if quantity == "temperature":
        qkey, cmap, clim, unit, log = "hs_T", "inferno", [300.0, float(hm.get("T_c", 3600.0))], "K", False
        qlab = "Gas temperature at the wall"
    else:
        qkey, cmap, clim, unit, log = "hs_p", "viridis", [1.0, 2000.0], "kPa", True
        qlab = "Pressure at the wall"

    # framing
    xc = 0.5 * (PB.tank_top_x + S.x_ship_aft + 1.0)
    focus = np.array([xc, 0.0, 0.0])
    box = (PB.tank_top_x - 1.5, S.x_ship_aft + S.skirt_height + 1.0, -6.5, 6.5, -6.5, 6.5)
    stack = camera == "stack"                   # the whole stack, full width, no side panels
    closeup = camera == "closeup"               # the gap, the ring vents, and the six bells
    if stack:
        panels = "none"
        box = (PB.tank_top_x - 9.0, S.x_ship_aft + S.skirt_height + 12.0, -11.0, 11.0, -11.0, 11.0)
    elif closeup:
        panels = "none"
        # ship engines sit 0.1-0.3 m inside the aft skirt; frame from below the dome through the bells
        focus = np.array([0.5 * (PB.tank_top_x + S.x_ship_aft + 0.4), 0.0, 0.0])
        box = (PB.tank_top_x - 4.0, S.x_ship_aft + 2.2, -6.0, 6.0, -6.0, 6.0)
    W3 = width if panels == "none" else int(width * 2 / 3)
    WP = width - W3

    def cam(sfrac):
        if camera == "orbit":
            a = np.radians(-100 + 200 * sfrac)
            pos = focus + np.array([3.5, 24 * np.sin(a), 24 * np.cos(a) * 0.55 + 6])
        elif stack:
            # a slow drift round the stack, far enough to see both stages
            a = np.radians(70 - 40 * sfrac)            # from the lee side: the ship's steel faces us
            pos = focus + np.array([8.0, 62 * np.sin(a), 62 * np.cos(a) * 0.45 + 16])
        elif closeup:
            pos = focus + np.array([4.5, -16.0, 6.0])
        elif cut:
            pos = focus + np.array([9.0, -25.0, 9.0])
        else:
            pos = focus + np.array([6.0, -30.0, 11.0])
        return [tuple(pos), tuple(focus), (1, 0, 0)]

    pl = pv.Plotter(off_screen=True, window_size=(W3, height))
    pl.set_background(C_BG)
    # depth peeling: see-through surfaces (the ghosted near half) sorted correctly against the
    # coloured ones and the plume volume on GPU OpenGL (without it some drivers drew the ghosts
    # opaque and hid the colours and the plume)
    try:
        pl.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)
    except Exception:                                     # noqa: BLE001
        pass
    try:
        pl.enable_anti_aliasing("fxaa")
    except Exception:                                     # noqa: BLE001
        pass
    pl.remove_all_lights()
    pl.add_light(pv.Light(position=(focus[0] + 30, -30, 30), focal_point=tuple(focus), intensity=0.85))
    pl.add_light(pv.Light(position=(focus[0] - 20, 30, -10), focal_point=tuple(focus), intensity=0.35, color="#bcd4ff"))
    pl.add_light(pv.Light(light_type="headlight", intensity=0.25))

    # time axis: snapshots with tweening
    snaps_cache = {}

    def snap(i):
        if i not in snaps_cache:
            if len(snaps_cache) > 3:
                snaps_cache.pop(min(snaps_cache))
            snaps_cache[i] = dict(np.load(files[i]))
        return snaps_cache[i]

    def blend(a_, b_, f_):
        return a_ if f_ == 0 else (1 - f_) * a_.astype(np.float32) + f_ * b_.astype(np.float32)

    n = len(files)
    frames = [(i, k / tween) for i in range(n - 1) for k in range(tween)] + [(n - 1, 0.0)]
    n_all, f0 = len(frames), 0
    if still_frame is not None:
        frames = [frames[min(still_frame, len(frames) - 1)]]
    elif frame_range is not None:
        # one worker's share of a parallel render (hotstage_frame_count, cinematic --workers)
        f0 = max(0, int(frame_range[0]))
        frames = frames[f0:int(frame_range[1])]
    t_ign = float(meta.get("jets", {}).get("ignition", 0.02))
    t_vac = meta.get("jets", {}).get("vac_delay")             # None: a run before staggered starts

    writer = None
    if still_frame is None:
        import imageio.v2 as imageio
        writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=None, bitrate=None,
                                    ffmpeg_params=["-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p"])
    xs_r, zs_r = (PB.tank_top_x - 2.0, S.x_ship_aft + S.skirt_height + 2.5), (-7.0, 7.0)
    hist = []
    if histories:
        try:
            hist = HS.from_snapshots(folder)[0]
        except Exception:                                   # noqa: BLE001
            hist = []
    ht = np.array([r["t"] for r in hist]) * 1e3
    hp = np.array([r.get("plates", {}).get("p_max", np.nan) for r in hist]) / 1e3
    hT = np.array([r.get("plates", {}).get("T_max", np.nan) for r in hist])
    peak = None
    for fi, (i, fr) in enumerate(frames):
        A = snap(i)
        B = snap(min(i + 1, n - 1)) if fr else A
        t = (1 - fr) * float(A["t"]) + fr * float(B["t"])
        qv = blend(A[qkey], B[qkey], fr).astype(np.float64)
        Tv = blend(A["hs_T"], B["hs_T"], fr).astype(np.float64)
        pv_ = blend(A["hs_p"], B["hs_p"], fr).astype(np.float64)
        if quantity != "temperature":
            qv = qv / 1e3
        pl.clear_actors()
        if diagnose and fi == 0:
            import vtk
            print(f"diagnose: pyvista {pv.__version__}, VTK {vtk.vtkVersion.GetVTKVersion()}; snapshot t = "
                  f"{float(A['t']) * 1e3:.2f} ms; wall values {qkey}: {qv.size} vertices, "
                  f"{int(np.isfinite(qv).sum())} with data")
        for (name, sl, pd), mp in zip(parts, maps):
            vals = qv[sl][mp]
            if diagnose and fi == 0:
                fin = np.isfinite(vals)
                print(f"diagnose:   {name:14s} {pd.n_points:7d} points drawn, {int(fin.sum()):7d} with data"
                      + (f", {np.nanmin(vals):.0f}..{np.nanmax(vals):.0f}" if fin.any() else ""))
            # no hot gas next to the wall (thin gas, or outside the plume): plain steel
            pd.point_data["q"] = np.where(np.isfinite(vals), np.maximum(vals, clim[0]), np.nan)
            pl.add_mesh(pd, scalars="q", cmap=cmap, clim=clim, log_scale=log, smooth_shading=True,
                        nan_color="#7d838b", specular=0.35 if "plate" in name else 0.2, specular_power=25,
                        show_scalar_bar=False, render=False)
        for r_ in rims:
            pl.add_mesh(r_, color="#f2f2f2", smooth_shading=True, render=False)
        for s_ in statics:
            if "rgb" in s_.point_data:
                pl.add_mesh(s_, scalars="rgb", rgb=True, specular=0.4, specular_power=30, smooth_shading=True,
                            render=False)
            else:
                pl.add_mesh(s_, color="#8e949c", specular=0.4, specular_power=30, smooth_shading=True, render=False)
        for g_ in ghosts:
            pl.add_mesh(g_, color="#c8ced6", opacity=0.13, smooth_shading=True, render=False)
        if volume:
            levs_a = field.levels(A)
            levs = levs_a if not fr else [((ax_), {k: blend(fa[k], fb[k], fr) for k in fa})
                                          for (ax_, fa), (_, fb) in zip(levs_a, field.levels(B))]
            if levs:
                hv = 0.16 if stack else (0.07 if plume in ("lava", "glow") else (0.12 if plume == "air" else 0.09))
                dims = [int((box[2 * d + 1] - box[2 * d]) / hv) + 1 for d in range(3)]
                if cut:
                    dims[1] = int((box[3] - 0.0) / hv) + 1
                img = pv.ImageData(dimensions=dims, spacing=(hv, hv, hv),
                                   origin=(box[0], 0.0 if cut else box[2], box[4]))
                if plume == "speed":
                    # the jets themselves: ~3300-3600 m/s from each nozzle exit to the dome; the
                    # gas that stopped on the dome and rebounds into the aft cavity is slow (and
                    # hottest, which a temperature volume shows instead), the freestream 1.4 km/s
                    Vg = _FinestGrid(levs)("V", np.asarray(img.points))
                    img.point_data["V"] = np.clip(np.nan_to_num(Vg, nan=0.0), 0, 4000).astype(np.float32)
                    sc_, cm_, cl_ = "V", "Blues_r", [1500.0, 3800.0]
                    op_ = [0.0, 0.0, 0.02, 0.08, 0.18, 0.3]
                elif plume == "air":
                    # the air and the exhaust: freestream streamlines coming down past the ship
                    # (ascent: the air flows toward -x), bending round the stack and pushed aside
                    # by the plume where it leaves between the truss tubes, brighter where turned
                    # or slowed; under them the exhaust mass fraction in LAVA's colours
                    from scipy.ndimage import gaussian_filter
                    fg = _FinestGrid(levs)
                    P_ = np.asarray(img.points)
                    Yg = gaussian_filter(np.clip(np.nan_to_num(fg("Y", P_), nan=0.0), 0, 1).reshape(dims[::-1]), 0.8).ravel()
                    img.point_data["Y"] = Yg.astype(np.float32)
                    img.point_data["V"] = np.stack([np.nan_to_num(fg(c, P_)) for c in "uvw"], -1).astype(np.float32)
                    sc_, cm_, cl_ = "Y", "plasma", [0.02, 1.0]
                    op_ = [0.0, 0.012, 0.03, 0.06, 0.1, 0.16]
                    Vinf = float(np.linalg.norm([th.get("V_inf", 0.0)])) or 1400.0
                    if not hasattr(render_hotstage, "_air") or render_hotstage._air[0] != box:
                        rng = np.random.default_rng(9)
                        n_ = 1100
                        sd = np.empty((n_, 3))
                        sd[:, 0] = box[1] - 0.05
                        sd[:, 1] = rng.uniform(0.0 if cut else box[2], box[3], n_)
                        sd[:, 2] = rng.uniform(box[4], box[5], n_)
                        render_hotstage._air = (box, sd, rng.uniform(0, 1, n_))
                    _, sd, ph0 = render_hotstage._air
                    sl = img.streamlines_from_source(pv.PolyData(sd), vectors="V", integration_direction="forward",
                                                     max_steps=3000, initial_step_length=0.5, step_unit="cl",
                                                     terminal_speed=30.0, max_length=80.0)
                    if sl.n_points:
                        Vp = np.asarray(sl.point_data["V"])
                        sp = np.linalg.norm(Vp, axis=1)
                        vref = float(np.percentile(sp, 90)) or 1.0
                        dirdev = np.linalg.norm(Vp / np.maximum(sp[:, None], 1e-9) - np.array([-1.0, 0, 0]), axis=1)
                        dev = np.clip(1.6 * dirdev + 1.2 * np.clip(1 - sp / vref, 0, 1), 0, 1)
                        s_ = np.asarray(sl.point_data["IntegrationTime"]) * vref
                        lid = np.zeros(sl.n_points, int)
                        arr = np.asarray(sl.lines)
                        pos_, c_ = 0, 0
                        while pos_ < len(arr):
                            nn = arr[pos_]
                            lid[arr[pos_ + 1:pos_ + 1 + nn]] = c_
                            pos_ += nn + 1
                            c_ += 1
                        u_ = np.mod(s_ / 2.5 - 4.0 * t * 1e3 + ph0[lid % len(ph0)], 1.0)
                        dash = 0.25 + 0.75 * np.clip(1.0 - np.abs(u_ - 0.5) * 3.0, 0, 1)
                        col = np.array([0.6, 0.75, 1.0])[None] * (1 - dev[:, None]) + dev[:, None]
                        alpha = dash * (0.16 + 0.8 * dev)
                        sl.point_data["rgba"] = (np.clip(np.concatenate([col, alpha[:, None]], 1), 0, 1) * 255).astype(np.uint8)
                        pl.add_mesh(sl, scalars="rgba", rgba=True, line_width=1.4, render=False)
                elif plume == "lava":
                    # NASA LAVA's plume look: the exhaust mass fraction (smooth by nature: it
                    # mixes, it does not jump like temperature) from purple to yellow, softened,
                    # with the 90 % exhaust / air interface as a translucent surface
                    from scipy.ndimage import gaussian_filter
                    Yg = _FinestGrid(levs)("Y", np.asarray(img.points))
                    Yg = gaussian_filter(np.clip(np.nan_to_num(Yg, nan=0.0), 0, 1).reshape(dims[::-1]), 0.8).ravel()
                    img.point_data["Y"] = Yg.astype(np.float32)
                    sc_, cm_, cl_ = "Y", "plasma", [0.02, 1.0]
                    op_ = [0.0, 0.015, 0.04, 0.08, 0.14, 0.22]
                    try:
                        iso = img.contour([0.9], scalars="Y")
                        if iso.n_points:
                            pl.add_mesh(iso.smooth(n_iter=20), color="#ffe14d", opacity=0.22, smooth_shading=True,
                                        specular=0.3, render=False)
                    except Exception:                             # noqa: BLE001
                        pass
                elif plume == "streams":
                    # the exhaust's paths: streamlines from the six nozzle exits through this
                    # instant's flow, as dashes running along them, coloured by speed (the
                    # flame-trench streamlines of NASA LAVA's pad simulations)
                    fg = _FinestGrid(levs)
                    P_ = np.asarray(img.points)
                    img.point_data["V"] = np.stack([np.nan_to_num(fg(c, P_)) for c in "uvw"], -1).astype(np.float32)
                    if not hasattr(render_hotstage, "_seeds") or render_hotstage._seeds[0] is not S:
                        from .vehicles.starship import engine_frames
                        rng = np.random.default_rng(5)
                        pts = []
                        for e in engine_frames(S):
                            ex, d = np.array(e["exit"]), np.array(e["dir"])
                            a1 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [0.0, 1.0, 0.0])
                            a1 /= np.linalg.norm(a1)
                            a2 = np.cross(d, a1)
                            r_ = 0.85 * e["exit_r"] * np.sqrt(rng.uniform(0, 1, 70))
                            th_ = rng.uniform(0, 2 * np.pi, 70)
                            pts.append(ex + 0.3 * d + r_[:, None] * (np.cos(th_)[:, None] * a1 + np.sin(th_)[:, None] * a2))
                        render_hotstage._seeds = (S, np.concatenate(pts), rng.uniform(0, 1, 70 * len(pts)))
                    _, seeds_, ph0 = render_hotstage._seeds
                    sl = img.streamlines_from_source(pv.PolyData(seeds_), vectors="V", integration_direction="forward",
                                                     max_steps=3000, initial_step_length=0.5, step_unit="cl",
                                                     terminal_speed=50.0, max_length=40.0)
                    if sl.n_points:
                        sp = np.linalg.norm(np.asarray(sl.point_data["V"]), axis=1)
                        s_ = np.asarray(sl.point_data["IntegrationTime"]) * 3300.0
                        lid = np.zeros(sl.n_points, int)
                        arr = np.asarray(sl.lines)
                        pos_, c_ = 0, 0
                        while pos_ < len(arr):
                            nn = arr[pos_]
                            lid[arr[pos_ + 1:pos_ + 1 + nn]] = c_
                            pos_ += nn + 1
                            c_ += 1
                        u_ = np.mod(s_ / 1.6 - 6.0 * t * 1e3 + ph0[lid % len(ph0)], 1.0)
                        dash = 0.25 + 0.75 * np.clip(1.0 - np.abs(u_ - 0.5) * 3.0, 0, 1)
                        import matplotlib
                        col = matplotlib.colormaps["turbo"](np.clip(sp / 3800.0, 0, 1))[:, :3]
                        alpha = dash * (0.35 + 0.65 * np.clip(sp / 3000.0, 0, 1))
                        sl.point_data["rgba"] = (np.concatenate([col, alpha[:, None]], 1) * 255).astype(np.uint8)
                        pl.add_mesh(sl, scalars="rgba", rgba=True, line_width=1.8, render=False)
                    levs = None                          # (no volume in this mode)
                elif plume == "glow":
                    # the exhaust glowing by its temperature; only gas that is mostly exhaust
                    # (tracer), so the shock-heated air round the stack stays clear
                    Tg = _FinestGrid(levs)("G", np.asarray(img.points))
                    Tg = np.clip(np.nan_to_num(Tg, nan=200.0), 200, 4000)
                    # soften the cell steps of the coarser grids: a luminous gas has no hard edges
                    from scipy.ndimage import gaussian_filter
                    Tg = gaussian_filter(Tg.reshape(dims[::-1]), 1.2).ravel()
                    img.point_data["T"] = Tg.astype(np.float32)
                    sc_, cm_, cl_ = "T", glow_cmap(), [900.0, 3700.0]
                    op_ = [0.0, 0.0, 0.03, 0.09, 0.2, 0.38]
                else:
                    Tg = _FinestGrid(levs)("T", np.asarray(img.points))
                    img.point_data["T"] = np.clip(np.nan_to_num(Tg, nan=th["T_inf"]), 200, 4000).astype(np.float32)
                    sc_, cm_, cl_ = "T", "inferno", [600.0, 3800.0]
                    op_ = [0.0, 0.0, 0.015, 0.05, 0.11, 0.2]
                if diagnose and fi == 0 and levs is not None:
                    a_ = np.asarray(img.point_data[sc_])
                    print(f"diagnose: plume volume ({plume}) {a_.size} voxels from {len(levs)} grids, "
                          f"{a_.min():.0f}..{a_.max():.0f}, {int((a_ > cl_[0]).sum())} voxels above {cl_[0]:.0f}")
                if levs is not None:
                    pl.add_volume(img, scalars=sc_, cmap=cm_, clim=cl_, opacity=op_, shade=False, mapper="fixed_point",
                                  show_scalar_bar=False, render=False)
        pl.camera_position = cam((f0 + fi) / max(n_all - 1, 1) if still_frame is None else 0.0)
        pl.camera.view_angle = 30.0
        pl.render()                     # (a screenshot alone can return the previous frame's image)
        img3 = pl.screenshot(return_img=True)
        if plume == "glow":
            img3 = bloom(img3)
        if diagnose and fi == 0:
            print(f"diagnose: 3-D image {img3.shape}, mean {img3.mean():.1f}; actors drawn: {len(pl.actors)}"
                  f"{'' if volume else ' (no volume)'}{'' if ghost else ' (no ghost)'}")

        # ---- right column: the plane through the axis
        dpi = 100
        if panels == "none":
            frame = np.zeros((height, width, 3), np.uint8)
            frame[:, :] = img3[:height, :width, :3]
            img2 = None
        if panels != "none":
            xs, zs, Ti, Pi, Si, Ri, Yi = _plane(mesh, A, th, xs_r, zs_r, plane=plane)
            dpi = 100
            fig = plt.figure(figsize=(WP / dpi, height / dpi), dpi=dpi, facecolor=C_BG)
            rows_ = [(Ti, "inferno", "Gas temperature [K]", matplotlib.colors.Normalize(300, 3800)),
                     (Pi / 1e3, "viridis", "Pressure [kPa]", matplotlib.colors.LogNorm(0.1, 2000))]
            if panels == "schlieren":
                rows_ = [(_schlieren(Ri, Si, xs[1] - xs[0]), "bone", "Schlieren",
                          matplotlib.colors.Normalize(0, 1)), rows_[0]]
            for row, (arr, cm, lab, norm) in enumerate(rows_):
                ax = fig.add_axes([0.13, 0.55 - 0.47 * row + 0.03, 0.70, 0.38])
                a2 = np.where(Si, np.nan, arr)
                im = ax.imshow(a2.T, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap=cm, norm=norm,
                               interpolation="bilinear", aspect="equal")
                if np.isfinite(Yi).any():
                    # the exhaust / air interface (90 % exhaust), as in NASA LAVA's plume figures
                    try:
                        ax.contour(xs, zs, np.where(Si, np.nan, np.nan_to_num(Yi, nan=0.0)).T, levels=[0.9],
                                   colors=["#ffffff" if cm in ("viridis", "bone") else "#101010"], linewidths=0.8)
                    except Exception:                                 # noqa: BLE001
                        pass
                ax.imshow(np.where(Si, 1.0, np.nan).T, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]],
                          cmap=matplotlib.colors.ListedColormap(["#6b5a48" if cm == "bone" else "#9aa0a8"]), aspect="equal")
                ax.set_facecolor(C_BG)
                for s_ in ax.spines.values():
                    s_.set_color("#30343a")
                ax.tick_params(colors="#9c9c9c", labelsize=8)
                ax.set_xlabel("x [m]", color="#9c9c9c", fontsize=8)
                ax.set_ylabel(("y" if plane == "xy" else "z") + " [m]", color="#9c9c9c", fontsize=8)
                ax.set_title(lab + (" — plane through a sea-level engine and an RVac" if plane == "xy" else " — x-z plane"),
                             color="#efefef", fontsize=8.5, loc="left")
                cax = fig.add_axes([0.86, 0.55 - 0.47 * row + 0.03, 0.03, 0.38])
                cb = fig.colorbar(im, cax=cax)
                cb.ax.tick_params(colors="#9c9c9c", labelsize=7)
                cb.outline.set_edgecolor("#30343a")
            fig.canvas.draw()
            img2 = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            plt.close(fig)

            frame = np.zeros((height, width, 3), np.uint8)
            frame[:, :W3] = img3[:height, :W3, :3]
            frame[:img2.shape[0], W3:W3 + img2.shape[1]] = img2[:height, :WP]
        # overlays on the 3-D view (matplotlib text on the composited frame)
        thr = min(1.0, t / max(t_ign, 1e-9))
        thr_v = thr if t_vac is None else float(np.clip((t - float(t_vac)) / max(t_ign, 1e-9), 0.0, 1.0))
        names = hm["names"]
        def part_stat(prefix, arr, fn):
            vals = [arr[sl] for nm, sl, _ in HS.part_slices(hm) if (prefix in nm if prefix == "plate" else nm.startswith(prefix))]
            v = np.concatenate(vals) if vals else np.array([np.nan])
            v = v[np.isfinite(v)]
            return fn(v) if v.size else np.nan
        Tp = part_stat("plate", Tv, lambda v: np.percentile(v, 99.5))
        Pp = part_stat("plate", pv_, lambda v: np.percentile(v, 99.5)) / 1e3
        Td = part_stat("dome", Tv, lambda v: np.percentile(v, 99.5))
        Tt = part_stat("truss", Tv, lambda v: np.percentile(v, 99.5))
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        fig.figimage(frame, 0, 0, origin="upper", zorder=-10)       # under the overlay axes and text
        txt = title or ("Hot staging — Starship's 6 Raptor 3s lighting on the V3 hot stage"
                        + (f", sea-level engines canted {S.sl_cant:g}° out" if S.sl_cant else "")
                        + (f", {S.sep_gap:g} m apart" if S.sep_gap else ""))
        fig.text(0.012, 0.955, txt, color="#efefef", fontsize=15, fontweight="bold")
        fig.text(0.012, 0.92, f"t = {t * 1e3:6.1f} ms after ignition command   sea-level Raptors {100 * thr:3.0f} %   "
                               f"vacuum Raptors {100 * thr_v:3.0f} %   "
                               f"Mach {meta.get('condition', {}).get('mach', 4.5):.1f}, "
                               f"{meta.get('condition', {}).get('alt', 65e3) / 1e3:.0f} km", color="#c8c8c8", fontsize=11,
                 family="monospace")
        fig.text(0.012, 0.06, f"protection plates: {Tp:5.0f} K  {Pp:6.0f} kPa   bare dome: {Td:5.0f} K   truss: {Tt:5.0f} K"
                              "   (99.5th percentile, gas next to the wall)", color="#c8c8c8", fontsize=10.5, family="monospace")
        fig.text(0.012, 0.03, f"surfaces: {qlab.lower()} [{unit}]   plume: " + ("gas speed > 1.5 km/s, blue-white (volume)   " if plume == "speed"
                                                         else "exhaust glow by gas temperature, 900-3700 K   " if plume == "glow"
                                                         else "exhaust mass fraction, purple to yellow; surface: 90 % exhaust   " if plume == "lava"
                                                         else "exhaust paths from the nozzle exits, coloured by speed (0-3.8 km/s)   " if plume == "streams"
                                                         else "air streaks (bright where turned or slowed) over the exhaust fraction   " if plume == "air"
                                                         else "gas temperature (volume)   ") +
                              f"white rims: dome protection plates" + ("   (cutaway: near half see-through)" if cut else ""),
                 color="#8c8c8c", fontsize=9.5)
        if len(ht) > 1 and np.isfinite(hp).any():
            # the plates' pressure and gas temperature so far, with a cursor at this frame
            for k_, (yv, col, lab_, unit_) in enumerate(((hp, "#7fd3a8", "plates: pressure", "kPa"),
                                                         (hT, "#f5a35c", "plates: gas temperature", "K"))):
                axh = fig.add_axes([0.03, 0.27 - 0.1 * k_, 0.2, 0.075], facecolor=(0, 0, 0, 0.35))
                sel = ht <= t * 1e3 + 1e-9
                axh.plot(ht, yv, color="#555a62", lw=0.8)
                axh.plot(ht[sel], yv[sel], color=col, lw=1.6)
                axh.axvline(t * 1e3, color="#d0d0d0", lw=0.6)
                axh.set_xlim(ht[0], ht[-1])
                finite = yv[np.isfinite(yv)]
                if finite.size:
                    axh.set_ylim(0, float(finite.max()) * 1.1)
                axh.tick_params(colors="#9c9c9c", labelsize=7, length=2)
                for s_ in axh.spines.values():
                    s_.set_color("#30343a")
                axh.set_title(f"{lab_} [{unit_}], 99.5th pct", color="#c8c8c8", fontsize=8, loc="left", pad=2)
                if k_ == 1:
                    axh.set_xlabel("t [ms]", color="#9c9c9c", fontsize=7, labelpad=1)
                else:
                    axh.set_xticklabels([])
        # colour bar for the surfaces
        cax = fig.add_axes([0.93 if panels == "none" else 0.62, 0.11, 0.012, 0.3])
        nm_ = matplotlib.colors.LogNorm(*clim) if log else matplotlib.colors.Normalize(*clim)
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=nm_, cmap=cmap), cax=cax)
        cb.ax.tick_params(colors="#c8c8c8", labelsize=8)
        cb.set_label(f"{qlab} [{unit}]", color="#c8c8c8", fontsize=8.5)
        fig.canvas.draw()
        out_img = np.asarray(fig.canvas.buffer_rgba())[:height, :width, :3].copy()
        plt.close(fig)
        if writer is None:
            import imageio.v2 as imageio
            imageio.imwrite(out, out_img)
        else:
            writer.append_data(out_img)
        if progress:
            progress(fi + 1, len(frames))
    if writer is not None:
        writer.close()
    pl.close()
    return out


def hotstage_frame_count(folder, tween=3, start=0):
    """Frames in a render_hotstage film of this run (snapshots after `start`, tweened)."""
    n = len(_snaps(folder)[start:])
    return max(n - 1, 0) * max(tween, 1) + (1 if n else 0)


def render_compare(folders, out, labels=None, title=None, still_frame=None, fps=30, **kw):
    """Two hot-staging runs side by side (e.g. single gas vs two-species, straight vs canted
    engines): each run's film rendered at half width with the same options, then composited with
    a title band and a label under each. kw: render_hotstage options (quantity, camera, plume, ...)."""
    import tempfile
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    assert len(folders) == 2
    labels = labels or [os.path.basename(os.path.normpath(f)) for f in folders]
    tmp = tempfile.mkdtemp(prefix="hscmp_")
    ext = "png" if still_frame is not None else "mp4"
    parts = []
    for k, f in enumerate(folders):
        p = os.path.join(tmp, f"run{k}.{ext}")
        render_hotstage(f, p, width=1920, height=1080, fps=fps, still_frame=still_frame, histories=False, **kw)
        parts.append(p)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 30)
        font2 = ImageFont.truetype("DejaVuSans.ttf", 24)
    except Exception:                                      # noqa: BLE001
        font = font2 = ImageFont.load_default()

    def compose(a, b):
        W, H = 1920, 1080
        canvas = Image.new("RGB", (W, H), (7, 8, 11))
        for i, fr in enumerate((a, b)):
            im = Image.fromarray(fr).resize((W // 2, (W // 2) * fr.shape[0] // fr.shape[1]), Image.LANCZOS)
            canvas.paste(im, (i * W // 2, (H - im.height) // 2))
        d = ImageDraw.Draw(canvas)
        d.text((24, 40), title or "Hot staging: two runs side by side", font=font, fill=(239, 239, 239))
        for i, lab in enumerate(labels):
            d.text((i * W // 2 + 24, H - 150), lab, font=font2, fill=(200, 200, 200))
        d.line([(W // 2, 120), (W // 2, H - 120)], fill=(60, 64, 70), width=2)
        return np.asarray(canvas)

    if still_frame is not None:
        imageio.imwrite(out, compose(imageio.imread(parts[0])[:, :, :3], imageio.imread(parts[1])[:, :, :3]))
        return out
    ra, rb = imageio.get_reader(parts[0]), imageio.get_reader(parts[1])
    w = imageio.get_writer(out, fps=fps, codec="libx264", quality=None, bitrate=None, macro_block_size=8,
                           ffmpeg_params=["-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p"])
    for fa, fb in zip(ra, rb):
        w.append_data(compose(fa[:, :, :3], fb[:, :, :3]))
    w.close()
    return out
