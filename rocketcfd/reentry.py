"""Starship re-entry from orbit: an engineering model for where CFD does not reach.

Above ~90 km the air is too thin to be a continuum (Knudsen number ~ 0.01-10: transitional,
then free molecular); between ~90 and ~40 km the shock layer is at 5000-10 000 K, with the air
dissociating out of equilibrium and radiating. A perfect-gas finite-volume code is right in
neither (rocketcfd's starship_reentry case: belly-first flow below ~Mach 8). Entry vehicles are
designed with this split; here, the engineering layer:

  * aerodynamics: panel methods on the ship's own surface (flaps at their deflections):
    modified Newtonian in the continuum (Cp_max of the real-gas stagnation pressure),
    free molecular with diffuse reflection (Schaaf & Chambre) in the rarefied regime, bridged
    by the Knudsen number (Wilmoth et al., erf-like sine-squared bridge, 1e-3 < Kn < 10)
  * pitch: the centre of pressure at the entry angle of attack and how far the flaps move it
    (the centre of mass must sit in that band to trim)
  * heating: Sutton-Graves stagnation-point convective heating (equilibrium air) on the ship's
    radius, spread over the windward surface by the local incidence (Lees-type sin^1.5),
    scaled down in the transitional regime; radiative-equilibrium tile temperature
    (emissivity 0.85, the tiles re-radiate what reaches them)
  * trajectory: 3-DOF over a spherical Earth, rotating with --rotate (Coriolis and centrifugal
    terms, the air turning with the Earth): altitude, longitude, latitude, speed, flight-path angle
    and heading; constant angle of attack, the bank angle rolls the
    lift away from vertical (less lift up, a turn), bank reversals keep the crossrange in a
    deadband; --target-range finds the bank magnitude for a downrange

Uncertainties: the heating is a correlation (+/-30 % is good for this level), the shock-layer
radiation (small for Starship's speeds, < 8 km/s) and the catalytic wall are left out; the mass,
the entry state and the bank profile are guesses, every one a parameter.

  python -m rocketcfd.reentry                                 entry from LEO with the defaults
  python -m rocketcfd.reentry --aoa 65 --bank 60 --mass 1.4e5 --out results/reentry_orbit
  python -m rocketcfd.reentry --film                         also the film (tiles heating, plasma sheath)
"""
import json
import os
from dataclasses import dataclass, asdict

import numpy as np

G0 = 9.80665
R_E = 6.371e6
MU_E = 3.986004418e14
SIGMA = 5.670374e-8
OMEGA_E = 7.2921159e-5      # Earth's rotation [rad/s]
K_SG = 1.7415e-4            # Sutton-Graves constant for air [kg^0.5 / m]  (q = k sqrt(rho / Rn) V^3)

# US76 above 86 km (geometric altitude [km], T [K], rho [kg/m^3])
_UP = np.array([
    (86, 186.87, 6.958e-6), (90, 186.87, 3.416e-6), (95, 188.42, 1.393e-6), (100, 195.08, 5.604e-7),
    (105, 208.84, 2.325e-7), (110, 240.00, 9.708e-8), (115, 300.0, 4.289e-8), (120, 360.0, 2.222e-8),
    (130, 469.27, 8.152e-9), (140, 559.63, 3.831e-9), (150, 634.39, 2.076e-9), (160, 696.29, 1.233e-9),
    (180, 790.07, 5.194e-10), (200, 854.56, 2.541e-10)])


def atmosphere_hi(z):
    """(T, p, rho, a, mean free path) at geometric altitude z [m], 0-200 km (US76)."""
    from .atmosphere import atmosphere
    if z <= 86000.0:
        T, p, rho, a = atmosphere(max(z, 0.0))
    else:
        zk = min(z / 1e3, 200.0)
        T = float(np.interp(zk, _UP[:, 0], _UP[:, 1]))
        rho = float(np.exp(np.interp(zk, _UP[:, 0], np.log(_UP[:, 2]))))
        p = rho * 287.05 * T
        a = np.sqrt(1.4 * 287.05 * T)
    lam = 1.380649e-23 * T / (np.sqrt(2.0) * np.pi * (3.65e-10) ** 2 * max(p, 1e-12))   # hard-sphere mean free path
    return T, p, rho, a, lam


# ------------------------------------------------------------------ surface
_PANEL_CACHE = {}


def ship_panels(flaps=(0.0, 0.0, 0.0, 0.0), h=0.2, verbose=False):
    key = (tuple(float(f) for f in flaps), float(h))
    if key not in _PANEL_CACHE:
        _PANEL_CACHE.clear()                       # one surface at a time (they are ~10-50 MB)
        _PANEL_CACHE[key] = _ship_panels(flaps, h)
    out = _PANEL_CACHE[key]
    if verbose:
        print(f"ship surface: {len(out['A'])} panels, {out['A'].sum():.0f} m^2 (flaps {tuple(flaps)})")
    return out


def _ship_panels(flaps=(0.0, 0.0, 0.0, 0.0), h=0.2, verbose=False):
    """Triangles of Starship's outer surface (flaps at the given deflections, see
    StarshipParams.flap_deflection): centroids (N, 3), outward unit normals (N, 3), areas (N,),
    plus the mesh (verts, faces) for pictures. Ship frame: x from the aft end, belly toward -y."""
    from skimage.measure import marching_cubes
    from .vehicles.starship import StarshipParams, starship_sdf
    S = StarshipParams(x_aft=0.0, flap_deflection=tuple(flaps))
    lo = np.array([-0.5, -10.5, -10.5])
    hi = np.array([S.x_nose + 0.5, 10.5, 10.5])
    ax = [np.arange(lo[d], hi[d] + h, h) for d in range(3)]
    F = np.empty([len(a) for a in ax], np.float32)
    Yg, Zg = np.meshgrid(ax[1], ax[2], indexing="ij")
    for i, x in enumerate(ax[0]):
        F[i] = starship_sdf(np.full_like(Yg, x), Yg, Zg, S)
    v, f, _, _ = marching_cubes(F, 0.0, spacing=(h, h, h))
    v = v + lo
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(2 * area[:, None], 1e-12)
    cen = (a + b + c) / 3.0
    # marching cubes winds the triangles toward increasing SDF (outward) for this SDF sign; check
    # with the bounding cylinder: most normals should point away from the axis
    rad = cen[:, 1:] / np.maximum(np.linalg.norm(cen[:, 1:], axis=1, keepdims=True), 1e-9)
    if np.mean(np.sum(n[:, 1:] * rad, axis=1)) < 0:
        n = -n
        f = f[:, ::-1]
    keep = area > 1e-10
    if verbose:
        print(f"ship surface: {keep.sum()} panels, {area[keep].sum():.0f} m^2 (flaps {tuple(flaps)})")
    return dict(c=cen[keep], n=n[keep], A=area[keep], verts=v, faces=f[keep], length=S.x_nose, S=S)


def cp_max(M, gamma=1.2):
    """Modified-Newtonian Cp_max: the stagnation pressure behind a normal shock (Rayleigh pitot)."""
    M = max(M, 1.01)
    g = gamma
    p02 = ((g + 1) ** 2 * M * M / (4 * g * M * M - 2 * (g - 1))) ** (g / (g - 1)) * (1 - g + 2 * g * M * M) / (g + 1)
    return (p02 - 1.0) / (0.5 * g * M * M)


def _fm_panel(cos_t, s, Tw_T):
    """Free-molecular pressure and shear coefficients on a panel (diffuse, full accommodation;
    Schaaf & Chambre). cos_t = -u.n (cosine of the angle between the inward flow and the normal),
    s = speed ratio V / sqrt(2 R T)."""
    from scipy.special import erf
    sn = s * cos_t
    e = np.exp(-sn * sn)
    sp = np.sqrt(np.pi)
    cp = (1 / s ** 2) * ((sn / sp) * e + (0.5 + sn * sn) * (1 + erf(sn))
                         + 0.5 * np.sqrt(Tw_T) * (sp * sn * (1 + erf(sn)) + e))
    sin_t = np.sqrt(np.maximum(1 - cos_t ** 2, 0))
    ct = (sin_t / (s * sp)) * (e + sp * sn * (1 + erf(sn)))
    return cp, ct


def aero_coefficients(panels, alpha_deg, M, Kn, T_inf=200.0, Tw=1000.0, S_ref=None, x_ref=None, gamma=1.2):
    """Force and pitching-moment coefficients (CA axial +x, CN normal +y (away from the belly),
    Cm about x_ref, nose up positive), lift and drag, bridged continuum <-> free molecular."""
    c, n, A = panels["c"], panels["n"], panels["A"]
    L = panels["length"]
    S_ref = S_ref or 9.0 * L                      # belly planform (diameter x length)
    x_ref = 0.42 * L if x_ref is None else x_ref
    al = np.radians(alpha_deg)
    u = np.array([-np.cos(al), np.sin(al), 0.0])  # flow direction (from the nose side onto the belly)
    cos_t = -(n @ u)                              # > 0 on windward panels
    # continuum: modified Newtonian
    cpm = cp_max(M, gamma)
    cp_c = np.where(cos_t > 0, cpm * cos_t ** 2, 0.0)
    F_c = -(cp_c[:, None] * n * A[:, None]).sum(0)
    # free molecular (diffuse): pressure along -n, shear along the tangential flow direction
    s = M * np.sqrt(gamma / 2.0)
    cp_f, ct_f = _fm_panel(np.clip(cos_t, -1, 1), max(s, 0.5), Tw / T_inf)
    tang = u[None, :] - (u @ n.T)[:, None] * n
    tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    F_f = (-(cp_f[:, None] * n) + ct_f[:, None] * tang) * A[:, None]
    F_f = F_f.sum(0)
    # bridge (Wilmoth): sin^2(pi (3/8 + 1/8 log10 Kn)) between Kn = 1e-3 and 10
    if Kn <= 1e-3:
        w = 0.0
    elif Kn >= 10.0:
        w = 1.0
    else:
        w = np.sin(np.pi * (3.0 / 8.0 + np.log10(Kn) / 8.0)) ** 2
    F = (1 - w) * F_c + w * F_f
    r = c - np.array([x_ref, 0.0, 0.0])
    # moments of each panel force with the same bridge
    dF_c = -(cp_c[:, None] * n * A[:, None])
    dF_f = (-(cp_f[:, None] * n) + ct_f[:, None] * tang) * A[:, None]
    Mz = ((1 - w) * np.cross(r, dF_c) + w * np.cross(r, dF_f)).sum(0)[2]
    CF = F / S_ref
    CA, CN = -CF[0], CF[1]
    CD = float(CF @ u)
    lift_dir = np.array([np.sin(al), np.cos(al), 0.0])      # perpendicular to u, toward +y side
    CL = float(CF @ lift_dir)
    Cm = Mz / (S_ref * L)
    return dict(CA=float(CA), CN=float(CN), CD=CD, CL=CL, Cm=float(Cm), w_fm=float(w), S_ref=S_ref, L=L)


# ------------------------------------------------------------------ pitch control
def center_of_pressure(panels, alpha, M=10.0):
    """Axial position of the centre of pressure [m from the aft end] at one angle of attack: the
    ship is trimmed there when its centre of mass sits at this x (Cm = 0)."""
    c = aero_coefficients(panels, alpha, M, Kn=1e-5)
    # Mz about x falls by CN q S per metre forward: zero at x_ref + Cm L / CN
    return 0.42 * c["L"] + c["Cm"] * c["L"] / c["CN"], c


def flap_authority(alpha, settings=((0, 0, 0, 0), (40, 40, 0, 0), (80, 80, 0, 0), (0, 0, 40, 40), (0, 0, 80, 80)),
                   h=0.3, verbose=True):
    """Centre of pressure for flap settings (deflection = folding the flap toward the belly, away from
    the flat, fully exposed position): how far the flaps move it, i.e. the band of centre-of-mass
    positions the ship can trim at this angle of attack. Rows (aft, fwd, x_cp, CD, CL)."""
    rows = []
    for fl in settings:
        xcp, c = center_of_pressure(ship_panels(fl, h=h), alpha)
        rows.append((fl[0], fl[2], xcp, c["CD"], c["CL"]))
        if verbose:
            print(f"  aft flaps {fl[0]:3.0f} deg, forward {fl[2]:3.0f} deg: centre of pressure {xcp:5.2f} m "
                  f"from the aft end, L/D {c['CL'] / c['CD']:.3f}")
    return np.array(rows, float)


# ------------------------------------------------------------------ trajectory
def entry_speed(v_inertial=7820.0, lat=0.0, heading=90.0, h=120e3):
    """Speed relative to the air at entry for an inertial speed: the air moves east at
    omega r cos(lat), so a prograde entry meets it ~0.4 km/s slower."""
    r = R_E + h
    la, ps = np.radians(lat), np.radians(heading)
    ve, vn = v_inertial * np.sin(ps) - OMEGA_E * r * np.cos(la), v_inertial * np.cos(ps)
    return float(np.hypot(ve, vn))


@dataclass
class EntryConfig:
    h0: float = 120e3             # entry interface [m]
    v0: float = 7600.0            # speed relative to the air at entry [m/s] (rotate: see entry_speed)
    rotate: bool = False          # Earth's rotation (Coriolis + centrifugal; the air turns with the Earth)
    lat0: float = 0.0             # entry latitude [deg]
    heading0: float = 90.0        # entry heading [deg from north, clockwise]: 90 = due east
    lon0: float = 0.0             # entry longitude [deg]
    target: tuple = None          # (lat, lon) [deg] to fly to: bank reversals on the heading error
    heading_deadband: float = 10.0  # target: heading-error deadband at entry speed [deg] (to 1/4 when slow)
    guidance: str = "constant"    # with a target: 'constant' bank magnitude, or 'replan' it in flight
    replan_s: float = 30.0        # replan: how often [s] (predictor-corrector on the range to go)
    model_mass: float = None      # replan: the mass the guidance believes (None: the true mass)
    rho_scale: float = 1.0        # dispersions: air density x this
    cl_scale: float = 1.0         # ... lift coefficient x this
    cd_scale: float = 1.0         # ... drag coefficient x this
    gamma0: float = -1.2          # flight-path angle [deg]
    mass: float = 1.4e5           # ship at entry [kg] (V3 dry mass + landing propellant: a guess)
    aoa: float = 65.0             # belly-first angle of attack [deg]
    bank: float = 50.0            # bank angle [deg] (0 = lift straight up)
    bank_end_h: float = 25e3      # roll back to lift-up below this altitude
    R_nose: float = 4.5           # heating reference radius: the belly's radius (a cylinder ~ a sphere / sqrt 2)
    emissivity: float = 0.85      # tile surface
    h_end: float = 20e3           # stop [m]
    dt: float = 0.5               # [s]
    flaps: tuple = None           # (aft, aft, fwd, fwd) deg folded toward the belly; None = all flat
    panel_h: float = 0.3          # surface-mesh spacing [m]
    cfd_table: str = None         # reentry_aero.csv from cases/reentry_aero_table.py: used below its top Mach
    pitch: bool = False           # pitch dynamics: the flaps hold the angle of attack (see pitch_table)
    flap_mid: float = 40.0        # pitch control: both flaps' mid fold [deg]; the CG trims there at aoa
    pitch_kp: float = 4.0         # flap differential per degree of angle-of-attack error [deg/deg]
    pitch_kd: float = 3.0         # ... per deg/s of angle-of-attack rate [deg s/deg]
    pitch_ki: float = 0.6         # ... per deg s of integrated error [deg/(deg s)] (no steady-state error)
    flap_rate: float = 20.0       # flap actuator rate limit [deg/s]
    q_rcs: float = 300.0          # below this dynamic pressure [Pa] the thrusters hold the attitude
    aoa_final: float = None       # pitch control: angle of attack commanded below Mach 3 (from aoa above Mach 8)
    reversals: bool = True        # bank reversals keep the crossrange inside a deadband
    deadband_km: float = 40.0     # crossrange deadband at entry speed (shrinks to 1/4 as the ship slows)


def load_cfd_table(path, aoa, verbose=True):
    """Rows of a reentry_aero.csv at the angle of attack nearest `aoa`, sorted by Mach."""
    d = np.genfromtxt(path, delimiter=",", names=True)
    d = np.atleast_1d(d)
    a_near = d["aoa"][np.argmin(np.abs(d["aoa"] - aoa))]
    d = np.sort(d[np.abs(d["aoa"] - a_near) < 1e-6], order="mach")
    if verbose:
        print(f"CFD aerodynamics from {path}: {len(d)} points at {a_near:g} deg, Mach {d['mach'][0]:g}-{d['mach'][-1]:g} "
              f"(blended into the panel method above)" + ("" if abs(a_near - aoa) < 1e-6 else
                                                         f"  WARNING: table angle {a_near:g} deg, flight {aoa:g} deg"))
    return {k: np.asarray(d[k], float) for k in ("mach", "CA", "CN", "Cm", "CD", "CL")}


def bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing [rad from north, clockwise] from point 1 to point 2 [rad]."""
    dl = lon2 - lon1
    return np.arctan2(np.sin(dl) * np.cos(lat2), np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dl))


def distance(lat1, lon1, lat2, lon2):
    """Great-circle distance [m] between two points [rad]."""
    c = np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return R_E * np.arccos(np.clip(c, -1.0, 1.0))


def range_to_go(res, target, k=-1):
    """(along, cross) [km] from point k of the flight to the target (lat, lon deg), relative to the
    heading there: along > 0 short of it (still ahead), < 0 past it; cross > 0 to the right."""
    la, lo = np.radians(res["lat"][k]), np.radians(res["lon"][k])
    tla, tlo = np.radians(target[0]), np.radians(target[1])
    d = distance(la, lo, tla, tlo) / 1e3
    e = bearing(la, lo, tla, tlo) - np.radians(res["psi"][k])
    return float(d * np.cos(e)), float(d * np.sin(e))


def target_point(cfg: EntryConfig, target, lo=0.0, hi=120.0, tol_km=5.0, verbose=True):
    """Fly to a point (lat, lon deg): bank reversals on the heading error steer toward it, the
    bank magnitude (bisection, as in target_range) zeroes the range to go at the end.
    Returns (bank_deg, result, miss_km)."""
    import dataclasses
    cfg = dataclasses.replace(cfg, target=tuple(target))

    def go(b):
        r = fly(dataclasses.replace(cfg, bank=b), verbose=False)
        return range_to_go(r, target)[0], r
    g_lo, res_lo = go(lo)
    g_hi, res_hi = go(hi)
    if not (g_lo <= 0.0 <= g_hi):
        b, res, g = (lo, res_lo, g_lo) if g_lo > 0 else (hi, res_hi, g_hi)
        if verbose:
            print(f"target out of reach (range to go {g_lo:.0f} km at bank {lo:.0f}, {g_hi:.0f} km at {hi:.0f}): "
                  f"using bank {b:.0f} deg")
        return b, res, abs(g)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        g, res = go(mid)
        if verbose:
            print(f"  bank {mid:6.2f} deg -> range to go {g:7.1f} km")
        if abs(g) < tol_km:
            break
        if g < 0:
            lo = mid
        else:
            hi = mid
    la, lo_ = np.radians(res["lat"][-1]), np.radians(res["lon"][-1])
    miss = distance(la, lo_, *np.radians(target)) / 1e3
    return mid, res, miss


def dispersions(cfg: EntryConfig, n=40, seed=1, sig_rho=0.15, sig_cl=0.10, sig_cd=0.05, sig_m=0.03, verbose=True):
    """Monte Carlo of the entry with the bank fixed at cfg.bank: density, lift, drag and mass
    scaled by normal factors (1-sigma as given). Returns rows (rho, cl, cd, m, end lat, end lon,
    peak heating W/cm^2, peak load g, downrange km)."""
    import dataclasses
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        f = 1.0 + rng.standard_normal(4) * np.array([sig_rho, sig_cl, sig_cd, sig_m])
        c = dataclasses.replace(cfg, rho_scale=f[0], cl_scale=f[1], cd_scale=f[2], mass=cfg.mass * f[3],
                                model_mass=cfg.mass)
        r = fly(c, verbose=False)
        rows.append((*f, r["lat"][-1], r["lon"][-1], r["q_stag"].max() / 1e4, r["nload"].max(), r["s"][-1] / 1e3))
        if verbose:
            print(f"  {i + 1:3d}/{n}: density x{f[0]:.2f} lift x{f[1]:.2f} drag x{f[2]:.2f} mass x{f[3]:.2f} -> "
                  f"{r['lat'][-1]:6.2f}, {r['lon'][-1]:6.2f}  peak {rows[-1][6]:4.0f} W/cm^2", flush=True)
    return np.array(rows)


def dispersion_report(cfg, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = cfg.target
    ref = tg if tg else (float(np.median(rows[:, 4])), float(np.median(rows[:, 5])))
    la, lo = np.radians(rows[:, 4]), np.radians(rows[:, 5])
    miss = distance(la, lo, *np.radians(ref)) / 1e3
    # east / north offsets from the reference point [km]
    de = R_E * (lo - np.radians(ref[1])) * np.cos(np.radians(ref[0])) / 1e3
    dn = R_E * (la - np.radians(ref[0])) / 1e3
    summ = dict(n=len(rows), reference=list(ref), target=bool(tg), miss_km_median=float(np.median(miss)),
                miss_km_p90=float(np.quantile(miss, 0.9)), miss_km_max=float(miss.max()),
                peak_heating_W_cm2=[float(rows[:, 6].min()), float(np.median(rows[:, 6])), float(rows[:, 6].max())],
                peak_load_g=[float(rows[:, 7].min()), float(np.median(rows[:, 7])), float(rows[:, 7].max())],
                range_spread_km=float(rows[:, 8].max() - rows[:, 8].min()),
                range_vs_density_km_per_10pct=float(np.polyfit(rows[:, 0], rows[:, 8], 1)[0] * 0.1),
                range_vs_lift_drag_km_per_10pct=float(np.polyfit(rows[:, 1] / rows[:, 2], rows[:, 8], 1)[0] * 0.1),
                crossrange_spread_km=float(np.ptp(dn)))
    with open(os.path.join(out, "reentry_dispersions.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    np.savetxt(os.path.join(out, "reentry_dispersions.csv"), rows, delimiter=",", fmt="%.5f",
               header="rho_scale,cl_scale,cd_scale,mass_scale,end_lat,end_lon,peak_q_W_cm2,peak_load_g,downrange_km",
               comments="")
    MUTED, GRID = "#666666", "#e8e8e8"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    sc = ax[0].scatter(de, dn, c=rows[:, 0], cmap="viridis", s=22)
    ax[0].plot([0], [0], "x", color="#f47230", ms=10, mew=2.5)
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_title("End points [km east / north of the " + ("target" if tg else "median") + "]")
    fig.colorbar(sc, ax=ax[0], label="density factor")
    ax[1].scatter(rows[:, 1] / rows[:, 2], rows[:, 8], color="#257de0", s=18)
    ax[1].set_xlabel("lift / drag factor")
    ax[1].set_title("Downrange [km] vs lift-to-drag (density matters little)")
    ax[2].scatter(rows[:, 1] / rows[:, 2], rows[:, 6], color="#f47230", s=18)
    ax[2].set_xlabel("lift / drag factor")
    ax[2].set_title("Peak belly heating [W/cm²]")
    how = (f"bank re-planned every {cfg.replan_s:.0f} s" if cfg.guidance == "replan" and cfg.target
           else f"bank {cfg.bank:.0f}° held (no range re-planning)")
    fig.suptitle(f"Entry dispersions, {len(rows)} flights, {how}: "
                 f"miss median {summ['miss_km_median']:.0f} km, 90 % within {summ['miss_km_p90']:.0f} km",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reentry_dispersions.png"), dpi=150)
    return summ


def target_range(cfg: EntryConfig, range_km, lo=0.0, hi=120.0, tol_km=5.0, verbose=True):
    """The bank angle (lift rolled away from vertical, constant until bank_end_h) that lands the
    entry at `range_km` downrange: bisection over full trajectories (more bank, less lift up,
    shorter range). Returns (bank_deg, result)."""
    import dataclasses
    def rng(b):
        r = fly(dataclasses.replace(cfg, bank=b), verbose=False)
        return r["s"][-1] / 1e3, r
    r_lo, res_lo = rng(lo)
    r_hi, res_hi = rng(hi)
    if not (r_hi <= range_km <= r_lo):
        b, res = (lo, res_lo) if range_km > r_lo else (hi, res_hi)
        if verbose:
            print(f"target {range_km:.0f} km is outside {r_hi:.0f}-{r_lo:.0f} km (bank {hi:.0f}-{lo:.0f} deg): "
                  f"using bank {b:.0f} deg")
        return b, res
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        r_mid, res = rng(mid)
        if verbose:
            print(f"  bank {mid:6.2f} deg -> {r_mid:7.1f} km")
        if abs(r_mid - range_km) < tol_km:
            return mid, res
        if r_mid > range_km:
            lo = mid
        else:
            hi = mid
    return mid, res


def pitch_table(alpha0, flap_mid, h=0.3, alphas=np.arange(30.0, 91.0, 5.0), folds=np.arange(0.0, 81.0, 20.0),
                verbose=True):
    """Continuum aerodynamics over angle of attack x aft fold x forward fold (both flaps of a pair
    together), moments about the centre of mass that trims at alpha0 with both pairs at flap_mid.
    Returns dict(x_cg, interp(name) -> RegularGridInterpolator over (alpha, aft, fwd))."""
    from scipy.interpolate import RegularGridInterpolator
    pan0 = ship_panels((flap_mid, flap_mid, flap_mid, flap_mid), h=h)
    x_cg, _ = center_of_pressure(pan0, alpha0)
    data = {k: np.zeros((len(alphas), len(folds), len(folds))) for k in ("CD", "CL", "Cm")}
    for i, fa in enumerate(folds):
        for j, ff in enumerate(folds):
            pan = ship_panels((fa, fa, ff, ff), h=h)
            for k, al in enumerate(alphas):
                c = aero_coefficients(pan, al, 10.0, Kn=1e-5, x_ref=x_cg)
                for n_ in data:
                    data[n_][k, i, j] = c[n_]
    if verbose:
        print(f"pitch table: {len(alphas)} angles x {len(folds)}^2 flap folds; centre of mass at {x_cg:.2f} m "
              f"(trims at {alpha0:.0f} deg with both pairs at {flap_mid:.0f} deg)")
    grid = (alphas, folds, folds)
    ints = {n_: RegularGridInterpolator(grid, a_, bounds_error=False, fill_value=None) for n_, a_ in data.items()}
    return dict(x_cg=x_cg, interp=ints, alphas=alphas, folds=folds)


def fly(cfg: EntryConfig, aero_mach=(30.0, 20.0, 15.0, 10.0, 7.0, 5.0, 3.0), verbose=True, start=None):
    """Integrate the entry; returns dict of time histories and the aerodynamic tables used."""
    flaps = tuple(cfg.flaps) if cfg.flaps is not None else (0.0, 0.0, 0.0, 0.0)
    pan = ship_panels(flaps, h=cfg.panel_h, verbose=verbose)
    # aero at a few Mach numbers for the continuum part (Cp_max depends weakly on Mach)
    aero_cont = {M: aero_coefficients(pan, cfg.aoa, M, Kn=1e-5) for M in aero_mach}
    S_ref = aero_cont[aero_mach[0]]["S_ref"]
    x_cp, _ = center_of_pressure(pan, cfg.aoa)
    if verbose:
        print(f"centre of pressure at {cfg.aoa:.0f} deg: {x_cp:.2f} m from the aft end (the centre of mass must sit "
              f"there to trim; the flaps move it, see --flap-authority)")
        c = aero_cont[10.0] if 10.0 in aero_cont else aero_cont[aero_mach[0]]
        print(f"flaps {flaps[0]:.0f}/{flaps[2]:.0f} deg: continuum CD {c['CD']:.3f}  CL {c['CL']:.3f}  L/D {c['CL'] / c['CD']:.3f}  "
              f"Cm {c['Cm']:+.4f}; ballistic coefficient m / (CD S) = {cfg.mass / (c['CD'] * S_ref):.0f} kg/m^2")
    mach_grid = np.array(sorted(aero_cont))
    cfd = load_cfd_table(cfg.cfd_table, cfg.aoa, verbose) if cfg.cfd_table else None

    def aero(M, Kn):
        if Kn > 1e-3:
            return aero_coefficients(pan, cfg.aoa, max(M, 1.5), Kn)
        cs = [aero_cont[m] for m in mach_grid]
        Mi = float(np.clip(M, mach_grid[0], mach_grid[-1]))
        out = {k: float(np.interp(Mi, mach_grid, [c[k] for c in cs])) for k in ("CD", "CL", "Cm", "CA", "CN")}
        if cfd is not None:
            # the CFD below its top Mach, blended into the panel method over the next 3 Mach
            mt = cfd["mach"][-1]
            w = float(np.clip((mt + 3.0 - M) / 3.0, 0.0, 1.0))
            if w > 0:
                Mc = float(np.clip(M, cfd["mach"][0], mt))
                for k in ("CD", "CL", "Cm", "CA", "CN"):
                    out[k] = w * float(np.interp(Mc, cfd["mach"], cfd[k])) + (1 - w) * out[k]
        return out

    PT = pitch_table(cfg.aoa, cfg.flap_mid, h=cfg.panel_h, verbose=verbose) if cfg.pitch else None
    I_yy = cfg.mass * pan["length"] ** 2 / 12.0                      # a uniform rod about its middle
    flap = {"a": cfg.flap_mid, "f": cfg.flap_mid, "cmd": cfg.aoa, "i": 0.0}

    def alpha_cmd(M):
        if cfg.aoa_final is None:
            return cfg.aoa
        return cfg.aoa + (cfg.aoa_final - cfg.aoa) * float(np.clip((8.0 - M) / 5.0, 0.0, 1.0))
    dt = min(cfg.dt, 0.05) if cfg.pitch else cfg.dt

    def aero_pitch(M, Kn, al):
        """(CD, CL, Cm) at angle of attack al [deg] and the current flaps; rarefied flow (q tiny)
        keeps the fixed-attitude coefficients."""
        c0 = aero(M, Kn)
        if Kn > 1e-3:
            return c0["CD"], c0["CL"], 0.0
        pt = np.array([[al, flap["a"], flap["f"]]])
        return (float(PT["interp"]["CD"](pt)[0]), float(PT["interp"]["CL"](pt)[0]), float(PT["interp"]["Cm"](pt)[0]))

    # 3-DOF over a spherical Earth: state (h, lon, lat, V, gamma, psi), V, gamma and psi relative
    # to the air (Vinh's equations; with rotation the Coriolis and centrifugal terms of Lu 2014).
    # Downrange and crossrange are measured along and off the entry's great circle.
    # Bank sigma > 0 turns the heading clockwise (toward the south, crossrange < 0); bank reversals
    # flip its sign when the crossrange leaves a deadband shrinking with speed.
    L_ref = pan["length"]

    def deriv(y, sig):
        h_, lon_, lat_, V_, g_, psi_ = y[:6]
        T_, p_, rho_, a_, lam_ = atmosphere_hi(max(h_, 0.0))
        rho_ = rho_ * cfg.rho_scale
        qd_ = 0.5 * rho_ * V_ * V_
        Cm_ = 0.0
        if PT is not None:
            CD_, CL_, Cm_ = aero_pitch(V_ / a_, lam_ / L_ref, np.degrees(y[6]))
            c_ = dict(CD=CD_, CL=CL_)
        else:
            c_ = aero(V_ / a_, lam_ / L_ref)
        D_ = qd_ * S_ref * c_["CD"] * cfg.cd_scale
        L_ = qd_ * S_ref * c_["CL"] * cfg.cl_scale
        r_ = R_E + h_
        gr = MU_E / r_ ** 2
        cg = np.cos(g_)
        sg, cp, sp = np.sin(g_), np.cos(psi_), np.sin(psi_)
        cl, sl = np.cos(lat_), np.sin(lat_)
        dy = np.array([V_ * sg,
                       V_ * cg * sp / (r_ * cl),
                       V_ * cg * cp / r_,
                       -D_ / cfg.mass - gr * sg,
                       (L_ * np.cos(sig) / cfg.mass - (gr - V_ * V_ / r_) * cg) / V_,
                       (L_ * np.sin(sig) / (cfg.mass * max(cg, 1e-6)) + V_ * V_ * cg * sp * np.tan(lat_) / r_) / V_])
        if OM:
            dy[3] += OM * OM * r_ * cl * (sg * cl - cg * sl * cp)
            dy[4] += 2 * OM * cl * sp + OM * OM * r_ * cl * (cg * cl + sg * sl * cp) / V_
            dy[5] += (-2 * OM * (np.tan(g_) * cp * cl - sl)
                      + OM * OM * r_ * sl * cl * sp / (V_ * max(cg, 1e-6)))
        if PT is not None:
            # pitch: alpha' = pitch rate - turn rate of the velocity in the pitch plane; aerodynamic
            # moment plus pitch damping (Cmq = -1); the thrusters hold the attitude in thin air
            r_ = R_E + h_
            gr = MU_E / r_ ** 2
            wv = (L_ / cfg.mass - (gr - V_ * V_ / r_) * np.cos(g_) * np.cos(sig)) / V_
            if qd_ < cfg.q_rcs:
                da, dq = (np.radians(flap["cmd"]) - y[6]) / 2.0, -y[7] / 0.5
                dy = np.concatenate([dy, [da, dq]])
            else:
                Mp = qd_ * S_ref * pan["length"] * (Cm_ - 1.0 * y[7] * pan["length"] / (2 * V_))
                dy = np.concatenate([dy, [y[7] - wv, Mp / I_yy]])
        return dy, dict(T=T_, rho=rho_, a=a_, lam=lam_, c=c_, qd=qd_, D=D_, L=L_)

    OM = OMEGA_E if cfg.rotate else 0.0
    la0, ps0 = np.radians(cfg.lat0), np.radians(cfg.heading0)
    P0 = np.array([np.cos(la0), 0.0, np.sin(la0)])
    E0 = np.array([0.0, 1.0, 0.0])                       # east at lon 0
    N0 = np.array([-np.sin(la0), 0.0, np.cos(la0)])      # north
    NRM = np.cross(P0, np.sin(ps0) * E0 + np.cos(ps0) * N0)   # normal of the entry's great circle
    ALONG = np.cross(NRM, P0)

    lo0 = np.radians(cfg.lon0)

    def track(lon_, lat_):
        lon_ = lon_ - lo0
        u_ = np.array([np.cos(lat_) * np.cos(lon_), np.cos(lat_) * np.sin(lon_), np.sin(lat_)])
        return R_E * np.arctan2(u_ @ ALONG, u_ @ P0), R_E * np.arcsin(np.clip(u_ @ NRM, -1, 1))

    y = np.array([cfg.h0, lo0, la0, cfg.v0, np.radians(cfg.gamma0), ps0]
                 + ([np.radians(cfg.aoa), 0.0] if PT is not None else []))
    t = 0.0
    sign = 1.0
    if cfg.target is not None:                          # first bank turns toward the target
        sign = -1.0 if (y[5] - bearing(y[2], y[1], *np.radians(cfg.target)) + np.pi) % (2 * np.pi) - np.pi > 0 else 1.0
    if start is not None:                               # a prediction from a state part-way down
        y[:6] = start["y"][:6]
        t, sign = start["t"], start["sign"]
    bank_mag = cfg.bank
    t_plan = t
    import dataclasses as _dc

    est = dict(kL=1.0, kD=1.0)               # guidance's estimate of (true / model) lift and drag

    def predict(b, y_, t_, sign_):
        # range to go [km] at the end if the bank magnitude were b from here on (coarse step, no
        # pitch dynamics, no re-planning)
        # the guidance's own model: nominal air and aerodynamics, the mass it believes; the
        # dispersions only show through the state it starts from at each re-plan
        c_ = _dc.replace(cfg, bank=b, dt=4.0, guidance="constant", pitch=False, rho_scale=1.0,
                         cl_scale=est["kL"], cd_scale=est["kD"], mass=cfg.model_mass or cfg.mass)
        return range_to_go(fly(c_, aero_mach, verbose=False, start=dict(y=y_.copy(), t=t_, sign=sign_)),
                           cfg.target)[0]
    n_rev = 0
    out = {k: [] for k in ("t", "h", "V", "gamma", "s", "cross", "lat", "lon", "psi", "bank", "M", "q", "Kn", "Re", "CD", "CL", "nload",
                           "q_stag", "T_stag", "regime", "alpha", "alpha_cmd", "flap_aft", "flap_fwd")}
    while y[0] > cfg.h_end and t < 4000.0:
        h, V = y[0], y[3]
        down, cross = track(y[1], y[2])
        # predictor-corrector: every replan_s, the bank magnitude that zeroes the predicted range to go
        if (cfg.guidance == "replan" and cfg.target is not None and h > cfg.bank_end_h + 5e3
                and t >= t_plan and start is None):
            t_plan = t + cfg.replan_s
            # the accelerometers give the true lift and drag accelerations; the model's at this
            # state (nominal air, nominal mass) gives what they should be: a filtered ratio of the
            # two scales the predictor's aerodynamics (what FNPEG-type guidance does)
            _, st_true = deriv(y, sign * np.radians(bank_mag))
            if st_true["qd"] > 50.0:
                rho_nom = atmosphere_hi(max(y[0], 0.0))[2]
                qn = 0.5 * rho_nom * y[3] ** 2 * S_ref
                m_true, m_mod = cfg.mass, (cfg.model_mass or cfg.mass)
                aD = (st_true["D"] / m_true) / (qn * st_true["c"]["CD"] / m_mod)
                aL = (st_true["L"] / m_true) / (qn * st_true["c"]["CL"] / m_mod)
                est["kD"] += 0.6 * (aD - est["kD"])
                est["kL"] += 0.6 * (aL - est["kL"])
            lo_, hi_ = 0.0, 100.0
            g_lo, g_hi = predict(lo_, y, t, sign), predict(hi_, y, t, sign)
            if g_lo > 0:                                    # short even lift-up: fly lift-up
                bank_mag = lo_
            elif g_hi < 0:                                  # long even at 100 deg
                bank_mag = hi_
            else:
                for _ in range(7):
                    mid = 0.5 * (lo_ + hi_)
                    if predict(mid, y, t, sign) < 0:
                        lo_ = mid
                    else:
                        hi_ = mid
                bank_mag = 0.5 * (lo_ + hi_)
        # bank reversal: when the crossrange is past the deadband on the side the bank is driving it
        if cfg.reversals and bank_mag and h > cfg.bank_end_h and cfg.target is not None:
            # flying to a point: reverse when the heading error to the target leaves the deadband on
            # the side the bank is turning it (sigma > 0 turns clockwise, the error grows)
            dpsi = (y[5] - bearing(y[2], y[1], *np.radians(cfg.target)) + np.pi) % (2 * np.pi) - np.pi
            db = np.radians(cfg.heading_deadband) * (0.2 + 0.8 * min(V / cfg.v0, 1.0) ** 2)
            if (sign > 0 and dpsi > db) or (sign < 0 and dpsi < -db):
                sign = -sign
                n_rev += 1
        elif cfg.reversals and cfg.bank and h > cfg.bank_end_h:
            db = cfg.deadband_km * 1e3 * (0.25 + 0.75 * min(V / cfg.v0, 1.0))
            if (sign > 0 and cross < -db) or (sign < 0 and cross > db):
                sign = -sign
                n_rev += 1
        sig = sign * np.radians(bank_mag) if h > cfg.bank_end_h else 0.0
        dy, st = deriv(y, sig)
        T, rho, a, lam, c, qd = st["T"], st["rho"], st["a"], st["lam"], st["c"], st["qd"]
        M = V / a
        Kn = lam / L_ref
        mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
        Re = rho * V * L_ref / mu
        # heating at the reference radius (continuum correlation; transitional / free-molecular:
        # bridged to the free-molecular flux 0.5 rho V^3 x accommodation, which is the upper bound)
        q_cont = K_SG * np.sqrt(rho / cfg.R_nose) * V ** 3
        q_fm = 0.5 * rho * V ** 3 * 0.9
        w = 0.0 if Kn <= 1e-3 else (1.0 if Kn >= 10 else np.sin(np.pi * (3 / 8 + np.log10(Kn) / 8)) ** 2)
        q_s = (1 - w) * q_cont + w * min(q_fm, q_cont)
        T_w = (q_s / (cfg.emissivity * SIGMA)) ** 0.25
        regime = "free molecular" if Kn > 10 else ("transitional" if Kn > 1e-3 else
                                                    ("continuum, real gas" if M > 6 else "continuum"))
        for k, v_ in (("t", t), ("h", h), ("V", V), ("gamma", np.degrees(y[4])), ("s", down), ("cross", cross),
                      ("lat", np.degrees(y[2])), ("lon", np.degrees(y[1])), ("psi", np.degrees(y[5])),
                      ("bank", np.degrees(sig)), ("M", M), ("q", qd), ("Kn", Kn), ("Re", Re), ("CD", c["CD"]),
                      ("CL", c["CL"]), ("nload", np.hypot(st["D"], st["L"]) / (cfg.mass * G0)), ("q_stag", q_s),
                      ("T_stag", T_w), ("regime", regime),
                      ("alpha", np.degrees(y[6]) if PT is not None else cfg.aoa), ("alpha_cmd", flap["cmd"]),
                      ("flap_aft", flap["a"]), ("flap_fwd", flap["f"])):
            out[k].append(v_)
        if PT is not None:
            # flap commands: PD on the angle-of-attack error, differential about the mid fold,
            # rate- and travel-limited actuators
            flap["cmd"] = alpha_cmd(M)
            err = flap["cmd"] - np.degrees(y[6])
            adot = np.degrees(dy[6])
            if qd >= cfg.q_rcs:                           # integrate only while the flaps fly the ship
                flap["i"] = float(np.clip(flap["i"] + err * dt, -40.0 / max(cfg.pitch_ki, 1e-9),
                                          40.0 / max(cfg.pitch_ki, 1e-9)))   # anti-windup: +/-40 deg of flap
            u = cfg.pitch_kp * err - cfg.pitch_kd * adot + cfg.pitch_ki * flap["i"]
            for key, cmd in (("a", cfg.flap_mid + 0.5 * u), ("f", cfg.flap_mid - 0.5 * u)):
                cmd = float(np.clip(cmd, 0.0, 80.0))
                step = cfg.flap_rate * dt
                flap[key] = float(np.clip(cmd, flap[key] - step, flap[key] + step))
        # RK2 (Heun), bank and flaps held over the step
        y1 = y + dt * dy
        dy2, _ = deriv(y1, sig)
        y = y + 0.5 * dt * (dy + dy2)
        t += dt
    res = {k: (np.array(v) if k != "regime" else v) for k, v in out.items()}
    if cfg.target is not None:
        res["target_track"] = tuple(float(v) for v in track(*np.radians([cfg.target[1], cfg.target[0]])))
    res.update(flaps=flaps, panels=pan, S_ref=S_ref, cfg=asdict(cfg), x_cp=x_cp, reversals=n_rev,
               x_cg=(PT["x_cg"] if PT is not None else None))
    return res


def hinge_lines(S):
    """[(x0, x1, y, z)] of the four flap hinge lines (ship frame: x from the aft end, belly -y)."""
    from .vehicles.starship import ogive_radius
    out = []
    for (x0, x1, _, _), fwd in ((S.aft_flaps, False), (S.fwd_flaps, True)):
        for az in S.flap_azimuths:
            if fwd and S.fwd_flap_lee_shift:
                az = az - S.fwd_flap_lee_shift if np.cos(np.radians(az) - np.pi / 2) > 0 else az + S.fwd_flap_lee_shift
            rb = S.radius if not fwd else float(ogive_radius(0.5 * (x0 + x1) - S.barrel_length, S.radius,
                                                             S.nose_length))
            th = np.radians(az)
            out.append((S.x_aft + x0, S.x_aft + x1, rb * np.cos(th), rb * np.sin(th)))
    return out


def surface_heating(res, k=None, pan=None, hot_spots=True):
    """Heat flux and radiative-equilibrium temperature on every panel at history index k (default:
    peak stagnation heating): q = q_stag(R_nose) (cos t)^1.5 on windward panels, 3 % of it on the
    lee side (and as the floor where the windward incidence is grazing).

    hot_spots: the places the smooth map misses and flight footage shows burning (engineering
    factors, each an estimate):
      * crossflow over the belly's edges: the flow spilling around the chines keeps the heating up
        past where Newtonian incidence goes to zero (12 % of q_stag at grazing, gone by 20 deg lee)
      * flap hinges: gap and step heating along the roots, 2.5x the local flux within 0.8 m
        (Shuttle elevon-cove and gap data: 1.5-3x)
      * leeward vortex reattachment: twice the lee floor within 30 deg of the lee centreline
    Returns (q [W/m^2], T [K], k)."""
    if k is None:
        k = int(np.argmax(res["q_stag"]))
    pan = res["panels"] if pan is None else pan
    cfg = res["cfg"]
    al = np.radians(res["alpha"][k] if "alpha" in res and cfg.get("pitch") else cfg["aoa"])
    u = np.array([-np.cos(al), np.sin(al), 0.0])
    cos_t = -(pan["n"] @ u)
    q_s = res["q_stag"][k]
    q = np.maximum(q_s * np.clip(cos_t, 0, 1) ** 1.5, 0.03 * q_s)
    if hot_spots:
        c = pan["c"]
        q = np.maximum(q, q_s * 0.12 * np.clip(1.0 + cos_t / 0.34, 0.0, 1.0) * (cos_t <= 0.12))
        lee = c[:, 1] / np.maximum(np.hypot(c[:, 1], c[:, 2]), 1e-9) > np.cos(np.radians(30.0))
        q = np.where(lee & (cos_t < 0), np.maximum(q, 0.06 * q_s), q)
        S = pan.get("S")
        if S is not None:
            gap = np.zeros(len(q), bool)
            for x0, x1, yh, zh in hinge_lines(S):
                gap |= (c[:, 0] > x0 - 0.3) & (c[:, 0] < x1 + 0.3) & (np.hypot(c[:, 1] - yh, c[:, 2] - zh) < 0.8)
            q = np.where(gap, 2.5 * q, q)
    T = (q / (cfg["emissivity"] * SIGMA)) ** 0.25
    return q, T, k


# ------------------------------------------------------------------ report
def report(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
    CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "legend.frameon": False, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left"})
    t = res["t"]
    hk = res["h"] / 1e3
    fig, axs = plt.subplots(2, 4, figsize=(19, 8))
    # regime bands on the altitude-time plot
    reg = np.array(res["regime"])
    cols = {"free molecular": "#eef3fb", "transitional": "#fdf1e6", "continuum, real gas": "#fbeaea", "continuum": "#eefaf3"}
    ax = axs[0, 0]
    for name, col in cols.items():
        m = reg == name
        if m.any():
            ax.fill_between(t, 0, 130, where=m, color=col, step="mid", label=name)
    ax.plot(t, hk, color=CAT[0], lw=2)
    ax.set_ylim(0, 125)
    ax.set_title("Altitude [km] and flow regime")
    ax.legend(loc="upper right", fontsize=8)
    axs[0, 1].plot(res["V"] / 1e3, hk, color=CAT[0], lw=2)
    axs[0, 1].set_title("Altitude [km] vs speed [km/s]")
    axs[0, 1].invert_xaxis()
    axs[0, 2].plot(t, res["q_stag"] / 1e4, color=CAT[1], lw=2)
    axs[0, 2].set_title("Belly heat flux (reference radius) [W/cm^2]")
    axs[1, 0].plot(t, res["T_stag"], color=CAT[1], lw=2)
    axs[1, 0].set_title("Tile surface temperature, radiative equilibrium [K]")
    axs[1, 1].plot(t, res["nload"], color=CAT[2], lw=2)
    axs[1, 1].set_title("Aerodynamic load [g]")
    axs[1, 2].plot(t, res["q"] / 1e3, color=CAT[3], lw=2)
    axs[1, 2].set_title("Dynamic pressure [kPa]")
    for ax in axs.ravel():
        ax.set_xlabel("time since entry interface [s]" if ax is not axs[0, 1] else "speed [km/s]")
    # ground track (crossrange exaggerated) with the bank reversals, and the bank history
    ax = axs[0, 3]
    ax.plot(res["s"] / 1e3, res["cross"] / 1e3, color=CAT[0], lw=2)
    flips = np.flatnonzero(np.diff(np.sign(res["bank"])) != 0)
    flips = flips[(np.abs(res["bank"][flips]) > 0) & (np.abs(res["bank"][flips + 1]) > 0)]
    ax.plot(res["s"][flips] / 1e3, res["cross"][flips] / 1e3, "o", color=CAT[1], ms=5, label="bank reversal")
    if res.get("target_track"):
        ax.plot(res["target_track"][0] / 1e3, res["target_track"][1] / 1e3, "x", color=CAT[3], ms=9, mew=2,
                label="target")
    ax.set_title("Ground track: crossrange [km]")
    ax.set_xlabel("downrange [km]")
    if len(flips) or res.get("target_track"):
        ax.legend(loc="best", fontsize=8)
    ax = axs[1, 3]
    ax.plot(t, res["bank"], color=CAT[2], lw=2)
    ax.set_title("Bank angle [deg]")
    ax.set_xlabel("time since entry interface [s]")
    fig.suptitle(f"Starship entry from orbit: AoA {res['cfg']['aoa']:.0f} deg, bank {res['cfg']['bank']:.0f} deg, "
                 f"flaps {res['flaps'][0]:.0f}/{res['flaps'][2]:.0f} deg (engineering model)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reentry_trajectory.png"), dpi=150)
    plt.close(fig)
    if res["cfg"].get("pitch"):
        fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
        ax[0].plot(t, res["alpha_cmd"], color=MUTED, lw=1.2, ls="--", label="commanded")
        ax[0].plot(t, res["alpha"], color=CAT[0], lw=2, label="flown")
        ax[0].set_title("Angle of attack [deg]")
        ax[0].legend(fontsize=8)
        ax[1].plot(t, res["flap_aft"], color=CAT[1], lw=2, label="aft flaps")
        ax[1].plot(t, res["flap_fwd"], color=CAT[2], lw=2, label="forward flaps")
        ax[1].set_title("Flap fold [deg] (0 = flat out, 80 = folded to the belly)")
        ax[1].legend(fontsize=8)
        for a_ in ax:
            a_.set_xlabel("time since entry interface [s]")
        fig.suptitle(f"Pitch control by the flaps (centre of mass {res['x_cg']:.2f} m from the aft end)", x=0.01,
                     ha="left", fontsize=13, fontweight="bold", color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "reentry_pitch.png"), dpi=150)
        plt.close(fig)
    k = int(np.argmax(res["q_stag"]))
    summ = dict(peak_heating=dict(t_s=float(t[k]), altitude_km=float(hk[k]), speed_km_s=float(res["V"][k] / 1e3),
                                  mach=float(res["M"][k]), q_W_cm2=float(res["q_stag"][k] / 1e4),
                                  tile_T_K=float(res["T_stag"][k]), regime=res["regime"][k]),
                peak_load_g=float(res["nload"].max()), peak_q_kPa=float(res["q"].max() / 1e3),
                downrange_km=float(res["s"][-1] / 1e3), crossrange_km=float(res["cross"][-1] / 1e3),
                bank_reversals=int(res.get("reversals", 0)), duration_s=float(t[-1]),
                heat_load_MJ_m2=float(np.trapezoid(res["q_stag"], t) / 1e6),
                flaps_deg=list(res["flaps"]), x_cp_m=float(res["x_cp"]), ballistic_coefficient=float(res["cfg"]["mass"] / (np.mean(res["CD"][-20:]) * res["S_ref"])))
    summ.update(end_lat_deg=float(res["lat"][-1]), end_lon_deg=float(res["lon"][-1]),
                earth_rotation=bool(res["cfg"].get("rotate")))
    tg = res["cfg"].get("target")
    if tg:
        summ.update(target_deg=list(tg), miss_km=float(distance(*np.radians([res["lat"][-1], res["lon"][-1]]),
                                                                    *np.radians(tg)) / 1e3))
    with open(os.path.join(out, "reentry_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    np.savez_compressed(os.path.join(out, "reentry_history.npz"),
                        **{k_: np.asarray(v) for k_, v in res.items() if k_ not in ("panels", "cfg", "flaps", "regime")})
    return summ


def picture(res, path, width=1800, height=1000):
    """The ship coloured by the radiative-equilibrium tile temperature at peak heating: belly
    (windward) and side views, the flow arrow at the angle of attack."""
    import pyvista as pv
    pan = res["panels"]
    q, T, k = surface_heating(res)
    mesh = pv.PolyData(pan["verts"], np.column_stack([np.full(len(pan["faces"]), 3), pan["faces"]]).ravel())
    mesh.cell_data["T"] = T
    L = pan["length"]
    al = np.radians(res["cfg"]["aoa"])
    u = np.array([-np.cos(al), np.sin(al), 0.0])
    clim = [300, max(1800.0, float(T.max()))]
    pl = pv.Plotter(off_screen=True, window_size=(width, height), shape=(1, 2), border=False)
    for j, (title, eye) in enumerate((("windward (belly) side", np.array([0.0, -1.0, 0.25])),
                                      ("side view: belly at the bottom", np.array([0.0, -0.15, 1.0])))):
        pl.subplot(0, j)
        pl.set_background("#0b0d10")
        pl.add_mesh(mesh.copy(), scalars="T", cmap="inferno", clim=clim, show_scalar_bar=(j == 1),
                    scalar_bar_args=dict(title="Tile temperature [K]", color="white", vertical=True,
                                         position_x=0.86, position_y=0.2, height=0.6, fmt="%.0f"))
        if j == 1:
            c0 = np.array([0.55 * L, 0, 0]) - 22 * u
            pl.add_mesh(pv.Arrow(start=c0, direction=u, scale=14, tip_length=0.25, shaft_radius=0.04), color="#7fb8ff")
            pl.add_text("flow", position=(0.06, 0.12), viewport=True, font_size=11, color="#7fb8ff")
        ctr = np.array([0.5 * L, 0, 0])
        pl.camera_position = [ctr + 135 * eye / np.linalg.norm(eye), ctr, (0, 1, 0) if j == 1 else (0, 0, 1)]
        pl.add_text(title, position="lower_left", font_size=11, color="#c9d1d9")
    pl.subplot(0, 0)
    pl.add_text(f"Peak heating {res['t'][k]:.0f} s after entry: {res['h'][k] / 1e3:.0f} km, {res['V'][k] / 1e3:.2f} km/s, "
                f"{res['q_stag'][k] / 1e4:.0f} W/cm^2, tiles up to {T.max():.0f} K", position="upper_left",
                font_size=12, color="white")
    pl.screenshot(path)
    return path


def film(res, path, seconds=24.0, fps=30, width=1920, height=1080, progress=None):
    """The entry as a film: the ship (fixed in view, wind from the belly) with its tiles at their
    radiative-equilibrium temperature, a plasma sheath over the windward side whose brightness
    follows the heat flux, bloom, and a read-out of altitude, speed, Mach, heating, load and the
    flow regime with the trajectory so far."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mc
    import pyvista as pv
    import imageio.v2 as imageio
    from .hotstage_movie import bloom
    pan = res["panels"]
    cfg = res["cfg"]
    L = pan["length"]
    al = np.radians(cfg["aoa"])
    u = np.array([-np.cos(al), np.sin(al), 0.0])
    pitch = bool(cfg.get("pitch")) and "flap_aft" in res
    meshes = {}

    def mesh_for(k):
        """(panels, ship, sheath base points, normals) for frame k: with pitch control, the ship
        re-meshed at its flaps' folds (5 deg steps), so the film shows them move."""
        key = (0.0, 0.0)
        p_ = pan
        if pitch:
            key = (5.0 * round(float(res["flap_aft"][k]) / 5.0), 5.0 * round(float(res["flap_fwd"][k]) / 5.0))
        if key not in meshes:
            if pitch:
                p_ = _ship_panels((key[0], key[0], key[1], key[1]), h=cfg.get("panel_h", 0.3))
            fc = np.column_stack([np.full(len(p_["faces"]), 3), p_["faces"]]).ravel()
            sh = pv.PolyData(p_["verts"], fc).compute_normals(cell_normals=False, point_normals=True,
                                                              split_vertices=False, auto_orient_normals=False)
            # the detailed reference model when there is one (rocketcfd/refcad.py): drawn instead
            # of the panels, each vertex taking the temperature of its nearest panel
            from . import refcad
            ref = refcad.starship_mesh(0.0, (key[0], key[0], key[1], key[1]), verbose=False)
            near = None
            if ref is not None:
                from scipy.spatial import cKDTree
                near = cKDTree(p_["c"]).query(np.asarray(ref.points))[1]
            meshes[key] = (p_, sh, fc, ref, near)
        return meshes[key]
    plasma = mc.LinearSegmentedColormap.from_list("plasma_sheath", ["#000000", "#7a1f3d", "#ff5a36", "#ffb27a", "#fff0e0"])
    tile = "inferno"
    t_all, n_hist = res["t"], len(res["t"])
    nfr = int(seconds * fps)
    idx = np.unique(np.clip(np.round(np.linspace(0, n_hist - 1, nfr)).astype(int), 0, n_hist - 1))
    qmax = float(res["q_stag"].max())
    W3, H3 = width, height
    pl = pv.Plotter(off_screen=True, window_size=(W3, H3))
    pl.set_background("#010208", top="#0b1a3a")
    pl.enable_anti_aliasing("fxaa")
    pl.remove_all_lights()
    pl.add_light(pv.Light(position=(L, -80, 60), focal_point=(0.5 * L, 0, 0), intensity=0.5, color="#cfd8ff"))
    pl.add_light(pv.Light(light_type="headlight", intensity=0.55))
    ctr = np.array([0.46 * L, 0.0, 0.0])
    # side view from a little below the belly, the velocity pointing down the screen (the wind
    # coming up from below), as the ship falls belly first
    eye = ctr + 88.0 * np.array([-0.12, -0.62, 0.78])
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=None, bitrate=None,
                                ffmpeg_params=["-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p"])
    reg_col = {"free molecular": "#5b8def", "transitional": "#f2a600", "continuum, real gas": "#f47230",
               "continuum": "#00b894"}
    dpi = 100
    for fi, k in enumerate(idx):
        pan_k, ship_k, fc_k, ref_k, near_k = mesh_for(int(k))
        q, T, _ = surface_heating(res, int(k), pan=pan_k)
        if ref_k is not None:
            ship_a = ref_k.copy()
            ship_a.point_data["T"] = T[near_k]
        else:
            ship_a = ship_k.copy()
            ship_a.cell_data["T"] = T
        # the shock layer: an envelope over the windward side, ~1.2 m off the belly, at this
        # frame's angle of attack
        alk = np.radians(res["alpha"][k]) if pitch else al
        uk = np.array([-np.cos(alk), np.sin(alk), 0.0])
        nv = np.asarray(ship_k.point_data["Normals"])
        cos_v = np.clip(-(nv @ uk), 0, 1)
        sheath_a = pv.PolyData(np.asarray(ship_k.points) + nv * (0.4 + 1.4 * cos_v[:, None]), fc_k)
        glow = float(res["q_stag"][k]) / qmax
        pl.clear_actors()
        pl.add_mesh(ship_a, scalars="T", cmap=tile, clim=[250.0, 1800.0], smooth_shading=True, specular=0.2,
                    show_scalar_bar=False, render=False)
        if glow > 0.02:
            op = np.array([0.0, 0.03, 0.08, 0.16, 0.26]) * min(1.0, 1.6 * glow)
            sheath_a.point_data["s"] = (cos_v ** 1.2) * glow
            pl.add_mesh(sheath_a, scalars="s", cmap=plasma, clim=[0.0, 1.0], opacity=op, smooth_shading=True,
                        show_scalar_bar=False, render=False, lighting=False)
        pl.camera_position = [tuple(eye), tuple(ctr), tuple(u)]
        pl.camera.view_angle = 38.0
        pl.render()
        img = pl.screenshot(return_img=True)[:, :, :3]
        img = bloom(img, strength=0.8 + 0.6 * glow, threshold=0.45)
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        fig.figimage(img, 0, 0, origin="upper", zorder=-10)
        h_, V_, M_ = res["h"][k] / 1e3, res["V"][k], res["M"][k]
        rg = res["regime"][k]
        fig.text(0.02, 0.95, "Starship entry from orbit", color="#f0f0f0", fontsize=17, fontweight="bold")
        fig.text(0.02, 0.915, f"t + {t_all[k]:5.0f} s    altitude {h_:5.1f} km    {V_ / 1e3:5.2f} km/s    "
                              f"Mach {M_:4.1f}    load {res['nload'][k]:4.1f} g", color="#d0d0d0", fontsize=12,
                 family="monospace")
        fig.text(0.02, 0.882, f"belly heat flux {res['q_stag'][k] / 1e4:5.1f} W/cm²    tiles up to {T.max():5.0f} K",
                 color="#ffb27a", fontsize=12, family="monospace")
        fig.text(0.02, 0.849, f"flow: {rg}", color=reg_col.get(rg, "#d0d0d0"), fontsize=12, fontweight="bold")
        if pitch:
            fig.text(0.02, 0.816, f"angle of attack {res['alpha'][k]:5.1f}°  (commanded {res['alpha_cmd'][k]:4.1f}°)    "
                                  f"flaps: aft {res['flap_aft'][k]:4.1f}°  forward {res['flap_fwd'][k]:4.1f}° folded",
                     color="#9fd3ff", fontsize=12, family="monospace")
        fig.text(0.02, 0.025, f"engineering model: Newtonian / free-molecular panels, Sutton-Graves heating, tiles at "
                              f"radiative equilibrium; angle of attack {cfg['aoa']:.0f}°"
                              + (f" to {cfg['aoa_final']:.0f}° flown by the flaps" if pitch and cfg.get('aoa_final') else
                                 (" held by the flaps" if pitch else "")) + f", bank {cfg['bank']:.0f}°; "
                              "sheath brightness follows the heat flux (illustrative)", color="#8a8a8a", fontsize=9)
        ax = fig.add_axes([0.73, 0.12, 0.24, 0.18], facecolor=(0, 0, 0, 0.45))
        ax.plot(res["s"] / 1e3, res["h"] / 1e3, color="#555a62", lw=1)
        ax.plot(res["s"][:k + 1] / 1e3, res["h"][:k + 1] / 1e3, color="#ffb27a", lw=1.8)
        ax.plot([res["s"][k] / 1e3], [h_], "o", color="white", ms=4)
        ax.set_xlabel("downrange [km]", color="#9c9c9c", fontsize=8)
        ax.grid(True, color="#262a31", lw=0.6)
        ax.set_ylabel("altitude [km]", color="#9c9c9c", fontsize=8)
        ax.tick_params(colors="#9c9c9c", labelsize=7)
        for s_ in ax.spines.values():
            s_.set_color("#30343a")
        # ground track: where it is over the Earth, the target, the bank (reversals show as the turns)
        if "lon" in res:
            gx = fig.add_axes([0.73, 0.39, 0.205, 0.16], facecolor=(0, 0, 0, 0.45))
            gx.plot(res["lon"], res["lat"], color="#555a62", lw=1)
            gx.plot(res["lon"][:k + 1], res["lat"][:k + 1], color="#9fd3ff", lw=1.8)
            gx.plot([res["lon"][k]], [res["lat"][k]], "o", color="white", ms=4)
            if cfg.get("target"):
                gx.plot([cfg["target"][1]], [cfg["target"][0]], "x", color="#f2a600", ms=8, mew=2)
            gx.set_xlabel("longitude [deg]", color="#9c9c9c", fontsize=8)
            gx.set_ylabel("latitude [deg]", color="#9c9c9c", fontsize=8)
            gx.tick_params(colors="#9c9c9c", labelsize=7)
            gx.set_title(f"ground track    bank {res['bank'][k]:+4.0f}°", color="#c8c8c8", fontsize=9, loc="left")
            gx.grid(True, color="#262a31", lw=0.6)
            for s_ in gx.spines.values():
                s_.set_color("#30343a")
        cax = fig.add_axes([0.955, 0.4, 0.01, 0.4])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=mc.Normalize(250, 1800), cmap=tile), cax=cax)
        cb.ax.tick_params(colors="#c8c8c8", labelsize=8)
        cb.set_label("tile temperature [K]", color="#c8c8c8", fontsize=9)
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:height, :width, :3].copy())
        plt.close(fig)
        if progress:
            progress(fi + 1, len(idx))
    writer.close()
    pl.close()
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = EntryConfig()
    ap.add_argument("--h0", type=float, default=d.h0)
    ap.add_argument("--v0", type=float, default=None,
                    help="entry speed relative to the air [m/s] (default 7600; with --rotate, from 7820 m/s inertial)")
    ap.add_argument("--gamma0", type=float, default=d.gamma0, help="entry flight-path angle [deg]")
    ap.add_argument("--mass", type=float, default=d.mass)
    ap.add_argument("--aoa", type=float, default=d.aoa)
    ap.add_argument("--bank", type=float, default=d.bank)
    ap.add_argument("--flaps", type=float, nargs=4, default=None, help="aft 90, aft 270, fwd 90, fwd 270 [deg]")
    ap.add_argument("--dt", type=float, default=d.dt)
    ap.add_argument("--panel-h", type=float, default=d.panel_h, help="surface mesh spacing [m]")
    ap.add_argument("--flap-authority", action="store_true", help="also tabulate the centre of pressure vs flaps")
    ap.add_argument("--pitch", action="store_true",
                    help="pitch dynamics: the flaps hold the angle of attack (PD control, 20 deg/s actuators)")
    ap.add_argument("--aoa-final", type=float, default=None,
                    help="with --pitch: angle of attack commanded below Mach 3 (blended in from Mach 8)")
    ap.add_argument("--cfd-table", default=None,
                    help="reentry_aero.csv from cases/reentry_aero_table.py: CFD aerodynamics below its top Mach")
    ap.add_argument("--target-range", type=float, default=None,
                    help="downrange to land at [km]: finds the bank angle (replaces --bank)")
    ap.add_argument("--rotate", action="store_true",
                    help="rotating Earth: Coriolis and centrifugal terms; --v0 is then the speed relative to the air")
    ap.add_argument("--v-inertial", type=float, default=None,
                    help="entry speed in the inertial frame [m/s]: sets --v0 from the Earth's rotation")
    ap.add_argument("--lat0", type=float, default=d.lat0, help="entry latitude [deg]")
    ap.add_argument("--heading0", type=float, default=None,
                    help="entry heading [deg from north]: 90 = east (default; with --target, aimed at the target)")
    ap.add_argument("--lon0", type=float, default=d.lon0, help="entry longitude [deg]")
    ap.add_argument("--target", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
                    help="fly to this point [deg]: heading-error bank reversals, bank magnitude found (replaces --bank)")
    ap.add_argument("--guidance", choices=["constant", "replan"], default="constant",
                    help="with --target: hold the bank magnitude, or re-plan it every 30 s (predictor-corrector "
                         "with lift / drag estimated from the accelerations)")
    ap.add_argument("--dispersions", type=int, default=0, metavar="N",
                    help="also N flights with density / lift / drag / mass dispersed (reentry_dispersions.png)")
    ap.add_argument("--film", action="store_true", help="also make reentry_film.mp4 (a minute or two)")
    ap.add_argument("--film-seconds", type=float, default=24.0)
    ap.add_argument("--out", default="results/reentry_orbit")
    a = ap.parse_args(argv)
    if a.heading0 is None:
        a.heading0 = d.heading0 if not a.target else float(np.degrees(bearing(
            np.radians(a.lat0), np.radians(a.lon0), *np.radians(a.target))) % 360.0)
    if a.rotate and a.v0 is None and not a.v_inertial:
        a.v_inertial = 7820.0
    if a.v_inertial:
        a.v0 = entry_speed(a.v_inertial, a.lat0, a.heading0, a.h0)
        print(f"entry speed relative to the air {a.v0:.0f} m/s (inertial {a.v_inertial:.0f} m/s)")
    if a.v0 is None:
        a.v0 = d.v0
    cfg = EntryConfig(h0=a.h0, v0=a.v0, rotate=a.rotate, lat0=a.lat0, heading0=a.heading0, lon0=a.lon0, gamma0=a.gamma0, mass=a.mass, aoa=a.aoa, bank=a.bank,
                      flaps=tuple(a.flaps) if a.flaps else None, dt=a.dt, panel_h=a.panel_h,
                      cfd_table=a.cfd_table, pitch=a.pitch, aoa_final=a.aoa_final)
    if a.target:
        import dataclasses
        b, _, miss = target_point(cfg, a.target)
        cfg = dataclasses.replace(cfg, bank=b, target=tuple(a.target), guidance=a.guidance)
        print(f"bank {b:.1f} deg flies to {a.target[0]:.2f}, {a.target[1]:.2f}: ends {miss:.1f} km from it "
              f"(at {cfg.h_end / 1e3:.0f} km altitude)")
        if miss > 25.0:
            print("  the target is outside the crossrange this entry can steer: aim the entry at it "
                  "(leave out --heading0) or start closer")
    elif a.target_range:
        import dataclasses
        b, _ = target_range(cfg, a.target_range)
        cfg = dataclasses.replace(cfg, bank=b)
        print(f"bank {b:.1f} deg lands the entry {a.target_range:.0f} km downrange")
    res = fly(cfg)
    summ = report(res, a.out)
    if a.flap_authority:
        tab = flap_authority(cfg.aoa, h=cfg.panel_h)
        np.savetxt(os.path.join(a.out, "flap_authority.csv"), tab, delimiter=",", fmt="%.4f",
                   header="aft_deg,fwd_deg,x_cp_m,CD,CL", comments="")
    try:
        picture(res, os.path.join(a.out, "reentry_tiles.png"))
    except Exception as e:                                   # noqa: BLE001
        print("picture skipped:", e)
    if a.dispersions:
        print(f"{a.dispersions} dispersed flights (density 15 %, lift 10 %, drag 5 %, mass 3 %, 1-sigma; "
              f"guidance: {cfg.guidance})")
        ds = dispersion_report(cfg, dispersions(cfg, a.dispersions), a.out)
        print(f"dispersions: miss median {ds['miss_km_median']:.0f} km, 90 % within {ds['miss_km_p90']:.0f} km; "
              f"peak heating {ds['peak_heating_W_cm2'][0]:.0f}-{ds['peak_heating_W_cm2'][2]:.0f} W/cm^2; "
              f"{ds['range_vs_lift_drag_km_per_10pct']:+.0f} km of range per +10 % L/D, "
              f"{ds['range_vs_density_km_per_10pct']:+.0f} km per +10 % density")
    if a.film:
        film(res, os.path.join(a.out, "reentry_film.mp4"), seconds=a.film_seconds,
             progress=lambda i, n: print(f"frame {i}/{n}", flush=True) if i % 60 == 0 or i == n else None)
        print(f"wrote {os.path.join(a.out, 'reentry_film.mp4')}")
    ph = summ["peak_heating"]
    print(f"peak heating {ph['q_W_cm2']:.0f} W/cm^2 at {ph['altitude_km']:.0f} km, {ph['speed_km_s']:.2f} km/s "
          f"(Mach {ph['mach']:.0f}, {ph['regime']}); tile ~{ph['tile_T_K']:.0f} K; peak load {summ['peak_load_g']:.1f} g; "
          f"downrange {summ['downrange_km']:.0f} km in {summ['duration_s']:.0f} s")
    print(f"wrote {a.out}: reentry_trajectory.png, reentry_tiles.png, reentry_summary.json")
    return summ


if __name__ == "__main__":
    main()
