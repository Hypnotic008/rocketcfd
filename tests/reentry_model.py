"""Orbital re-entry engineering model (rocketcfd.reentry) against textbook limits:
  * Newtonian sphere: CD = Cp_max / 2 (continuum, Kn -> 0)
  * free-molecular sphere, diffuse: CD = 2 + ... -> ~2.1 at speed ratio ~20 (Kn -> infinity)
  * Allen-Eggers ballistic entry: peak deceleration V0^2 |sin g| / (2 e H g0) for a steep entry
    with no lift (bank 90 deg puts the lift out of the trajectory plane)
  * the default Starship entry: peak heating between 50 and 80 km, tiles 1300-2000 K

  python tests/reentry_model.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np


def sphere_panels(R=1.0, n=120):
    import pyvista as pv
    m = pv.Sphere(radius=R, theta_resolution=n, phi_resolution=n).triangulate().compute_normals(cell_normals=True, point_normals=False)
    f = m.faces.reshape(-1, 4)[:, 1:]
    v = m.points
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    A = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(2 * A[:, None], 1e-12)
    cen = (a + b + c) / 3
    if np.mean(np.sum(nrm * cen, axis=1)) < 0:
        nrm = -nrm
    k = A > 0
    return dict(c=cen[k], n=nrm[k], A=A[k], length=2 * R)


def main(verbose=True):
    from rocketcfd import reentry as R
    ok = True
    sp = sphere_panels()
    S = np.pi
    # alpha = 0: flow along -x in aero_coefficients' convention, the sphere is symmetric
    c = R.aero_coefficients(sp, 0.0, 20.0, Kn=1e-5, S_ref=S, x_ref=0.0, gamma=1.4)
    want = R.cp_max(20.0, 1.4) / 2
    e1 = abs(c["CD"] / want - 1)
    ok &= e1 < 0.01
    cf = R.aero_coefficients(sp, 0.0, 20.0, Kn=100.0, S_ref=S, x_ref=0.0, gamma=1.4, T_inf=200.0, Tw=200.0)
    s = 20.0 * np.sqrt(0.7)
    from scipy.special import erf
    want_fm = ((2 * s * s + 1) / (np.sqrt(np.pi) * s ** 3) * np.exp(-s * s)
               + (4 * s ** 4 + 4 * s * s - 1) / (2 * s ** 4) * erf(s) + 2 * np.sqrt(np.pi) / (3 * s))
    e2 = abs(cf["CD"] / want_fm - 1)
    ok &= e2 < 0.01
    if verbose:
        print(f"Newtonian sphere CD {c['CD']:.4f} vs Cp_max/2 {want:.4f} ({100 * e1:.2f} %)")
        print(f"free-molecular sphere CD {cf['CD']:.4f} vs exact {want_fm:.4f} ({100 * e2:.2f} %)")
    # Allen-Eggers: steep ballistic entry
    cfg = R.EntryConfig(gamma0=-20.0, bank=90.0, bank_end_h=0.0, dt=0.05, h_end=10e3, panel_h=0.4)
    res = R.fly(cfg, verbose=False)
    # scale height of the real atmosphere where the deceleration peaks (Allen-Eggers takes it constant)
    hp = res["h"][int(np.argmax(res["nload"]))]
    H = 2000.0 / np.log(R.atmosphere_hi(hp - 1000.0)[2] / R.atmosphere_hi(hp + 1000.0)[2])
    n_ae = cfg.v0 ** 2 * np.sin(np.radians(20.0)) / (2 * np.e * H * R.G0)
    e3 = abs(res["nload"].max() / n_ae - 1)
    ok &= e3 < 0.08
    if verbose:
        print(f"steep ballistic entry: peak load {res['nload'].max():.1f} g at {hp / 1e3:.0f} km vs Allen-Eggers "
              f"{n_ae:.1f} g with the local scale height {H / 1e3:.2f} km ({100 * e3:.1f} %)")
    res = R.fly(R.EntryConfig(panel_h=0.4), verbose=False)
    k = int(np.argmax(res["q_stag"]))
    hk, Tk = res["h"][k] / 1e3, res["T_stag"][k]
    ok &= 50 < hk < 80 and 1300 < Tk < 2000
    if verbose:
        print(f"default entry: peak heating at {hk:.0f} km, tiles {Tk:.0f} K, {res['q_stag'][k] / 1e4:.0f} W/cm^2")
    # pitch control: the flaps fly a 65 -> 50 deg angle-of-attack schedule (PID, 20 deg/s actuators)
    rp = R.fly(R.EntryConfig(pitch=True, aoa_final=50.0, panel_h=0.4), verbose=False)
    sel = rp["q"] > 300
    perr = float(np.max(np.abs(rp["alpha"] - rp["alpha_cmd"])[sel]))
    ok &= perr < 1.5
    if verbose:
        print(f"pitch control: angle of attack within {perr:.2f} deg of the command (65 -> 50 deg schedule)")
    # geometry: with lift straight up over a still Earth the ship stays on its great circle from
    # any latitude and heading; over a rotating Earth Coriolis pulls it right in the north
    g0 = R.fly(R.EntryConfig(bank=0.0, lat0=26.0, heading0=120.0, panel_h=0.4), verbose=False)
    g1 = R.fly(R.EntryConfig(bank=0.0, lat0=26.0, heading0=120.0, rotate=True, panel_h=0.4,
                             v0=R.entry_speed(7820.0, 26.0, 120.0)), verbose=False)
    c0, c1 = float(abs(g0["cross"]).max() / 1e3), float(g1["cross"][-1] / 1e3)
    ok &= c0 < 1.0 and -300 < c1 < -10
    if verbose:
        print(f"great circle held to {c0:.2f} km from 26 N heading 120; rotating Earth: Coriolis drift {c1:.0f} km (right)")
    # flying to a point 4000 km away over the rotating Earth: heading-error bank reversals steer,
    # the bank magnitude closes the range
    tg = (-3.0, 36.0)
    aim = float(np.degrees(R.bearing(0.0, 0.0, *np.radians(tg))))
    _, _, miss = R.target_point(R.EntryConfig(rotate=True, heading0=aim, v0=R.entry_speed(7820.0, 0.0, aim),
                                              panel_h=0.4), tg, verbose=False)
    ok &= miss < 10.0
    if verbose:
        print(f"target point 4000 km downrange, rotating Earth: ends {miss:.1f} km from it")
    # predictor-corrector over a dispersed atmosphere and aerodynamics (denser air, less lift, more
    # drag, heavier than the guidance believes): the re-planned bank still reaches the target
    import dataclasses
    cg = R.EntryConfig(rotate=True, heading0=aim, v0=R.entry_speed(7820.0, 0.0, aim), target=tg, bank=53.0,
                       panel_h=0.4, guidance="replan")
    rg = R.fly(dataclasses.replace(cg, rho_scale=1.15, cl_scale=0.9, cd_scale=1.05, mass=cg.mass * 1.03,
                                   model_mass=cg.mass), verbose=False)
    miss_g = float(R.distance(*np.radians([rg["lat"][-1], rg["lon"][-1]]), *np.radians(tg)) / 1e3)
    ok &= miss_g < 10.0
    if verbose:
        print(f"re-planned bank, dispersed (density +15 %, lift -10 %, drag +5 %, mass +3 %): ends {miss_g:.1f} km "
              f"from the target")
    return bool(ok), (e1, e2, e3, hk, Tk)


if __name__ == "__main__":
    ok, _ = main()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
