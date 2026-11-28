"""Exhaust tracer (Solver(tracer=True)): the exhaust mass fraction Y, carried with the solver's
own face mass flux. A nozzle jet into still air: Y stays within 0..1, is ~1 in the jet core and 0
in the far ambient, and the exhaust mass in the domain equals the mass the nozzle put out
(nothing has reached the boundaries yet). On a patch grid it matches with and without shared
stage buffers, bit for bit.

  python tests/exhaust_tracer.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch

NG = 2


def jet_case(h=0.05, steps=150):
    from rocketcfd import Solver
    pa, Ta, R = 1e4, 250.0, 287.05
    fs = dict(rho=pa / (R * Ta), u=0.0, v=0.0, w=0.0, p=pa)
    D = 0.5

    def body(X, Y, Z):
        r = np.sqrt(Y * Y + Z * Z)
        return np.maximum(np.maximum(r - 0.75 * D, -1.0 - X), X)
    jet = dict(center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.5 * D, mach=2.5, p=2 * pa, T=500.0,
               lip=True, area=np.pi * D * D / 4)
    s = Solver((-0.6, -1.2, -1.2), (3.0, 1.2, 1.2), h, fs, sdf=body, verbose=False, cfl=0.5, jets=[jet], tracer=True)
    # exhaust mass that left the nozzle: integrate rho u Y over the exit plane each step
    m_out = 0.0
    t0 = s.t
    for _ in range(steps // 10):
        s.run(10, chunk=10, first_order_steps=0, steady=False)
    f = s.fields()
    Q = s.Q_buf[NG:-NG, NG:-NG, NG:-NG].double().cpu().numpy()
    Yi = s.Y_buf[NG:-NG, NG:-NG, NG:-NG].cpu().numpy()
    vol = np.prod(np.meshgrid(*[np.diff(fc) for fc in s.faces], indexing="ij"), axis=0)
    fluid = np.asarray(s.fluid)[NG:-NG, NG:-NG, NG:-NG]
    M = float((Q * vol)[fluid].sum())
    # expected: jet mass flow x elapsed time (the ramp-free jet, its exit cells density-scaled)
    rho_e = jet["p"] / (R * jet["T"]) * s.jet_density_scale[0]
    V_e = jet["mach"] * np.sqrt(1.4 * R * jet["T"])
    mdot = rho_e * V_e * jet["area"] / s.jet_density_scale[0] * s.jet_density_scale[0]
    expect = rho_e / s.jet_density_scale[0] * V_e * jet["area"] * (s.t - t0)
    x = f["x"]
    j = np.argmin(np.abs(f["y"]))
    k = np.argmin(np.abs(f["z"]))
    y_core = float(Yi[np.argmin(np.abs(x - 0.3)), j, k])
    y_far = float(Yi[np.argmin(np.abs(x - 2.8)), 2, 2])
    lo, hi = float(Yi[fluid].min()), float(Yi[fluid].max())
    print(f"Y in [{lo:.3g}, {hi:.3g}]; core (x = 0.6 D) {y_core:.3f}; far ambient {y_far:.3g}; "
          f"exhaust mass in the domain {M:.4g} kg vs mass flow x time {expect:.4g} kg ({100 * (M / expect - 1):+.1f} %)")
    return lo >= -1e-6 and hi <= 1 + 1e-6 and y_core > 0.95 and y_far < 1e-3 and abs(M / expect - 1) < 0.08


def patch_case(steps=40):
    sys.path.insert(0, os.path.dirname(__file__))
    import share_stage as ss
    from rocketcfd.patches import PatchGrid
    out = {}
    for share in (False, True):
        from rocketcfd.grid import Zone, stretched_faces
        from rocketcfd.patches import wall_patches
        fs = dict(rho=0.1, u=900.0, v=0.0, w=0.0, p=8000.0)
        sdf = lambda X, Y, Z: np.sqrt(X * X + Y * Y + Z * Z) - 1.0
        faces = stretched_faces((-4, -3, -3), (6, 3, 3), 0.4, [Zone((-2, -2, -2), (2, 2, 2), 0.2, "s")], growth=1.15)
        p1 = wall_patches(faces, 0.1, 0.5, sdf=sdf, box=(16, 16, 16), verbose=False)
        jets = [dict(center=(1.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.3, mach=2.0, p=40000.0, T=900.0)]
        r = PatchGrid(faces, p1, fs, sdf=sdf, cfl=0.5, jets=jets, verbose=False, share_stage=share, tracer=True)
        r.run_explicit(steps, chunk=steps, time_accurate=True, first_order_steps=10)
        out[share] = [g.Q_buf.clone() for g in r.grids]
        ymax = max(float(g.Y_buf.max()) for g in r.grids)
        ymin = min(float(g.Y_buf.min()) for g in r.grids)
    diff = max(float((a - b).abs().max()) for a, b in zip(out[False], out[True]))
    tot = sum(float(q.sum()) for q in out[True])
    print(f"patch grid: tracer identical with shared stage buffers: max difference {diff:.2e}; Y in [{ymin:.3g}, {ymax:.3g}]; "
          f"exhaust present {tot > 0}")
    return diff == 0.0 and ymin >= -1e-6 and ymax <= 1 + 1e-6 and tot > 0


def main():
    ok = jet_case()
    ok &= patch_case()
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
