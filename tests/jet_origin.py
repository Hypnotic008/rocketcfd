"""Each hot-staging plume starts in the solid cells just inside its own Raptor bell.

  python tests/jet_origin.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rocketcfd import Solver, engines as EN
from rocketcfd.vehicles.starship import StarshipParams, starship_sdf, engine_frames


def main():
    S = StarshipParams(sep_gap=3.0)
    jets = []
    for fr in engine_frames(S):
        spec = EN.RAPTOR3_SL if fr["kind"] == "sea level" else EN.RAPTOR3_VAC
        jets.append(EN.jet(spec, fr["exit"], fr["dir"], p_amb=10.0))
    h = 0.20
    s = Solver((70.0, -5.5, -5.5), (78.5, 5.5, 5.5), h,
               dict(rho=0.02, u=-800.0, v=0.0, w=0.0, p=10.0),
               sdf=lambda X, Y, Z: starship_sdf(X, Y, Z, S),
               jets=jets, cfl=0.4, verbose=False, backend="warp")
    ok = True
    for fr, n, jt in zip(engine_frames(S), s.jet_cells, jets):
        c = np.asarray(fr["exit"], float)
        print(f"{fr['kind']:9s} exit x={c[0]:.2f} r={fr['exit_r']:.2f} cells {n}")
        ok &= n >= 4
        # the exit is recessed inside the skirt, and the imposed cells stay on that exit
        ok &= S.x_ship_aft < c[0] < S.x_ship_aft + 0.4
    # a recorded patch finer than the base grid must win in the exported volume
    from rocketcfd.vdb_export import resample_uniform
    x = np.linspace(72.0, 74.0, 5)
    y = np.linspace(-1.0, 1.0, 5)
    z = np.linspace(-1.0, 1.0, 5)
    base = dict(rho=np.ones((5, 5, 5), np.float32), u=np.zeros((5, 5, 5), np.float32),
                v=np.zeros((5, 5, 5), np.float32), w=np.zeros((5, 5, 5), np.float32),
                p=np.full((5, 5, 5), 10.0, np.float32), _gamma=1.4, _patches=[])
    px = np.linspace(72.4, 72.8, 5)
    fine = np.full((5, 5, 5), 7.0, np.float32)
    base["_patches"] = [dict(fields=dict(rho=fine, u=fine * 0, v=fine * 0, w=fine * 0, p=fine),
                             x=px, y=y, z=z, h=0.1)]
    uni, _, origin = resample_uniform(base, x, y, z, max_dim=21)
    # a sample inside the patch should carry the fine density, not the base value 1
    ix = int(round((72.6 - origin[0]) / ((74.0 - 72.0) / 20)))
    iy = iz = 10
    got = float(uni["rho"][ix, iy, iz])
    print(f"patch overwrite rho {got:.2f} (expect 7)")
    ok &= abs(got - 7.0) < 0.2
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
