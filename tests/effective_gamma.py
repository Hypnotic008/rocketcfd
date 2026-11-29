"""Effective gamma (Solver(gamma=...), cases/starship_reentry.py --gamma) for a dissociating shock
layer: the bow-shock stand-off scales with the density ratio across the shock,
eps = ((g - 1) M^2 + 2) / ((g + 1) M^2) (Lobb; Hayes & Probstein), so at Mach 15 a gamma-1.2 gas
stands its shock off a cylinder ~0.55x as far as gamma 1.4. Equilibrium air at Mach 15-25 has
eps ~0.06-0.08, which gamma ~1.12-1.17 reproduces (gamma 1.4: 0.17).

Explicit local time stepping: the implicit solver diverges for gamma 1.2 at Mach 15
(cases/starship_reentry.py switches to explicit below gamma 1.35).

  python tests/effective_gamma.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np


def standoff(M, G, h=0.02):
    from rocketcfd import Solver
    from rocketcfd.grid import axis_faces
    faces = [axis_faces(-2.0, 1.5, 4 * h, [(-1.0, 0.6, h)], 1.08),
             axis_faces(-3.0, 3.0, 4 * h, [(-1.6, 1.6, h)], 1.08), np.array([0.0, h])]
    sdf = lambda X, Y, Z: np.sqrt(X ** 2 + Y ** 2) - 0.5
    s = Solver(None, None, None, dict(rho=G, u=M, v=0.0, w=0.0, p=1.0), sdf=sdf, faces=faces, gamma=G,
               bcs={(2, 0): "periodic", (2, 1): "periodic"}, verbose=False)
    s.run(6000, chunk=1000, first_order_steps=300, steady=True, local_dt=True)
    f = s.fields()
    j = np.argmin(np.abs(f["y"]))
    x, p = f["x"], f["p"][:, j, 0]
    i_sh = np.flatnonzero((x < -0.5) & (p > 1.5))[0]
    return -0.5 - x[i_sh]


def eps(M, G):
    return ((G - 1) * M * M + 2) / ((G + 1) * M * M)


def main(verbose=True, M=15.0):
    d14 = standoff(M, 1.4)
    d12 = standoff(M, 1.2)
    ratio, want = d12 / d14, eps(M, 1.2) / eps(M, 1.4)
    ok = abs(ratio / want - 1) < 0.15
    if verbose:
        print(f"Mach {M:g} cylinder: stand-off gamma 1.4 {d14:.4f} m, gamma 1.2 {d12:.4f} m; ratio {ratio:.3f} vs "
              f"density-ratio scaling {want:.3f} ({100 * (ratio / want - 1):+.1f} %)")
    return ok, ratio, want


if __name__ == "__main__":
    ok = main()[0]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
