"""Plume impingement check: a Mach 3 nozzle jet (ideally expanded) hits a flat wall two exit
diameters downstream. Inside the jet's potential core the gas reaches the wall through a normal
plate shock, so the pressure at the centre of the wall is the jet's pitot pressure (Rayleigh
pitot formula); measured centre pressures for perpendicular impingement at small standoff sit
at 0.9-1.0 of it (Lamont & Hunt, J. Fluid Mech. 100, 1980; Henderson, Bleakney & Kawall, 2005).

This is the physics that sets the pressure on the hot stage's protection plates (the sea-level
Raptors sit ~1.2 exit diameters above the dome). Also run with the hot-staging engine options:
the exhaust kept off the nozzle rim and the density scaled for the rated mass flow (lip / area).

  python tests/jet_impingement.py                 # D = 0.5 m, 14 cells across the exit
  python tests/jet_impingement.py --h 0.025
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rocketcfd import Solver

G = 1.4


def pitot_ratio(M, g=G):
    """p02 / p1 behind a normal shock at Mach M (Rayleigh)."""
    a = ((g + 1) ** 2 * M * M / (4 * g * M * M - 2 * (g - 1))) ** (g / (g - 1))
    return a * (1 - g + 2 * g * M * M) / (g + 1)


def run(h=0.035, M=3.0, standoff=2.0, steps=1400, lip=True, verbose=True):
    pa, Ta, R = 1e4, 250.0, 287.05
    fs = dict(rho=pa / (R * Ta), u=0.0, v=0.0, w=0.0, p=pa)
    D = 0.5
    pe, Te = pa, 250.0                               # ideally expanded
    xw = standoff * D

    def body(X, Y, Z):
        r = np.sqrt(Y * Y + Z * Z)
        nozzle = np.maximum(np.maximum(r - 0.75 * D, -1.0 - X), X)          # thick tube, exit at x = 0
        wall = xw - X                                                        # solid for x > xw
        return np.minimum(nozzle, wall)
    jet = dict(center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.5 * D, mach=M, p=pe, T=Te)
    if lip:
        jet.update(lip=True, area=np.pi * D * D / 4)
    s = Solver((-0.6, -1.5, -1.5), (xw + 0.3, 1.5, 1.5), h, fs, sdf=body, verbose=False, cfl=0.6, jets=[jet])
    if verbose:
        print(f"{np.prod(s.n)/1e6:.2f} M cells, {s.jet_cells} jet cells (density x{s.jet_density_scale[0]:.3f}), "
              f"jet Mach {M}, wall at {standoff} D", flush=True)
    s.run(steps, chunk=200, first_order_steps=200, steady=True,
          report=(lambda sv: print(f"  step {sv.step_count}", flush=True) or False) if verbose else None)
    f = s.fields()
    j = np.argmin(np.abs(f["y"]))
    k = np.argmin(np.abs(f["z"]))
    x = f["x"]
    i = int(np.flatnonzero(x < xw)[-1])                  # last fluid cell before the wall
    # wall pressure at the centre: the average over the cells within D/8 of the axis
    Y, Z = np.meshgrid(f["y"], f["z"], indexing="ij")
    near = np.sqrt(Y * Y + Z * Z) < D / 8
    p_c = float(np.mean(f["p"][i][near]))
    p02 = pitot_ratio(M) * pe
    ratio = p_c / p02
    print(f"wall centre pressure {p_c/1e3:.1f} kPa, pitot of the jet {p02/1e3:.1f} kPa: ratio {ratio:.3f} "
          f"(measured 0.9-1.0)")
    return ratio


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h", type=float, default=0.035)
    ap.add_argument("--mach", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--no-lip", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.h, a.mach, steps=a.steps, lip=not a.no_lip)
    ok = 0.85 <= r <= 1.05
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
