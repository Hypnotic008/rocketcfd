"""State caps (Solver.set_state_caps): a near-vacuum cell at the density floor with a lot of
energy (what a starting plume leaves in the thin air at 65 km) sets a time step ~100x too small;
with the temperature / speed caps the step is back near the undisturbed one, and the caps leave
an ordinary flow untouched.

  python tests/state_caps.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch


def main(verbose=True):
    from rocketcfd import Solver, atmosphere
    T, p, rho, a = atmosphere(65000.0)
    fs = dict(rho=rho, u=4.5 * a, v=0.0, w=0.0, p=p)

    def make():
        return Solver((0, 0, 0), (2.0, 1.0, 1.0), 0.05, fs, verbose=False, cfl=0.5)
    s = make()
    dt0 = float(s._stable_dt())
    # a runaway cell: density at the floor, energy of 1 kPa gas moving at 20 km/s
    i, j, k = 22, 12, 12
    r = 0.5 * s.rho_min
    with torch.no_grad():
        s.U[0, i, j, k] = r
        s.U[1, i, j, k] = r * 2e4
        s.U[4, i, j, k] = 1e3 / 0.4 + 0.5 * r * 4e8
    dt_bad = float(s._stable_dt())
    fc = s.fastest_cell()
    s.set_state_caps(T_max=15000.0, V_max=6000.0)
    dt_cap = float(s._stable_dt())
    # ordinary flow: identical with and without caps after some steps
    s1, s2 = make(), make()
    s2.set_state_caps(T_max=15000.0, V_max=6000.0)
    s1.run(30, chunk=30, steady=False)
    s2.run(30, chunk=30, steady=False)
    same = float((s1.U - s2.U).abs().max()) == 0.0
    # with the caps the worst cell moves at most V_max + c(T_max): the bound on the summed
    # directional rates is (V_max + 3 c_max) / h (what cases/hot_staging.py's estimate assumes)
    c_max = np.sqrt(1.4 * 287.05 * 15000.0)
    dt_bound = 0.5 * 0.05 / (6000.0 + 3 * c_max)
    ok = dt_bad < 0.05 * dt0 and dt_cap >= 0.99 * dt_bound and same and abs(fc["x"] - float(s.axes[0][i])) < 1e-6
    if verbose:
        print(f"time step: undisturbed {dt0:.2e} s, runaway cell {dt_bad:.2e} s "
              f"(cell found at x {fc['x']:.3f}, model T {fc['T']:.2e} K), with caps {dt_cap:.2e} s (bound {dt_bound:.2e} s); "
              f"ordinary flow unchanged by the caps: {same}")
    return ok, dt0, dt_bad, dt_cap


if __name__ == "__main__":
    ok = main()[0]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
