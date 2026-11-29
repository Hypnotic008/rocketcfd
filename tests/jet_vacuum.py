"""A Raptor-like jet lighting into 65 km air (exit / ambient pressure ~1.2e4) onto a plate:

  1. the time step counts the exhaust's own wave speed (the jet cells are solid, so the fluid
     cells alone gave the ambient's ~5x too long step on the first steps after ignition):
     no cell goes to negative density or pressure in the first steps (no caps);
  2. with the state caps (total enthalpy 1.3x the jet's, speed, temperature) the near-vacuum
     cells behind the lip, drained to the density floor, no longer run away: the time step
     stays near the jet's own limit, and once the start-up transient has passed almost no gas
     carries more total enthalpy than the engine supplies.

  python tests/jet_vacuum.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch


def setup(h=0.15, caps=False, wall=True, cfl=0.5):
    from rocketcfd import Solver, atmosphere
    T, p, rho, a = atmosphere(65000.0)
    fs = dict(rho=rho, u=0.0, v=0.0, w=0.0, p=p)
    R = 0.65

    def body(X, Y, Z):
        r = np.sqrt(Y * Y + Z * Z)
        d = np.maximum(np.maximum(r - 0.8, -1.5 - X), X)
        if wall:
            d = np.minimum(d, np.maximum(np.abs(X - 3.2) - 0.2, r - 3.0))
        return d
    Te, Ve, pe, Rx = 1891.0, 3306.0, 130e3, 8.314 / 0.0226
    jet = dict(center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=R, mach=Ve / np.sqrt(1.4 * Rx * Te),
               p=pe, T=Te, R=Rx, lip=True, area=np.pi * R * R)
    s = Solver((-0.45, -3.6, -3.6), (4.95, 3.6, 3.6), h, fs, sdf=body, verbose=False, cfl=cfl, jets=[jet])
    h0j = 3.5 * Rx * Te + 0.5 * Ve ** 2
    if caps:
        s.set_state_caps(T_max=15000.0, V_max=6000.0, H_max=1.3 * h0j)
    return s, h0j


def state(s, h0j):
    U = s.U.double()
    r = U[0]
    V2 = (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / r.clamp_min(1e-30) ** 2
    p = 0.4 * (U[4] - 0.5 * r * V2)
    fl = torch.as_tensor(np.asarray(s.fluid))
    return r, p, (3.5 * p / r.clamp_min(1e-30) + 0.5 * V2) / h0j, fl


def main(verbose=True, cfl=0.5):
    s, h0j = setup(cfl=cfl)
    neg = 0
    for _ in range(40):
        s.run(1, chunk=1, first_order_steps=50, steady=False)
        r, p, _, fl = state(s, h0j)
        neg = max(neg, int((fl & ((r <= 0) | (p <= 0))).sum()))
    s, h0j = setup(caps=True, cfl=cfl)
    dt_jet = float(s.cfl / s._jet_rate)
    dts = []
    while s.t < 4.5e-3:
        t0 = s.t
        s.run(40, chunk=40, first_order_steps=50, steady=False)
        dts.append((s.t - t0) / 40)
    r, p, ratio, fl = state(s, h0j)
    dense = fl & (r > 5e-3)
    frac = float((ratio[dense] > 1.1).float().mean())
    ok = neg == 0 and min(dts) > 0.5 * dt_jet and frac < 0.05
    if verbose:
        print(f"no caps, first 40 steps: {neg} cells with negative density / pressure; with caps: time step "
              f"{min(dts):.2e}..{max(dts):.2e} s (jet limit {dt_jet:.2e} s), at {s.t * 1e3:.1f} ms "
              f"{100 * frac:.1f} % of the gas above 1.1x the jet's total enthalpy (max {float(ratio[dense].max()):.2f}x)")
    return ok, neg, min(dts) / dt_jet, frac


if __name__ == "__main__":
    ok = main(cfl=float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)[0]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
