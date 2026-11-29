"""Two-species gas (Solver(two_species=dict(gamma, R), tracer=True)): air and engine exhaust,
each cell's gamma and gas constant from its exhaust mass fraction.

  1. same gas: exhaust properties equal to air give the single-gas solution
  2. a moving air / exhaust interface at uniform pressure and velocity: conservative two-gas
     schemes make spurious pressure waves there (Abgrall 1996); measure them
  3. a shock tube with exhaust (gamma 1.2) driving into air: the shock speed matches the exact
     two-gas Riemann solution

  python tests/two_species.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch

NG = 2
GA, RA = 1.4, 287.05
GB, RB = 1.2, 8.314 / 0.0226


def tube(two, n=400, L=1.0, fs=None):
    from rocketcfd import Solver
    fs = fs or dict(rho=1.0, u=0.0, v=0.0, w=0.0, p=1e5)
    s = Solver((0.0, -0.5 * L / n, -0.5 * L / n), (L, 0.5 * L / n, 0.5 * L / n), L / n, fs, verbose=False,
               cfl=0.4, tracer=True, two_species=two,
               bcs={(1, 0): "periodic", (1, 1): "periodic", (2, 0): "periodic", (2, 1): "periodic"})
    return s


def set_state(s, rho, u, p, Y):
    """rho, u, p, Y: arrays along x (interior); gamma of each cell from Y."""
    if s.two_species:
        gb, rb = s.two_species["gamma"], s.two_species["R"]
        g = 1 + (Y * rb + (1 - Y) * RA) / (Y * rb / (gb - 1) + (1 - Y) * RA / (GA - 1))
    else:
        g = GA
    E = p / (g - 1) + 0.5 * rho * u * u
    with torch.no_grad():
        for c, a in ((0, rho), (1, rho * u), (4, E)):
            s.U[c, NG:-NG, :, :] = torch.as_tensor(a, dtype=s.U.dtype)[:, None, None]
        s.U[2:4] = 0.0
        s.Q_buf[NG:-NG] = torch.as_tensor(rho * Y, dtype=s.U.dtype)[:, None, None]
        s.U[:, :NG] = s.U[:, NG:NG + 1]
        s.U[:, -NG:] = s.U[:, -NG - 1:-NG]
        s.Q_buf[:NG] = s.Q_buf[NG:NG + 1]
        s.Q_buf[-NG:] = s.Q_buf[-NG - 1:-NG]
        if s.backend == "warp":
            s.U1.copy_(s.U)
            s.Q1_buf.copy_(s.Q_buf)


def pressure(s):
    s._wprim("U")
    return s.W_buf[4, NG:-NG, NG, NG].double().cpu().numpy(), s.W_buf[1, NG:-NG, NG, NG].double().cpu().numpy()


def main(verbose=True):
    ok = True
    n = 400
    x = (np.arange(n) + 0.5) / n
    # 1. same gas
    a, b = tube(None), tube(dict(gamma=GA, R=RA))
    for s in (a, b):
        set_state(s, np.where(x < 0.5, 1.0, 0.125), np.zeros(n), np.where(x < 0.5, 1e5, 1e4), np.where(x < 0.5, 1.0, 0.0))
        s.run(150, chunk=150, first_order_steps=0, steady=False)
    d1 = float((a.U - b.U).abs().max() / a.U.abs().max())
    ok &= d1 < 1e-5
    # 2. moving interface: exhaust (light) | air, u = 300 m/s, p = 1 bar, equal temperatures
    T0 = 1000.0
    s = tube(dict(gamma=GB, R=RB), fs=dict(rho=1e5 / (RA * T0), u=300.0, v=0.0, w=0.0, p=1e5))
    Y = np.where((x > 0.2) & (x < 0.45), 1.0, 0.0)
    rho = 1e5 / ((Y * RB + (1 - Y) * RA) * T0)
    set_state(s, rho, np.full(n, 300.0), np.full(n, 1e5), Y)
    s.run(300, chunk=300, first_order_steps=0, steady=False)
    p, u = pressure(s)
    dp = float(np.max(np.abs(p / 1e5 - 1)))
    du = float(np.max(np.abs(u / 300 - 1)))
    ok &= dp < 0.05
    # 3. shock tube, exhaust (10 bar, 1500 K) into air (1 bar, 300 K): shock position vs exact
    s = tube(dict(gamma=GB, R=RB))
    Y = np.where(x < 0.5, 1.0, 0.0)
    pL, TL, pR, TR = 1e6, 1500.0, 1e5, 300.0
    rho = np.where(x < 0.5, pL / (RB * TL), pR / (RA * TR))
    set_state(s, rho, np.zeros(n), np.where(x < 0.5, pL, pR), Y)
    t0 = s.t
    s.run(260, chunk=260, first_order_steps=0, steady=False)
    p, u = pressure(s)
    xs_num = x[np.flatnonzero(p > 1.5 * pR)[-1]]
    Ss = exact_shock_speed(pL, pL / (RB * TL), GB, pR, pR / (RA * TR), GA)
    xs_ex = 0.5 + Ss * (s.t - t0)
    e3 = abs(xs_num - xs_ex)
    ok &= e3 < 4.0 / n
    if verbose:
        print(f"same gas: max relative difference {d1:.1e}; moving interface: pressure {100 * dp:.2f} %, "
              f"velocity {100 * du:.2f} % off; exhaust-into-air shock tube: shock at {xs_num:.4f} vs exact "
              f"{xs_ex:.4f} ({e3 * n:.1f} cells)")
    return bool(ok), d1, dp, e3 * n


def exact_shock_speed(pL, rL, gL, pR, rR, gR):
    """Right-running shock speed of the two-gas Riemann problem (gas at rest both sides)."""
    from scipy.optimize import brentq
    aL, aR = np.sqrt(gL * pL / rL), np.sqrt(gR * pR / rR)

    def fK(p, pk, rk, gk, ak):
        if p > pk:
            A, B = 2 / ((gk + 1) * rk), (gk - 1) / (gk + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * ak / (gk - 1) * ((p / pk) ** ((gk - 1) / (2 * gk)) - 1)
    ps = brentq(lambda p: fK(p, pL, rL, gL, aL) + fK(p, pR, rR, gR, aR), 1e-3 * pR, 10 * pL)
    return aR * np.sqrt((gR + 1) / (2 * gR) * ps / pR + (gR - 1) / (2 * gR))


if __name__ == "__main__":
    ok = main()[0]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
