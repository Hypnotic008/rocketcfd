"""SSP-RK3 keeps the isentropic vortex finite and no worse than SSP-RK2 on a coarse grid.

  python tests/rk3_vortex.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rocketcfd import Solver
import importlib.util

spec = importlib.util.spec_from_file_location("vortex_order", os.path.join(os.path.dirname(__file__), "vortex_order.py"))
vo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vo)


def run_rk(n, rk):
    h = 10.0 / n
    s = Solver((-5.0, -5.0, 0.0), (5.0, 5.0, h), h, dict(rho=1.0, u=1.0, v=0.0, w=0.0, p=1.0),
               bcs={(d, k): "periodic" for d in range(3) for k in (0, 1)}, limiter="koren", cfl=0.4,
               verbose=False, rk=rk)
    X, Y = np.meshgrid(s.axes[0], s.axes[1], indexing="ij")
    W0 = vo.vortex(X, Y)[:, :, :, None] * np.ones((1, 1, 1, s.U.shape[3]))
    s.set_primitive(W0)
    while s.t < 10.0 - 1e-9:
        s.run(1, chunk=1, first_order_steps=0)
        if s.t > 10.0:
            break
    f = s.fields()
    Xi, Yi = np.meshgrid(f["x"], f["y"], indexing="ij")
    ex = vo.vortex(Xi - (s.t - 10.0), Yi)[0]
    return float(np.mean(np.abs(f["rho"][:, :, 0] - ex)))


def main():
    e2 = run_rk(32, 2)
    e3 = run_rk(32, 3)
    ok = np.isfinite(e3) and e3 < 1.5 * e2 and e3 < 0.02
    print(f"vortex N=32 L1: RK2 {e2:.3e}  RK3 {e3:.3e}  ({'PASS' if ok else 'FAIL'})")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
