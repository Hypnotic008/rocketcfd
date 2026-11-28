"""PatchGrid(share_stage=True): grids sharing one RK stage copy and one residual buffer give the
same flow as separate buffers (bit for bit), with less memory. Time-accurate explicit steps on a
Mach 3 sphere with two levels of patches, a nozzle jet included.

  python tests/share_stage.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch


def build(share):
    from rocketcfd.grid import Zone, stretched_faces
    from rocketcfd.patches import PatchGrid, wall_patches
    fs = dict(rho=0.1, u=900.0, v=0.0, w=0.0, p=8000.0)
    sdf = lambda X, Y, Z: np.sqrt(X * X + Y * Y + Z * Z) - 1.0
    faces = stretched_faces((-4, -3, -3), (6, 3, 3), 0.4, [Zone((-2, -2, -2), (2, 2, 2), 0.2, "s")], growth=1.15)
    p1 = wall_patches(faces, 0.1, 0.5, sdf=sdf, box=(16, 16, 16), verbose=False)
    p2 = wall_patches(faces, 0.05, 0.15, sdf=sdf, box=(16, 16, 16), verbose=False,
                      region=((-1.4, -1.4, -1.4), (0.0, 1.4, 1.4)))
    jets = [dict(center=(1.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.3, mach=2.0, p=40000.0, T=900.0)]
    return PatchGrid(faces, p1 + p2, fs, sdf=sdf, cfl=0.5, jets=jets, verbose=False, share_stage=share)


def mem(r):
    seen, tot = set(), 0
    def add(x):
        nonlocal tot
        k = x.untyped_storage().data_ptr()
        if k not in seen:
            seen.add(k)
            tot += x.untyped_storage().nbytes()
    for g in r.grids:
        for v in vars(g).values():
            if isinstance(v, torch.Tensor):
                add(v)
    for lst in (r.gather, r.restrict):
        for D in lst:
            if D:
                for v in D.values():
                    if isinstance(v, torch.Tensor):
                        add(v)
    for v in r.bufs.values():
        add(v)
    return tot


def main(steps=60):
    out = {}
    for share in (False, True):
        torch.manual_seed(0)
        r = build(share)
        r.run_explicit(steps, chunk=steps, time_accurate=True, first_order_steps=10)
        out[share] = ([g.U.clone() for g in r.grids], mem(r), sum(int(np.prod(g.n)) for g in r.grids), len(r.grids))
    diff = max(float((a - b).abs().max() / (a.abs().max() + 1e-30)) for a, b in zip(out[False][0], out[True][0]))
    m0, m1, cells, ng = out[False][1], out[True][1], out[False][2], out[False][3]
    print(f"{ng} grids, {cells/1e3:.0f} k cells: largest relative difference after {steps} steps {diff:.2e}; "
          f"memory {m0/cells:.0f} -> {m1/cells:.0f} B per cell ({100 * (1 - m1 / m0):.0f} % less)")
    ok = diff == 0.0 and m1 < 0.85 * m0
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
