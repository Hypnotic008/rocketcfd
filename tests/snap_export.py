"""Snapshot ROI + derived fields, then VDB export of a tiny synthetic snapshot.

  python tests/snap_export.py
"""
import os
import sys
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rocketcfd import Solver
from rocketcfd.snapshots import SnapshotRecorder
from rocketcfd.vdb_export import export_frame


def main():
    h = 0.5
    sdf = lambda X, Y, Z: np.sqrt((X - 2.0) ** 2 + Y ** 2 + Z ** 2) - 0.9
    s = Solver((0, -2, -2), (4, 2, 2), h, dict(rho=1.0, u=10.0, v=0.0, w=0.0, p=1e5),
               sdf=sdf, verbose=False, cfl=0.4)
    s.run(3, chunk=3, first_order_steps=0)
    folder = tempfile.mkdtemp(prefix="snap_")
    rec = SnapshotRecorder(s, folder, q_inf=50.0, p_inf=1e5, region=((0, -2, -2), (4, 2, 2)),
                           half=2.0, volume_stride=1, roi=((0.5, -1.0, -1.0), (3.0, 1.0, 1.0)),
                           derived=True)
    rec.record(s.step_count, s.t)
    rec.close()
    snap = np.load(os.path.join(folder, "snapshots", "snap_0000.npz"))
    mesh = np.load(os.path.join(folder, "snapshots", "mesh.npz"))
    need = ["vol_rho", "vol_T", "vol_mach", "vol_vort", "vol_Q", "vol_grad_rho"]
    missing = [k for k in need if k not in snap.files]
    # ROI crop: recorded x should lie inside the box, and stride 1 keeps native spacing
    vx = mesh["vx"]
    inside = vx.min() >= 0.5 - 1e-4 and vx.max() <= 3.0 + 1e-4
    native = len(vx) >= 4
    vdb = os.path.join(folder, "frame.vdb")
    meta = export_frame(folder, vdb, index=0, max_dim=24, channels=["density", "mach", "vorticity"])
    ok = (not missing) and inside and native and os.path.exists(vdb) and meta["shape"][0] >= 2
    print(f"missing {missing or 'none'}; roi x [{vx.min():.2f}, {vx.max():.2f}] n={len(vx)}; "
          f"vdb {meta['shape']} ({'PASS' if ok else 'FAIL'})")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
