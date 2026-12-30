"""Pure-Python OpenVDB writer: Blender (or pyopenvdb) reads the values back.

  python tests/vdb_roundtrip.py
"""
import os
import sys
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rocketcfd.vdb import write_float_grid, write_volume_set


def main():
    arr = np.zeros((16, 16, 16), np.float32)
    arr[4:12, 4:12, 4:12] = 1.0
    arr[6, 6, 6] = 2.5
    folder = tempfile.mkdtemp(prefix="vdb_")
    path = os.path.join(folder, "density.vdb")
    write_float_grid(path, arr, voxel_size=0.5, origin=(1.0, 2.0, 3.0), name="density")
    ok = os.path.getsize(path) > 1000
    # Prefer Blender's pyopenvdb when the blender binary is present
    blender = os.environ.get("BLENDER") or os.path.expanduser("~/blender/blender")
    if os.path.exists(blender):
        import subprocess
        site = os.path.join(os.path.dirname(blender), "4.2/python/lib/python3.11/site-packages")
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "import pyopenvdb as vdb\n"
            "g = vdb.readAll(%r)[0][0]\n"
            "acc = g.getConstAccessor()\n"
            "assert g.name == 'density', g.name\n"
            "assert abs(acc.getValue((6,6,6)) - 2.5) < 1e-5, acc.getValue((6,6,6))\n"
            "assert abs(acc.getValue((4,4,4)) - 1.0) < 1e-5, acc.getValue((4,4,4))\n"
            "assert abs(acc.getValue((0,0,0))) < 1e-6\n"
            "print('READ_OK', g.activeVoxelCount())\n"
        ) % (site, path)
        r = subprocess.run([blender, "--background", "--python-expr", code], capture_output=True, text=True)
        ok = ok and r.returncode == 0 and "READ_OK" in r.stdout
        if not ok:
            print(r.stdout[-500:])
            print(r.stderr[-500:])
    print("PASS" if ok else "FAIL", path, os.path.getsize(path))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
