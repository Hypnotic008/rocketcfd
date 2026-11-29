"""Hot-staging films, smoke test: a tiny CPU run (1 m cells, ~0.5 ms), then a small still in every
plume mode and camera (speed, temperature, glow, lava, streams, air; cutaway, outside, stack) and
the side-by-side comparison. Fails on any exception or a blank (all-dark) frame.

  python tests/films_smoke.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def main(verbose=True):
    import imageio.v2 as imageio
    tmp = tempfile.mkdtemp(prefix="films_")
    run = os.path.join(tmp, "hs")
    cmd = [sys.executable, os.path.join(ROOT, "cases", "hot_staging.py"), "--h", "1.0", "--ring-h", "0.25",
           "--wall-h", "0.125", "--wall-shell", "0.3", "--time", "0.0005", "--ignition", "0.0003", "--vac-delay", "0.0001",
           "--snapshots", "3", "--snap-volume", "2", "--fins", "none", "--out", run]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        return False, []
    from rocketcfd.hotstage_movie import render_hotstage, render_compare
    results = []
    combos = [("speed", "cutaway"), ("temperature", "outside"), ("glow", "cutaway"), ("lava", "cutaway"),
              ("streams", "cutaway"), ("air", "stack"), ("lava", "stack")]
    for plume, cam in combos:
        out = os.path.join(tmp, f"{plume}_{cam}.png")
        try:
            render_hotstage(run, out, camera=cam, plume=plume, width=640, height=360, still_frame=2)
            im = imageio.imread(out)
            ok = im.mean() > 3.0
        except Exception as e:                              # noqa: BLE001
            ok, im = False, None
            print(f"{plume}/{cam}: {type(e).__name__}: {e}")
        results.append((f"{plume}/{cam}", ok))
    try:
        out = os.path.join(tmp, "compare.png")
        render_compare([run, run], out, still_frame=2, plume="lava")
        results.append(("compare", imageio.imread(out).mean() > 3.0))
    except Exception as e:                                  # noqa: BLE001
        print("compare:", type(e).__name__, e)
        results.append(("compare", False))
    if verbose:
        print("  ".join(f"{n} {'ok' if o else 'FAILED'}" for n, o in results))
    return all(o for _, o in results), results


if __name__ == "__main__":
    ok = main()[0]
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
