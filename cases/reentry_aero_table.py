"""Aerodynamic table for the orbital-entry model from CFD: runs cases/starship_reentry.py at a set of
Mach numbers (and angles of attack) and writes reentry_aero.csv in rocketcfd.reentry's convention
(S_ref = 9 m x ship length, moments about 0.42 L, CN toward the lee), which
python -m rocketcfd.reentry --cfd-table uses where the CFD is valid (below the table's top Mach).

  python cases/reentry_aero_table.py --mach 3 5 8 --aoa 65 --h 0.4 --out results/reentry_table
  python cases/reentry_aero_table.py --mach 3 5 8 12 --gamma 1.2 --out results/reentry_table_g12
  python -m rocketcfd.reentry --cfd-table results/reentry_table/reentry_aero.csv

Each point is a steady implicit solution (5-30 min on a laptop GPU at h 0.4); a point that is
already in the folder (loads.json) is reused.
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np


def altitude_for(mach):
    """A plausible altitude on the entry for each Mach number (the nominal entry: Mach 22 at
    63 km, Mach 8 at ~47 km, Mach 3 at ~35 km)."""
    return float(np.interp(mach, [1.5, 3.0, 5.0, 8.0, 12.0, 20.0, 25.0], [28e3, 35e3, 41e3, 47e3, 53e3, 61e3, 66e3]))


def convert(res, L):
    """Case loads (S_ref pi R^2, moments about x_ref, body axes: CY toward the lee, Cn pitch) ->
    reentry convention (S_ref 9 L, moments about 0.42 L)."""
    c = res["coefficients"]
    ref = res["reference"]
    S0, xr0 = float(ref["S_ref"]), float(ref["x_ref"][0])
    S1, xr1 = 9.0 * L, 0.42 * L
    CA = -c["CX"] * S0 / S1
    CN = c["CY"] * S0 / S1
    Cm = (c["Cn"] * S0 * L + (xr0 - xr1) * c["CY"] * S0) / (S1 * L)
    return CA, CN, Cm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mach", type=float, nargs="+", default=[3.0, 5.0, 8.0])
    ap.add_argument("--aoa", type=float, nargs="+", default=[65.0])
    ap.add_argument("--flaps", type=float, nargs=4, default=(0.0, 0.0, 0.0, 0.0))
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--h", type=float, default=0.4)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--out", default="results/reentry_table")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.dirname(__file__))
    import starship_reentry as SR
    from rocketcfd.vehicles.starship import StarshipParams
    L = StarshipParams(x_aft=0.0).length
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for aoa in a.aoa:
        for M in a.mach:
            sub = os.path.join(a.out, f"M{M:g}_a{aoa:g}")
            lj = os.path.join(sub, "loads.json")
            if os.path.exists(lj):
                with open(lj) as fh:
                    res = json.load(fh)
                print(f"Mach {M:g}, {aoa:g} deg: reusing {lj}")
            else:
                args = ["--mach", str(M), "--alt", str(altitude_for(M)), "--aoa", str(aoa), "--h", str(a.h),
                        "--iters", str(a.iters), "--gamma", str(a.gamma), "--out", sub,
                        "--flaps"] + [str(f) for f in a.flaps]
                print("=== starship_reentry.py " + " ".join(args), flush=True)
                res = SR.main(args)
            CA, CN, Cm = convert(res, L)
            al = np.radians(aoa)
            CD = CA * np.cos(al) + CN * np.sin(al)
            CL = -CA * np.sin(al) + CN * np.cos(al)
            rows.append((M, aoa, CA, CN, Cm, CD, CL))
            print(f"  Mach {M:g}: CA {CA:+.4f} CN {CN:+.4f} Cm {Cm:+.5f}  CD {CD:.4f} CL {CL:+.4f}  L/D {CL / CD:.3f}")
    path = os.path.join(a.out, "reentry_aero.csv")
    np.savetxt(path, np.array(rows), delimiter=",", fmt="%.6g", header="mach,aoa,CA,CN,Cm,CD,CL", comments="")
    with open(os.path.join(a.out, "reentry_aero_meta.json"), "w") as fh:
        json.dump(dict(gamma=a.gamma, h=a.h, flaps=list(a.flaps), S_ref=9.0 * L, x_ref=0.42 * L, L=L), fh, indent=1)
    print(f"wrote {path} (use: python -m rocketcfd.reentry --cfd-table {path})")
    return rows


if __name__ == "__main__":
    main()
