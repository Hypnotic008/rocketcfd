"""Hot-staging separation, quasi-steady: a ladder of frozen gaps, each started from the previous
gap's flow (so the plume is already established), then the separation integrated in 1-DOF with
the forces the CFD measured at each gap.

The real separation takes ~1-2 s, far too long to resolve here in one run. The ship's thrust and
the plume's push on both stages change slowly with the gap, so a few frozen moments are enough
(the approach of the DLR hot-staging studies before their fully coupled runs):

  F_ship(gap), F_booster(gap): the mean axial force on each stage over the last part of each run
  m_ship x'' = T_ship + F_ship(gap),  m_booster x'' = F_booster(gap) + T_booster
  gap'' = (T_ship + F_ship) / m_ship - (F_booster + T_booster) / m_booster

  python cases/hot_staging_separation.py --gaps 0 1 2 4 8 --segment 0.015 --out results/separation \\
      -- --h 0.4 --ring-h 0.06 --wall-h 0.035 --vac-delay 0.0
  python cases/hot_staging_separation.py --analyse results/separation       figures from finished runs

Everything after "--" goes to cases/hot_staging.py for every gap (grid, engines). The first gap
runs --first-time (engine start included); later ones --segment more each.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run_ladder(a, extra):
    prev = None
    t_end = a.first_time
    for k, g in enumerate(a.gaps):
        out = os.path.join(a.out, f"gap_{g:g}m")
        if os.path.exists(os.path.join(out, "restart.npz")) and os.path.exists(os.path.join(out, "loads.json")):
            with open(os.path.join(out, "loads.json")) as fh:
                hist = json.load(fh).get("history", [])
            if hist and hist[-1][1] >= t_end - 1e-6:
                print(f"gap {g:g} m: done already ({out})")
                prev = os.path.join(out, "restart.npz")
                t_end += a.segment
                continue
        cmd = [sys.executable, os.path.join(HERE, "hot_staging.py"), "--gap", str(g), "--time", f"{t_end:.6f}",
               "--out", out] + extra
        if prev:
            cmd += ["--init-from", prev]
        print("===", " ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"gap {g} m failed")
        prev = os.path.join(out, "restart.npz")
        t_end += a.segment


def gap_forces(folder, last_frac=0.4):
    """[(gap, F_ship, F_booster, t0, t1)] from the gap runs in folder: means over the last
    last_frac of each run's own time."""
    rows = []
    for d in sorted(os.listdir(folder)):
        lj = os.path.join(folder, d, "loads.json")
        if not d.startswith("gap_") or not os.path.exists(lj):
            continue
        with open(lj) as fh:
            j = json.load(fh)
        h = np.array(j.get("history", []), float)
        if len(h) < 3:
            continue
        t = h[:, 1]
        t0 = t[0]
        sel = t >= t0 + (1 - last_frac) * (t[-1] - t0)
        g = float(j.get("geometry", {}).get("gap", d[4:-1]))
        rows.append((g, float(np.mean(h[sel, 3])), float(np.mean(h[sel, 4])), float(t[sel][0]), float(t[-1])))
    rows.sort()
    return np.array(rows)


def integrate(F, m_ship, m_booster, T_ship, T_booster, t_max=2.0, dt=1e-3):
    """Gap and relative speed against time with forces interpolated in the gap (held constant
    beyond the last gap computed)."""
    gaps, Fs, Fb = F[:, 0], F[:, 1], F[:, 2]
    x, v, t = 0.0, 0.0, 0.0
    out = [(0.0, 0.0, 0.0, 0.0)]
    while t < t_max:
        fs, fb = np.interp(x, gaps, Fs), np.interp(x, gaps, Fb)
        acc = (T_ship + fs) / m_ship - (fb + T_booster) / m_booster
        v += acc * dt
        x = max(x + v * dt, 0.0)
        t += dt
        out.append((t, x, v, acc))
    return np.array(out)


def analyse(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(HERE, ".."))
    from rocketcfd import engines as EN
    from rocketcfd.atmosphere import atmosphere
    F = gap_forces(a.out)
    if len(F) == 0:
        raise SystemExit(f"no finished gap runs in {a.out}")
    p_amb = atmosphere(a.alt)[1]
    T_ship = 3 * EN.exit_state(EN.RAPTOR3_SL, p_amb)["thrust"] + 3 * EN.exit_state(EN.RAPTOR3_VAC, p_amb)["thrust"]
    T_boost = a.booster_engines * EN.exit_state(EN.RAPTOR3_SL, p_amb)["thrust"] * a.booster_throttle
    tr = integrate(F, a.m_ship, a.m_booster, T_ship, T_boost, t_max=a.t_max)
    k5 = np.searchsorted(tr[:, 1], 5.0)
    k20 = np.searchsorted(tr[:, 1], 20.0)
    summ = dict(forces=[dict(gap_m=float(r[0]), F_ship_kN=float(r[1] / 1e3), F_booster_kN=float(r[2] / 1e3)) for r in F],
                ship_thrust_MN=T_ship / 1e6, booster_thrust_MN=T_boost / 1e6, m_ship_t=a.m_ship / 1e3,
                m_booster_t=a.m_booster / 1e3,
                t_gap_5m_s=float(tr[min(k5, len(tr) - 1), 0]), t_gap_20m_s=float(tr[min(k20, len(tr) - 1), 0]),
                speed_at_end_m_s=float(tr[-1, 2]))
    with open(os.path.join(a.out, "separation.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlecolor": INK,
                         "axes.titlelocation": "left", "legend.frameon": False})
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].plot(F[:, 0], F[:, 1] / 1e3, "o-", color="#257de0", label="ship (plume and cavity pressure)")
    ax[0].plot(F[:, 0], F[:, 2] / 1e3, "o-", color="#f47230", label="booster (plume on dome and plates)")
    ax[0].set_title("Axial force from the gas [kN] vs gap [m]")
    ax[0].legend(fontsize=8)
    ax[1].plot(tr[:, 0], tr[:, 1], color="#00b894", lw=2)
    ax[1].set_title("Gap [m] vs time [s]")
    ax[2].plot(tr[:, 0], tr[:, 2], color="#f2a600", lw=2)
    ax[2].set_title("Separation speed [m/s] vs time [s]")
    for a_ in ax[1:]:
        a_.set_xlabel("time since the gap opens [s]")
    ax[0].set_xlabel("gap [m]")
    fig.suptitle(f"Hot-staging separation, quasi-steady (ship {a.m_ship / 1e3:.0f} t, {T_ship / 1e6:.1f} MN; "
                 f"booster {a.m_booster / 1e3:.0f} t)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "separation.png"), dpi=150)
    print(json.dumps(summ, indent=1))
    print(f"wrote {a.out}/separation.png, separation.json")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--first-time", type=float, default=0.03, help="first gap: simulated time incl. engine start [s]")
    ap.add_argument("--segment", type=float, default=0.015, help="each later gap: simulated time [s]")
    ap.add_argument("--out", default="results/separation")
    ap.add_argument("--analyse", default=None, help="only the figures, from the runs in this folder")
    ap.add_argument("--alt", type=float, default=65000.0)
    ap.add_argument("--m-ship", type=float, default=1.7e6, help="ship mass at staging [kg] (assumed)")
    ap.add_argument("--m-booster", type=float, default=5.5e5, help="booster mass at staging [kg] (assumed)")
    ap.add_argument("--booster-engines", type=int, default=3, help="booster engines still firing")
    ap.add_argument("--booster-throttle", type=float, default=0.5)
    ap.add_argument("--t-max", type=float, default=2.0)
    a = ap.parse_args(argv)
    if a.analyse:
        a.out = a.analyse
        return analyse(a)
    os.makedirs(a.out, exist_ok=True)
    run_ladder(a, extra)
    analyse(a)


if __name__ == "__main__":
    main()
