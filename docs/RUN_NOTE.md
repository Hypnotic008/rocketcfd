# Your hot-staging run: please restart it after `git pull`

I found the root cause of the runaway cells, and it affects the run you just started.

**The cause.** The time step was computed only from the gas cells. The engine-exit cells (which
hold the exhaust state) were left out. So on the first steps after each engine lit, the step came
from the slow ambient air and broke the stability limit at every nozzle exit by about 5x. Into
65 km air that produced negative densities on step 0. The floors then turned them into cells at
millions of kelvin and hundreds of km/s, which:

- collapsed the time step (your 1.94 ms stall);
- put gas carrying up to 2.7x the engine's energy next to the dome and plates (the 5000-6000 K
  wall temperatures in my coarse test).

**The fix** (in `main` now):

- The time step counts the exhaust's own wave speed.
- A new total-enthalpy cap catches the near-vacuum cells behind the nozzle lips.
- A Raptor-like jet lighting into 65 km air now gives no negative densities and a steady time
  step (`tests/jet_vacuum.py`).

**What to do:** stop the run (Ctrl+C), then:

```bash
git pull
```

```bash
python cases/hot_staging.py --h 0.4 --ring-h 0.06 --wall-h 0.035 --vac-delay 0.02 --time 0.08 --probes --snapshots 200 --snap-volume 2 --out results/hot_staging_v4
```

Near the start, the log should print a "state caps: ... total enthalpy <= ..." line. The hours
to go should stay roughly flat.
