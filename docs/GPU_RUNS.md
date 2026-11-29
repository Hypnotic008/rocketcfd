# GPU runs for the new features (Nov 29)

Most of today's films and analyses need data only a GPU run produces. These are the runs, in
order of value for a 6 GB card. Each one is resumable: if it stops, rerun the same command with
`--resume`.

**New runs: `--cfl 0.8`.** It cuts the step count ~27 %. Checked two ways: the jet-into-thin-air
test at CFL 0.8 (no negative densities, `tests/jet_vacuum.py 0.8`), and a coarse hot staging run to
1.8 ms at 0.6 and 0.8. In that run the ship force matched to 0.2 %, the booster force to 0.8 % and
the peak plate pressure to 1.6 %. The default stays 0.6, so a resumed run is unchanged.

## 1. Hot staging v4: the main run (running now)

Two-species gas, the jet time-step fix, flaps the right way round.

```bash
python cases/hot_staging.py --h 0.4 --ring-h 0.06 --wall-h 0.035 --vac-delay 0.02 --time 0.08 --probes --snapshots 200 --snap-volume 2 --out results/hot_staging_v4
```

When it finishes, the films. The app's Hot staging page has all of these in its film list.

```bash
python -m rocketcfd.hotstage report results/hot_staging_v4
```

```bash
python -m rocketcfd.cinematic results/hot_staging_v4 --mode hotstage --plume lava --tween 3
```

```bash
python -m rocketcfd.cinematic results/hot_staging_v4 --mode hotstage --plume streams --tween 3
```

```bash
python -m rocketcfd.cinematic results/hot_staging_v4 --mode hotstage --plume air --camera stack --tween 3
```

```bash
python -m rocketcfd.cinematic results/hot_staging_v4 --mode hotstage --plume glow --camera outside --tween 3
```

For CatchSim, export the run, then re-render its video. This assumes your CatchSim clone sits next
to rocketcfd; the tool writes into its own `viz3d/data`.

```bash
python ../catchsim/viz3d/tools/hotstage_export.py results/hot_staging_v4
```

## 2. Separation ladder (~6-8 h)

Five frozen gaps; each starts from the previous gap's flow.

```bash
python cases/hot_staging_separation.py --gaps 0 1 2 4 8 --first-time 0.03 --segment 0.015 --out results/separation -- --h 0.4 --ring-h 0.06 --wall-h 0.035 --vac-delay 0.0 --cfl 0.8
```

It writes `results/separation/separation.png`, which the app shows on the Separation tab. To feed
the separation curve into CatchSim's prologue:

```bash
python ../catchsim/viz3d/tools/hotstage_export.py results/hot_staging_v4 --separation results/separation
```

## 3. Single gas versus two-species, side by side (optional, ~5 h)

```bash
python cases/hot_staging.py --h 0.4 --ring-h 0.06 --wall-h 0.035 --vac-delay 0.02 --time 0.05 --snapshots 125 --snap-volume 2 --cfl 0.8 --single-gas --out results/hot_staging_single
```

```bash
python -m rocketcfd.cinematic results/hot_staging_v4 --mode hotstage --compare results/hot_staging_single --labels "two-species gas" "single gas (exhaust as air)" --plume lava
```

## 4. Booster LES for the clean air film (~1-3 h)

```bash
python cases/super_heavy_descent.py --h 0.3 --fins parametric --aoa 15 --windward 0 --les --time-accurate --snapshots 200 --snap-volume 1 --out results/sh_les
```

```bash
python -m rocketcfd.windfilm results/sh_les
```

```bash
python -m rocketcfd.windfilm results/sh_les --camera flyalong
```

```bash
python -m rocketcfd.windfilm results/sh_les --unsteady --start 40
```

## 5. Re-entry CFD table (~1-2 h for three points)

```bash
python cases/reentry_aero_table.py --mach 3 5 8 --aoa 65 --h 0.4 --out results/reentry_table
```

```bash
python -m rocketcfd.reentry --cfd-table results/reentry_table/reentry_aero.csv --pitch --aoa-final 50 --film
```

The orbital-entry model itself needs no GPU and runs in seconds:

```bash
python -m rocketcfd.reentry --pitch --aoa-final 50 --film
```

## 6. Open truss versus vented ring (optional, ~5 h)

The comparison the literature points to (closed versus open interstage, Bisht's IIT Hyderabad
thesis): the V3 open truss against the earlier vented ring, same grid and engines.

```bash
python cases/hot_staging.py --ring vented --h 0.4 --ring-h 0.06 --wall-h 0.035 --vac-delay 0.02 --cfl 0.8 --time 0.05 --snapshots 125 --snap-volume 2 --out results/hot_staging_vented
```

```bash
python -m rocketcfd.hotstage compare results/hot_staging_v4 results/hot_staging_vented --labels "V3 open truss" "vented ring"
```

```bash
python -m rocketcfd.cinematic results/hot_staging_v4 --mode hotstage --compare results/hot_staging_vented --labels "V3 open truss" "vented ring" --plume lava
```

## 7. Re-entry over the rotating Earth, to a target (CPU, seconds)

```bash
python -m rocketcfd.reentry --rotate --target -3 36 --guidance replan --film --dispersions 50 --out results/reentry_orbit_target
```

```bash
python -m rocketcfd.windfilm results/sh_les --camera flyalong
```
