# LAVA renders: OpenVDB + headless Blender Cycles

The solver and the pictures are separate. A run writes snapshots, frees the GPU, and
`python -m rocketcfd.lava_render` builds OpenVDB volumes and renders them in Blender
Cycles. Defaults fit an RTX 4050 Laptop GPU (6 GB): 1280x720, 48 samples, OptiX or
CUDA with a CPU fallback, OpenImageDenoise, volume capped at 160 voxels on the long side.

## One-time setup (Windows, DWLaptop)

1. Install [Blender 4.2 LTS](https://www.blender.org/download/lts/) and make sure
   `blender.exe` is on PATH, or pass `--blender "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"`.
2. The VDB writer is pure Python. `pyopenvdb` is used only if it is already installed.
   Blender does not need a separate OpenVDB build.

## Record a run the renderer can use

Full-resolution volume, cropped to the camera box, with the derived fields:

```bash
python cases/super_heavy_descent.py --h 0.3 --les --scheme weno5z --rk 3 --time-accurate --snapshots 80 --snap-volume 1 --snap-roi -2 -8 -8 20 8 8 --snap-derived --out results/les_wake
```

Hot staging with LES (shear layers roll up). Check the memory line first:

```bash
python cases/hot_staging.py --dry-run --h 0.5 --ring-h 0.08 --wall-h 0.05 --les --scheme weno5z
python cases/hot_staging.py --h 0.5 --ring-h 0.08 --wall-h 0.05 --les --scheme weno5z --time 0.04 --snapshots 40 --snap-volume 1 --snap-roi 55 -10 -10 85 10 10 --snap-derived --out results/hot_staging_les
```

Single-gap close-up on the RTX 4050. `--close-up` refines the hot stage and the engine bells, records every cell of that box, and keeps the wall-shell patches so each plume starts at its own nozzle exit. `--gap 3` is one frozen separation. Check the dry-run memory line before the run:

```bash
python cases/hot_staging.py --close-up --gap 3 --h 0.4 --les --scheme weno5z --rk 3 --time 0.04 --gpu-mem 6 --dry-run --out results/hotstage_closeup
python cases/hot_staging.py --close-up --gap 3 --h 0.4 --les --scheme weno5z --rk 3 --time 0.04 --gpu-mem 6 --out results/hotstage_closeup
python -m rocketcfd.lava_render results/hotstage_closeup --preset hotstage_lava --close-up --gap 3 --frames 8 --samples 32 --device optix --out results/hotstage_closeup/lava
```

`--snap-volume 1` keeps every cell. `--snap-roi` stops the volume from being cropped to
the old +/-15 m slab or halved by stride 2. Derived fields are computed on the CPU after
the state is copied off the GPU, so solver VRAM does not grow.

## Render

```bash
python -m rocketcfd.lava_render results/les_wake --preset reentry_lava --frames 1 --out results/les_wake/lava
python -m rocketcfd.lava_render results/hot_staging_les --preset hotstage_lava --frames 12 --samples 48 --out results/hot_staging_les/lava
```

- `reentry_lava`: matte-white booster drawn vertical and tilted by `--aoa` (default 15°),
  with the three V3 grid fins. The volume is normalized vorticity. Values below 0.055 of
  the locked scale stay clear, emission is off, and the engine bay is faded so the chine
  and grid-fin vortices read. Colour runs purple -> magenta -> orange -> yellow.
- `hotstage_lava`: matte-white stack, hot exhaust (cream -> orange -> crimson, emissive)
  plus a cyan density-gradient channel for the displaced air. `--close-up` frames the
  hot-stage ring, the interstage vents, the six Raptor bells, and the plumes leaving
  those exits. The booster, the three V3 grid fins, and Starship sit at `72.3 + gap`.

A movie of several frames is assembled with ffmpeg to `<out>/<preset>.mp4`.

`--skip-render` writes the `.vdb` files only. `--max-dim 128` is the safe setting if
Cycles runs out of the 6 GB.

## What the solver changes do

- `--les` on hot staging turns on Sutherland viscosity and the wall-modelled LES, with
  1 % inflow turbulence so the plume shear layer is not a laminar sheet.
- `--scheme weno5z --rk 3` uses WENO-Z in smooth fluid and SSP-RK3 in time. Faces whose
  WENO stencil touches a wall stay on Koren.

## Slow-motion reentry movie

The finished 9.83 s render is [docs/media/reentry_aoa15_h015_slowmo_10s.mp4](media/reentry_aoa15_h015_slowmo_10s.mp4).
It is the h = 0.15 m, 15° AoA, V3-fin run (12.29 M cells, CD = 2.675 ± 0.015), 1080×1350, 32 samples, 24 fps.

```bash
python scripts/run_slowmo_pipeline.py --run-dir results/reentry_slowmo_h015_aoa15 --blender blender
```

`--run-dir`, `--out-dir`, `--cad-dir` and `--blender` override the defaults. The same paths
can be set with `ROCKETCFD_RUN_DIR`, `ROCKETCFD_OUT_DIR`, `ROCKETCFD_CAD_DIR` and `BLENDER`.
The pipeline locks one vorticity scale from the last snapshot, renders 1080×1350 at 32 samples,
and encodes H.264 at CRF 17.
- Patch faces copy the fine-grid conserved state onto the uncovered coarse fringe after
  each restriction, so the interface no longer keeps a stale coarse state.
