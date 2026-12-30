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

`--snap-volume 1` keeps every cell. `--snap-roi` stops the volume from being cropped to
the old +/-15 m slab or halved by stride 2. Derived fields are computed on the CPU after
the state is copied off the GPU, so solver VRAM does not grow.

## Render

```bash
python -m rocketcfd.lava_render results/les_wake --preset reentry_lava --frames 1 --out results/les_wake/lava
python -m rocketcfd.lava_render results/hot_staging_les --preset hotstage_lava --frames 12 --samples 48 --out results/hot_staging_les/lava
```

- `reentry_lava`: matte-white booster, sky-blue studio, vorticity / Q volume coloured
  purple -> magenta -> orange -> yellow by the recorded density attribute.
- `hotstage_lava`: matte-white stack, hot exhaust (cream -> orange -> crimson, emissive)
  plus a cyan density-gradient channel for the displaced air.

A movie of several frames is assembled with ffmpeg to `<out>/<preset>.mp4`.

`--skip-render` writes the `.vdb` files only. `--max-dim 128` is the safe setting if
Cycles runs out of the 6 GB.

## What the solver changes do

- `--les` on hot staging turns on Sutherland viscosity and the wall-modelled LES, with
  1 % inflow turbulence so the plume shear layer is not a laminar sheet.
- `--scheme weno5z --rk 3` uses WENO-Z in smooth fluid, WENO3 next to walls and patch
  edges, and SSP-RK3 in time.
- Patch faces copy the fine-grid conserved state onto the uncovered coarse fringe after
  each restriction, so the interface no longer keeps a stale coarse state.
