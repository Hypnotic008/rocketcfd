# Research notes and ideas (Nov 29)

What the literature says that bears on this project, what has been taken from it, and ideas
for what to do next. Sources are listed at the end.

## Hot staging: what the published work does

- **Two-species gas.** Li, Reimann & Eggers (DLR, *Acta Astronautica* 128, 2016) couple CFD with
  flight mechanics for hot staging. They model the free stream as cold air and the upper stage's
  exhaust as an equivalent perfect gas.
  - They find a torque from plume-induced flow separation on the aft wall of the continuing stage.
  - Staging gets worse as the initial angle of attack grows.
  - **Done here:** `--two-species` is the default (README, "Two-species gas").
- **Moving bodies.** The same group's AIAA 2014 paper and DLR's TAU work on VLM-1 move the stages
  apart: Chimera meshes plus six-degree-of-freedom flight mechanics. Their hardest fidelity problem
  is the plume model.
  - **Done here:** `cases/hot_staging_separation.py`, a quasi-steady ladder of frozen gaps, each
    started from the previous gap's flow (`--init-from`), with the forces feeding a 1-DOF
    separation. CatchSim's prologue can fly the resulting gap(t).
- **Closed versus open interstage.** An IIT Hyderabad thesis (Bisht) simulates closed and open
  interstages with rhoCentralFoam. It is the closest published analogue to the V3 hot stage's open
  truss.
  - **Ready to run:** `--ring vented` versus `--ring v3` (docs/GPU_RUNS.md, run 6), compared with
    `hotstage compare` and the split-screen film.
- **Validation data.** NASA's OVERFLOW report on underexpanded jets hitting flat plates has
  cold-plume data. Our `tests/jet_impingement.py` (0.957 of the pitot pressure) is the same kind
  of check.
  - **Idea:** add the inclined-plate cases.

## How NASA LAVA shows plumes

The NASA Ames LAVA group (Kiris et al.) uses these techniques in its Artemis launch-pad and Orion
launch-abort work:

- **Plumes:** volume rendering of the exhaust mass fraction, high in yellow and low in purple.
- **Plume edge:** an iso-surface or contour at the 90 % exhaust/air interface.
- **Plane cuts:** slices coloured by pressure, with that interface drawn on them.
- **Turbulence:** volume rendering of the pressure fluctuation, clipped at the symmetry plane.
- **Flame trench:** streamlines coloured by velocity magnitude.

**Done here:**
- `--plume lava`: the mass-fraction volume and the 90 % surface.
- The 90 % contour on the film's plane panels.
- The booster "wind" film (`python -m rocketcfd.windfilm`), built on streamlines.

**Also done:**
- The pressure-fluctuation volume clipped at the symmetry plane (`windfilm --unsteady`).
- "Flame trench" streamlines from the nozzle exits through the hot-stage truss (`--plume streams`).
- The freestream air around the stack over the exhaust (`--plume air`).

## Re-entry from orbit

- The regimes are free molecular, transitional, and continuum with real gas. The engineering
  methods are modified Newtonian, Schaaf & Chambre's free-molecular panels, the Wilmoth bridging
  function, and Sutton-Graves heating. All are implemented in `rocketcfd/reentry.py`.
- **Done since:**
  - effective-γ CFD checked against density-ratio scaling at Mach 15 (-6 %), run explicitly below
    γ 1.35;
  - 3-D trajectory with bank reversals and range targeting;
  - pitch dynamics with PID flap control (`--pitch`), flown in the film;
  - Earth's rotation (`--rotate`, Coriolis and centrifugal terms; entry latitude and heading);
  - a target point (`--target LAT LON`): heading-error bank reversals, Shuttle-style;
  - dispersions (`--dispersions N`): range error comes from lift-to-drag, not density.
  - predictor-corrector guidance (`--guidance replan`, after Lu's FNPEG, 2014), with lift and drag
    estimated from the accelerations: the 99 km median miss under dispersions becomes 0.6 km.
- **Next:**
  - fill the CFD aero table on the GPU;

## Tile heating hot spots

- Flight footage of the ship's entries shows burning at the flap hinges and along the belly's
  edges, which a smooth Newtonian heating map misses.
- Shuttle data for gaps, steps and the elevon cove give heating 1.5-3x the smooth-surface value.
  Crossflow spilling round a flat-bottomed body keeps the edges hot past grazing incidence.
- **Done here:** `surface_heating(hot_spots=True)`: 2.5x gap heating along the hinges, belly-edge
  crossflow, leeward reattachment. The tile map and the film show the hinge strips.
- **Next:** take the factors from the effective-γ CFD's own wall heat flux.

## Ideas for new videos

1. **Hot staging, LAVA style:** `--plume lava` on your v4 run. The exhaust fraction fills the
   aft cavity, crosses the gap, spreads on the dome and leaves between the truss tubes. A slow
   camera orbit, and the 90 % surface glowing faintly.
2. **"The air around the booster" fly-along:** the wind film with a camera travelling from the
   engine end to the grid fins, slow motion near the fins. **Done:** `windfilm --camera flyalong`.
3. **Hot staging to catch, one take (CatchSim):** the new prologue, then the full return. Re-render
   with `viz3d/tools/hotstage_export.py` once your v4 run finishes, so the glow follows the CFD.
4. **Ship entry from orbit:** `python -m rocketcfd.reentry --film`. The tiles heat up and the plasma
   sheath brightens with heat flux. A target-range version shows the bank reversals on the ground
   track.
5. **Split screen, hot staging single gas versus two-species:** the same frame from two runs, to
   show why the gas model matters.
6. **Grid-fin close-up in the wind film:** dashes threading the lattice. It needs the fin
   refinement (`--h-fins`) for resolved fin flow.

## Sources

- Li, Reimann, Eggers, "Coupled simulation of CFD-flight-mechanics with a two-species-gas-model
  for the hot rocket staging", Acta Astronautica 128 (2016) 44-61, doi:10.1016/j.actaastro.2016.07.009
- Li et al., AIAA 2014-2371 (Chimera hot-staging dynamics)
- DLR elib: VLM-1 hot-staging studies (elib.dlr.de/98157, /107574)
- NASA NTRS: OVERFLOW underexpanded jet impingement validation (ntrs.nasa.gov 20110011271)
- NASA NTRS: LAVA Artemis launch simulations, SC2023 (ntrs.nasa.gov 20230016394); LAVA AMS seminar
  2025 (20250006248)
- Lu, "Entry guidance: a unified method", J. Guidance, Control, and Dynamics 37 (2014) 713-728
- Abgrall, "How to prevent pressure oscillations in multicomponent flow calculations", J. Comput.
  Phys. 125 (1996)
- Space.com, newspaceeconomy.ca, satnews.com (2025-26): Starship V3 changes (ship ~2 m taller than
  V2, stack ~124 m, single-actuator flaps)
