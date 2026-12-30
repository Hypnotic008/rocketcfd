"""Hot staging: Starship's engines light while it still sits on the booster's hot stage; the
plumes hit the booster's forward dome and its protection plates and blow out between the truss
tubes. Time-accurate (explicit, one global time step), with an ignition ramp, snapshots for
movies and probes.

Geometry: rocketcfd.vehicles.super_heavy (booster) + starship (ship, hot stage), approximate
public dimensions. --ring v3 (default): the V3 hot stage of the photos, a zig-zag truss of round
tubes between two rings, and the "flower" of protection plates on the forward dome. Ascent: the flow
comes from the ship's nose (-x). Inviscid.

Data: gas pressure and temperature next to the dome, each plate, the truss and the ship's aft
end (rocketcfd.hotstage: time histories, peaks, per-vertex values in every snapshot).

  python cases/hot_staging.py --dry-run --ring-h 0.07 --wall-h 0.035        grid / memory
  python cases/hot_staging.py --h 0.4 --ring-h 0.07 --wall-h 0.035 --time 0.08 --snapshots 160 --snap-volume 2 --out results/hot_staging
  python -m rocketcfd.hotstage report results/hot_staging
  python -m rocketcfd.cinematic results/hot_staging --mode hotstage

Caution: the plume / ambient pressure ratio at staging altitude is ~10^4; the solver's density
and pressure floors keep it running, and the outer plume (near vacuum) is only qualitative.
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mach", type=float, default=4.5)
    ap.add_argument("--alt", type=float, default=65000.0, help="altitude [m]")
    ap.add_argument("--aoa", type=float, default=0.0, help="angle of attack [deg]")
    ap.add_argument("--h", type=float, default=0.5, help="cell size near the stack [m]")
    ap.add_argument("--ring", default="v3", choices=["v3"], help=argparse.SUPPRESS)   # the V3 hot stage only
    ap.add_argument("--fins", default="cad_filled", choices=["cad_filled", "none"],
                    help="booster grid fins (CatchSim's CAD, solid: the lattice is far below the grid here) and "
                         "their pods, ~4-7 m below the hot stage; 'none': the bare booster tube")
    ap.add_argument("--fin-h", type=float, default=0.0,
                    help="refine round the grid fins to this cell size [m] (they see the exhaust venting "
                         "between the truss tubes and swept back)")
    ap.add_argument("--sl-cant", type=float, default=0.0,
                    help="ship sea-level engines canted outward by this angle [deg] (bell and plume, about the gimbal point)")
    ap.add_argument("--vac-cant", type=float, default=0.0, help="the same for the vacuum engines [deg]")
    ap.add_argument("--gap", type=float, default=0.0,
                    help="separation: the ship this far above the hot stage [m] (a frozen moment of the separation)")
    ap.add_argument("--ring-h", type=float, default=0.0,
                    help="refine a cylinder round the hot stage (r < --ring-r, the ship's engines to below the dome) [m]")
    ap.add_argument("--ring-r", type=float, default=6.0)
    ap.add_argument("--wall-h", type=float, default=0.0,
                    help="and a finer shell on the dome, plates, truss and ship's engines / aft end [m]")
    ap.add_argument("--wall-shell", type=float, default=0.25, help="thickness of that shell [m]")
    ap.add_argument("--wall-box", type=int, default=64, help="wall-shell patch tile size [cells] (larger: fewer patches)")
    ap.add_argument("--snap-patch-cells", type=float, default=6.0, help="cap on the 3-D snapshot patch cells [M]")
    ap.add_argument("--checkpoint-min", type=float, default=30.0,
                    help="write restart.npz, the wall data and loads.json every this many minutes (0: only at the end)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run in --out from its restart.npz (same options; snapshots and probes append)")
    ap.add_argument("--gpu-mem", type=float, default=0.0,
                    help="GPU memory to plan for [GB] (default: the card's, as CUDA reports it)")
    ap.add_argument("--allow-oversubscribe", action="store_true",
                    help="start even if the grid needs more GPU memory than the card has (Windows then pages GPU "
                         "memory through system RAM: 10-30x slower)")
    ap.add_argument("--growth", type=float, default=1.12)
    ap.add_argument("--booster-engines", default="centre", choices=["none", "centre", "inner"],
                    help="booster engines still firing during staging")
    ap.add_argument("--booster-throttle", type=float, default=1.0, help="their chamber pressure / rated")
    ap.add_argument("--init-from", default=None,
                    help="start from another run's restart.npz (interpolated onto this run's grids and geometry, "
                         "time carried on): e.g. the previous gap of a separation sequence "
                         "(cases/hot_staging_separation.py)")
    ap.add_argument("--single-gas", action="store_true",
                    help="treat the exhaust as air (gamma 1.4, air's gas constant), as runs before Nov 29 did. "
                         "Default: two-species gas, each cell's gamma and gas constant from its exhaust fraction")
    ap.add_argument("--no-tracer", action="store_true",
                    help="no exhaust tracer: estimate the exhaust fraction from the total enthalpy instead")
    ap.add_argument("--rho-min", type=float, default=5e-3,
                    help="gas temperature counts only above this density [kg/m^3] (thin gas: no heat)")
    ap.add_argument("--t-max", type=float, default=15000.0,
                    help="cap on the one-gas model temperature p / (rho R_air) [K] (0: off). Stagnated exhaust "
                         "reaches ~7900 K in the model; near-vacuum cells at the density floor otherwise run to "
                         "1e8 K and shrink the time step 100x")
    ap.add_argument("--v-max", type=float, default=6000.0,
                    help="cap on the gas speed [m/s] (0: off); the exhaust's limit is ~4000 m/s")
    ap.add_argument("--h0-cap", type=float, default=1.3,
                    help="cap on the gas total enthalpy, as a multiple of the largest an engine or the "
                         "freestream supplies (0: off). Adiabatic gas cannot exceed it beyond start-up "
                         "transients; near-vacuum cells drained to the density floor otherwise keep "
                         "their energy and run away")
    ap.add_argument("--ship-engines", default="all", choices=["none", "sea-level", "all"])
    ap.add_argument("--ignition", type=float, default=0.02, help="ship engine ramp-up time [s]")
    ap.add_argument("--vac-delay", type=float, default=None,
                    help="staggered start: the vacuum Raptors begin their ramp this long after the sea-level "
                         "ones [s] (default: one ramp time, so they light as the sea-level engines reach full "
                         "thrust; 0: all six together). Real timings are longer; this model compresses them")
    ap.add_argument("--time", type=float, default=0.15, help="physical time to simulate [s]")
    ap.add_argument("--cfl", type=float, default=0.6,
                    help="0.8 is checked (docs/GPU_RUNS.md): ~27 %% fewer steps, loads within 1 %%")
    ap.add_argument("--snapshots", type=int, default=0)
    ap.add_argument("--snap-volume", type=int, default=0,
                    help="3-D snapshot stride (1 = every cell of the recorded box)")
    ap.add_argument("--snap-roi", type=float, nargs=6, default=None, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="record the 3-D volume only inside this box [m], at the --snap-volume stride")
    ap.add_argument("--snap-derived", action="store_true",
                    help="also store temperature, Mach, vorticity, Q and |grad rho| (computed on the CPU)")
    ap.add_argument("--les", action="store_true",
                    help="viscous wall-modelled LES so plume shear layers roll up (needs more GPU memory)")
    ap.add_argument("--scheme", default="koren", choices=["koren", "weno5z"])
    ap.add_argument("--rk", type=int, default=0, choices=[0, 2, 3],
                    help="time integrator: 2 = SSP-RK2, 3 = SSP-RK3 (default 3 with --scheme weno5z or --les)")
    ap.add_argument("--les-sgs", default="none", choices=["none", "vreman"])
    ap.add_argument("--inflow-ti", type=float, default=0.01,
                    help="LES inflow turbulence intensity (fraction of freestream speed)")
    ap.add_argument("--probes", action="store_true")
    ap.add_argument("--close-up", action="store_true",
                    help="single-gap close-up: refine the hot stage and the engine bells, and record every "
                         "cell of that box (--snap-volume 1, --snap-roi, --snap-derived) so each plume "
                         "starts at its own nozzle exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="results/hot_staging")
    a = ap.parse_args(argv)
    if a.close_up:
        # Defaults that fit a 6 GB card once the dry-run line is checked. Explicit flags win.
        if a.ring_h == 0.0:
            a.ring_h = 0.08
        if a.wall_h == 0.0:
            a.wall_h = 0.05
        if a.snap_volume == 0:
            a.snap_volume = 1
        a.snap_derived = True
        if a.snapshots == 0:
            a.snapshots = 40
        if a.snap_patch_cells == 6.0:
            a.snap_patch_cells = 16.0
        if a.snap_roi is None:
            gap = float(a.gap)
            a.snap_roi = [58.0, -8.0, -8.0, 72.3 + gap + 8.0, 8.0, 8.0]
        print(f"close-up: ring-h {a.ring_h:g} m, wall-h {a.wall_h:g} m, snap-volume {a.snap_volume}, "
              f"ROI {a.snap_roi}")

    import torch
    from rocketcfd import Solver, atmosphere
    from rocketcfd.grid import Zone, stretched_faces, describe
    from rocketcfd.vehicles.super_heavy import super_heavy_sdf, v3_params, engine_positions
    from rocketcfd.vehicles.starship import StarshipParams, starship_sdf, interstage_sdf, engine_frames
    from rocketcfd.output import write_vtk

    os.makedirs(a.out, exist_ok=True)
    if not a.dry_run and not a.resume:
        with open(os.path.join(a.out, "run_args.json"), "w") as fh:     # (for the app's 'Resume run')
            json.dump([x for x in (argv if argv is not None else sys.argv[1:]) if x != "--resume"], fh)
    # a run resumed from before the two-species gas keeps its single gas (its stored energies
    # belong to that model)
    if a.resume and os.path.exists(os.path.join(a.out, "loads.json")):
        with open(os.path.join(a.out, "loads.json")) as fh:
            if json.load(fh).get("gas", "single") == "single" and not a.single_gas:
                print("resume: this run was started with a single gas: continuing with it")
                a.single_gas = True
    if a.resume and not a.no_tracer and os.path.exists(os.path.join(a.out, "restart.npz")):
        with np.load(os.path.join(a.out, "restart.npz")) as d_:
            if "Q0" not in d_.files:
                print("resume: the run was started without the exhaust tracer: continuing without it")
                a.no_tracer = True
    T, p, rho, c = atmosphere(a.alt)
    V = a.mach * c
    al = np.radians(a.aoa)
    fs = dict(rho=rho, u=-V * np.cos(al), v=0.0, w=V * np.sin(al), p=p)       # ascent: flow toward -x
    q = 0.5 * rho * V * V
    print(f"alt {a.alt/1e3:.1f} km  p {p:.2f} Pa  rho {rho:.2e}  V {V:.0f} m/s  M {a.mach}  q {q/1e3:.2f} kPa")
    PB = v3_params(fin_model=a.fins)
    cad = 2
    # flap planform: a run resumed from before the Nov 29 fix keeps the (mirrored) flaps it started
    # with, so its wall-data mesh and snapshots stay one surface
    flap_sweep = "leading"
    if a.resume and os.path.exists(os.path.join(a.out, "loads.json")):
        with open(os.path.join(a.out, "loads.json")) as fh:
            geo_ = json.load(fh).get("geometry", {})
        flap_sweep = geo_.get("flap_sweep", "trailing")
        cad = int(geo_.get("cad", 1))               # runs before Nov 30: cone bells, sharp nose
        if cad < 2:
            PB = v3_params(fin_model=a.fins, bell_shape="cone", bell_top_radius=0.32)
            print("resume: keeping this run's earlier surface (cone bells, sharp nose, square flap edges)")
        if flap_sweep == "trailing":
            print("resume: this run started with the earlier (mirrored) flap planform: keeping it so the wall "
                  "data and snapshots stay on one surface; new runs get the corrected flaps")
    S = StarshipParams(ring_style="v3_truss" if a.ring == "v3" else "vented", sl_cant=a.sl_cant, vac_cant=a.vac_cant,
                       sep_gap=a.gap, flap_sweep=flap_sweep, cad=cad)
    ring_sdf = lambda X, Y, Z: interstage_sdf(X, Y, Z, S, PB.tank_top_x, PB.dome_rise)
    sdf = lambda X, Y, Z: np.minimum(np.minimum(super_heavy_sdf(X, Y, Z, PB), ring_sdf(X, Y, Z)),
                                     starship_sdf(X, Y, Z, S))
    # engines: Raptor 3 nozzle-exit states (rocketcfd.engines: CH4/LOX, 350 bar, 1-D nozzle sized
    # to the rated thrust), imposed with the exhaust's own density, velocity and pressure
    import dataclasses
    from rocketcfd import engines as EN
    jets = []
    if a.booster_engines != "none":
        n = {"centre": 3, "inner": 13}[a.booster_engines]
        bspec = dataclasses.replace(EN.RAPTOR3_SL, exit_diameter=2 * PB.bell_exit_radius)
        for y, z, xe in engine_positions(PB)[:n]:
            j = EN.jet(bspec, (xe, y, z), (-1.0, 0.0, 0.0), p_amb=p)
            if a.booster_throttle != 1.0:
                e = EN.exit_state(bspec, p, throttle=a.booster_throttle)
                j.update(p=float(e["p_e"]), engine=e)
            jets.append(j)
    n_ship = 0
    kinds = ["booster"] * len(jets)
    if a.ship_engines != "none":
        for fr in engine_frames(S):
            kind = fr["kind"]
            if a.ship_engines == "sea-level" and kind != "sea level":
                continue
            spec = EN.RAPTOR3_SL if kind == "sea level" else EN.RAPTOR3_VAC
            spec = dataclasses.replace(spec, exit_diameter=2 * fr["exit_r"])
            jets.append(EN.jet(spec, fr["exit"], fr["dir"], p_amb=p))
            kinds.append("sl" if kind == "sea level" else "vac")
            n_ship += 1
    if a.vac_delay is None:
        a.vac_delay = a.ignition
    print(f"{len(jets)} jets ({n_ship} ship engines: sea-level ramp 0 -> {a.ignition * 1e3:.0f} ms, vacuum "
          f"{a.vac_delay * 1e3:.0f} -> {(a.vac_delay + a.ignition) * 1e3:.0f} ms; exit velocity from the start, "
          f"mass flow with the chamber pressure):")
    seen = set()
    for j in jets:
        e = j["engine"]
        if e["name"] in seen:
            continue
        seen.add(e["name"])
        print(f"  {e['name']}: {e['propellant']}, p_c {e['p_c']/1e5:.0f} bar, T_c {e['T_c']:.0f} K, "
              f"exit {e['exit_diameter']:.2f} m (area ratio {e['area_ratio']:.0f}), M_e {e['M_e']:.2f}, "
              f"V_e {e['V_e']:.0f} m/s, T_e {e['T_e']:.0f} K, p_e {e['p_e']/1e3:.0f} kPa, {e['mdot']:.0f} kg/s, "
              f"thrust here {e['thrust']/1e3:.0f} kN, exhaust {e['molar_mass']:.1f} g/mol")
    engine_info = [{k: (v if isinstance(v, str) else float(v)) for k, v in j["engine"].items()} for j in jets]
    for j in jets:
        j.pop("engine")

    lo = (-12.0, -26.0, -26.0)
    hi = (S.x_nose + 25.0, 26.0, 26.0)
    zones = [Zone((-1.5, -6.5, -6.5), (S.x_nose + 1.0, 6.5, 6.5), a.h, "stack")]
    faces = stretched_faces(lo, hi, 4 * a.h, zones, growth=a.growth)
    print(describe(faces))
    patches, ring_patches = [], []
    x_lo, x_hi = PB.tank_top_x - 2.5, S.x_ship_aft + S.skirt_height + 1.5      # below the dome .. above the bells
    if a.ring_h:
        from rocketcfd.patches import wall_patches
        Rr = a.ring_r
        reg = ((x_lo, -Rr - 1, -Rr - 1), (x_hi, Rr + 1, Rr + 1))
        # a cylinder: the gap between the stages and the plume leaving between the truss tubes
        cyl = lambda X, Y, Z: np.maximum(np.sqrt(Y * Y + Z * Z) - Rr, np.maximum(x_lo - X, X - x_hi))
        ring_patches = wall_patches(faces, a.ring_h, 0.0, sdf=cyl, region=reg, box=(64, 64, 64), inner=1e9)
        patches += ring_patches
    if a.fin_h and a.fins != "none":
        from rocketcfd.patches import wall_patches
        from rocketcfd.vehicles.super_heavy import grid_fins_sdf
        reach = PB.radius + 4.5
        reg = ((PB.fin_x_center - 1.5, -reach, -reach), (PB.fin_x_center + 1.5, reach, reach))
        patches += wall_patches(faces, a.fin_h, 0.4, sdf=lambda X, Y, Z: grid_fins_sdf(X, Y, Z, PB), region=reg,
                                box=(48, 48, 48))
    if a.wall_h:
        from rocketcfd.patches import wall_patches
        ship_aft = lambda X, Y, Z: np.maximum(starship_sdf(X, Y, Z, S), X - (S.x_ship_aft + S.skirt_height + 0.3))
        dome = lambda X, Y, Z: np.maximum(super_heavy_sdf(X, Y, Z, PB), PB.tank_top_x - 0.3 - X)
        walls = lambda X, Y, Z: np.minimum(np.minimum(ring_sdf(X, Y, Z), ship_aft(X, Y, Z)), dome(X, Y, Z))
        reg = ((PB.tank_top_x - 0.3, -S.radius - 0.6, -S.radius - 0.6),
               (S.x_ship_aft + S.skirt_height + 0.3, S.radius + 0.6, S.radius + 0.6))
        patches += wall_patches(faces, a.wall_h, a.wall_shell, sdf=walls, region=reg, box=(a.wall_box,) * 3)
    n = np.prod([len(f) - 1 for f in faces]) + sum(int(np.prod([len(f) - 1 for f in pf])) for pf in patches)
    npt = lambda L: sum(int(np.prod([len(f) - 1 for f in pf])) for pf in L)
    # GPU memory, measured on this solver (Nov 28, grids sharing their per-step scratch): ~64 B per
    # cell counting the two ghost layers (state, primitives, flags), ~10 B per interior cell, ~84 B
    # per interface ghost cell of a patch (its interpolation stencil); the exhaust tracer adds
    # ~12 / 4 / 48 B; plus ~0.6 GB for the CUDA context, the snapshot / wall-sampler buffers and
    # the launch caches
    sz = lambda fc, g: int(np.prod([len(f) - 1 + 2 * g for f in fc]))
    n_ghost = sz(faces, 2) + sum(sz(pf, 2) for pf in patches)
    n_int = sz(faces, 0) + sum(sz(pf, 0) for pf in patches)
    n_halo = sum(sz(pf, 2) - sz(pf, 0) for pf in patches)
    tr = 0 if a.no_tracer else 1                     # the exhaust tracer: rho Y and Y, its stencils
    # LES adds viscosity, wall distance, eddy viscosity and (with RK3) one more stage copy
    les_b = 36.0 if a.les else 0.0
    rk3_b = 20.0 if (a.rk == 3 or (a.rk == 0 and (a.les or a.scheme == "weno5z"))) else 0.0
    mem_gb = ((64.0 + 12.0 * tr + les_b + rk3_b) * n_ghost + (10.0 + 4.0 * tr) * n_int
              + (84.0 + 48.0 * tr) * n_halo + 0.6e9) / 1e9
    gpu_gb = a.gpu_mem
    if not gpu_gb:
        try:
            import torch
            gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
        except Exception:                                    # noqa: BLE001
            gpu_gb = 0.0
    fits = "" if not gpu_gb else (f" of {gpu_gb:.1f} GB: fits" if mem_gb <= 0.8 * gpu_gb else
                                  f" of {gpu_gb:.1f} GB: TOO BIG (keep it under ~{0.8 * gpu_gb:.1f} GB)")
    print(f"{n/1e6:.2f} M cells ({len(patches)} patches: hot-stage cylinder {npt(ring_patches)/1e6:.2f} M, "
          f"wall shell {npt(patches[len(ring_patches):])/1e6:.2f} M), ~{mem_gb:.1f} GB GPU memory{fits}")
    if a.dry_run:
        return None
    if gpu_gb and mem_gb > 0.8 * gpu_gb and not a.allow_oversubscribe:
        raise SystemExit(
            f"the grid needs ~{mem_gb:.1f} GB of GPU memory and the card has {gpu_gb:.1f} GB (with the display and "
            f"Windows on it, plan on ~80 %). Over that, Windows pages GPU memory through system RAM and the run is "
            f"10-30x slower. Use coarser --ring-h / --wall-h or a thinner --wall-shell (python cases/hot_staging.py "
            f"--dry-run ... to size it), or pass --allow-oversubscribe.")
    # the exhaust as its own gas (Raptor's exit gamma and gas constant), mixed with the air by the
    # tracer's exhaust fraction (Li, Reimann & Eggers, Acta Astronaut. 128, 2016)
    e_sl = EN.exit_state(EN.RAPTOR3_SL, p)
    TWO = None if (a.single_gas or a.no_tracer) else dict(gamma=float(e_sl["gamma"]), R=float(e_sl["R"]))
    print("gas: " + (f"two species, exhaust gamma {TWO['gamma']:.3f}, R {TWO['R']:.0f} J/kg/K" if TWO else
                     "single (the exhaust as air)"))
    rk = a.rk if a.rk else (3 if (a.les or a.scheme == "weno5z") else 2)
    visc = dict(model="sutherland") if a.les else None
    turb = dict(model="les", sgs=a.les_sgs, wall_model=True, inflow_ti=a.inflow_ti) if a.les else None
    if a.les:
        print(f"LES: Sutherland viscosity, wall model, sgs={a.les_sgs}, inflow Ti={a.inflow_ti:g}, "
              f"scheme {a.scheme}, SSP-RK{rk}")
    if patches:
        from rocketcfd.patches import PatchGrid
        # the grids share their per-step scratch (RK stage copy, residual, ...): ~25 % less GPU memory
        runner = PatchGrid(faces, patches, fs, sdf=sdf, cfl=a.cfl, jets=jets, share_stage=True, tracer=not a.no_tracer,
                           two_species=TWO, viscous=visc, turbulence=turb, limiter=a.scheme, rk=rk)
        s = runner.base
    else:
        s = runner = Solver(None, None, None, fs, faces=faces, sdf=sdf, cfl=a.cfl, jets=jets, tracer=not a.no_tracer,
                            two_species=TWO, viscous=visc, turbulence=turb, limiter=a.scheme, rk=rk)
    grids = runner.grids if patches else [runner]
    # each ship plume is imposed in the solid cells just inside that bell's exit. Print the
    # finest grid's count so a run that cannot resolve an exit is obvious before the pictures.
    fine = min(grids, key=lambda g_: float(np.min(g_.h)))
    if getattr(fine, "jet_cells", None):
        print("nozzle-exit cells on the finest grid: " + ", ".join(str(n) for n in fine.jet_cells))
    # the largest total enthalpy anything brings in: each engine's exit state as the solver holds
    # it (g/(g-1) p/rho + V^2/2, p/rho = R_exh T_e) and the freestream
    gx = TWO["gamma"] if TWO else 1.4            # the exhaust's gamma as the solver holds it
    h0_in = max([3.5 * 287.05 * T + 0.5 * V * V] +
                [gx / (gx - 1) * float(j_["R"]) * float(j_["T"]) + 0.5 * (float(j_["mach"]) ** 2) * 1.4 * float(j_["R"]) * float(j_["T"])
                 for j_ in jets])
    H_max = a.h0_cap * h0_in if a.h0_cap else None
    for g_ in grids:
        g_.set_state_caps(T_max=a.t_max or None, V_max=a.v_max or None, H_max=H_max)
    if a.t_max or a.v_max or H_max:
        print(f"state caps: model temperature <= {a.t_max:.0f} K, speed <= {a.v_max:.0f} m/s, total enthalpy <= "
              f"{(H_max or 0) / 1e6:.1f} MJ/kg ({a.h0_cap:g} x the engines' {h0_in / 1e6:.2f}) (near-vacuum cells; "
              f"0 turns a cap off)")
    # each engine on the finest grid holding its exit: cells and the density factor that keeps
    # its mass flow and thrust on the staircased exit disk
    for ji, j in enumerate(jets):
        best = None
        for g_ in grids:
            nc = g_.jet_cells[ji] if ji < len(getattr(g_, "jet_cells", [])) else 0
            if nc:
                h_ = float(min(np.min(np.diff(f_)) for f_ in g_.faces))
                if best is None or h_ < best[0]:
                    best = (h_, nc, g_.jet_density_scale[ji])
        if best:
            print(f"  jet {ji}: {best[1]} exhaust cells of {best[0]:.3f} m, density x{best[2]:.3f} for the rated mass flow")
    ship_jet = np.zeros(len(jets), bool)
    ship_jet[len(jets) - n_ship:] = True

    # time step and run length
    # (the summed wave speeds in the hot plume, ~13 km/s with the Raptor 3 exit states, as seen in runs)
    dt_est = min(float(g_.cfl / (13000.0 / g_.h.min())) for g_ in grids)
    nsteps = int(a.time / dt_est) + 1
    chunk = max(10, nsteps // 200)
    print(f"~{nsteps} steps of ~{dt_est:.2e} s")

    # gas pressure and temperature next to the dome, plates, truss and ship aft end
    from rocketcfd import hotstage as HS
    thermo = HS.thermo_constants(T, V, EN.exit_state(EN.RAPTOR3_SL, p), gamma_solver=float(s.gamma), rho_min=a.rho_min,
                                 two_species=bool(TWO))
    print(f"exhaust temperature model: cp_exh {thermo['cp_exh']:.0f} J/kg/K, gas temperature where rho > {a.rho_min:g} kg/m^3")
    wall = HS.WallSampler(grids, HS.part_meshes(S, PB, h=0.06), thermo, S,
                          folder=os.path.join(a.out, "snapshots") if a.snapshots else a.out)
    from rocketcfd import restart
    rst_path = os.path.join(a.out, "restart.npz")
    if a.resume:
        if not os.path.exists(rst_path):
            raise SystemExit(f"--resume: no {rst_path}")
        kind = restart.load(runner, rst_path)
        if kind != "exact":
            raise SystemExit("--resume needs the same options as the run that wrote restart.npz (the grids differ). "
                             "A run started before the Nov 28 update used 48-cell wall tiles: add --wall-box 48.")
        print(f"resuming at t = {s.t * 1e3:.2f} ms, step {s.step_count}")
    elif a.init_from:
        kind = restart.load(runner, a.init_from)
        print(f"started from {a.init_from} ({kind}) at t = {s.t * 1e3:.2f} ms")
    wall._merged = not a.resume                     # (only a resumed run merges with the files in --out)
    hooks = []
    if a.snapshots:
        from rocketcfd.snapshots import SnapshotRecorder
        roi = None if a.snap_roi is None else ((a.snap_roi[0], a.snap_roi[1], a.snap_roi[2]),
                                               (a.snap_roi[3], a.snap_roi[4], a.snap_roi[5]))
        rec = SnapshotRecorder(s, a.out, q, p, ((-1.5, -8.0, -8.0), (S.x_nose + 1.0, 8.0, 8.0)),
                               half=18.0, volume_stride=a.snap_volume, patches=grids[1:],
                               volume_patches=(grids[1:] if (a.close_up or roi is not None)
                                               else [g_ for g_ in grids[1:1 + len(ring_patches)]]),
                               max_patch_cells=a.snap_patch_cells * 1e6, planes_full=True, keep_existing=a.resume,
                               roi=roi, derived=a.snap_derived, jets=jets)
        rec.extras.append(wall.record)
        if not a.resume:
            rec.record(0, 0.0)
        hooks.append((max(1, nsteps // a.snapshots), rec.record))
    else:
        if not a.resume:
            wall.record(0, 0.0)
        hooks.append((max(1, nsteps // 300), wall.record))
    prb = None
    if a.probes:
        from rocketcfd.probes import ProbeRecorder
        from rocketcfd.vehicles.starship import dome_plate_centroids
        cy, cz = dome_plate_centroids(S)["outer plate 1"] if S.ring_style != "vented" else (2.5, 0.0)
        apex = PB.tank_top_x + PB.dome_rise
        pts = {"between the truss tubes, outside": (70.3, S.radius + 1.0, 0.0),
               "between the stages, axis": (0.5 * (apex + S.x_ship_aft + S.sea_level[4]), 0.0, 0.0),
               "above the centre plate": (apex + 0.25, 0.0, 0.0),
               "above an outer plate": (float(PB.tank_top_x + PB.dome_rise * np.sqrt(max(0.0, 1 - (np.hypot(cy, cz) / S.radius) ** 2))) + 0.25, cy, cz),
               "ship aft, outside": (S.x_ship_aft + 4.0, S.radius + 2.0, 0.0),
               "behind the ship's flap": (S.x_ship_aft + 13.0, S.radius + 2.0, 0.0)}
        prb = ProbeRecorder(runner, list(pts.values()), a.out, names=list(pts))
        if a.resume and os.path.exists(os.path.join(a.out, "probes.npz")):
            prb._saved = 1                                   # append to the earlier part's file
        # every ~20 us of flow (50 kHz), not every step: each sample makes the CPU wait for the GPU
        hooks.append((max(1, int(round(2e-5 / dt_est))), prb.record))
    snap = None
    if hooks:
        import math
        per = 0
        for e_, _ in hooks:
            per = math.gcd(per, int(e_))

        def _hook(step, t_):
            for every, fn in hooks:
                if step % every == 0:
                    fn(step, t_)
        snap = (max(per, 1), _hook)

    # ship engines ramp up with time (set per chunk), the sea-level ones first, the vacuum ones
    # a.vac_delay later; booster engines run throughout
    kinds_a = np.array(kinds)

    def set_throttle(t_):
        th_sl = float(np.clip(t_ / max(a.ignition, 1e-9), 0.0, 1.0))
        th_vac = float(np.clip((t_ - a.vac_delay) / max(a.ignition, 1e-9), 0.0, 1.0))
        vals = np.where(kinds_a == "sl", th_sl, np.where(kinds_a == "vac", th_vac, 1.0)).astype(np.float32)
        for g_ in grids:
            g_.jet_throttle = vals
        return th_sl, (th_vac if (kinds_a == "vac").any() else th_sl)

    hist = []
    if a.resume and os.path.exists(os.path.join(a.out, "loads.json")):
        with open(os.path.join(a.out, "loads.json")) as fh:
            hist = [tuple(r) for r in json.load(fh).get("history", []) if r[1] <= s.t + 1e-12]
    t0 = time.time()
    t_ckpt = time.time()
    meta = dict(alt=a.alt, mach=a.mach, ring=a.ring, ring_h=a.ring_h, wall_h=a.wall_h, ignition=a.ignition,
                vac_delay=a.vac_delay, full_thrust_t=a.ignition + (a.vac_delay if (kinds_a == "vac").any() else 0.0),
                sl_cant=a.sl_cant, vac_cant=a.vac_cant, gap=a.gap,
                booster_engines=a.booster_engines, ship_engines=a.ship_engines, **thermo)

    def write_loads():
        res = dict(condition=dict(alt=a.alt, mach=a.mach, aoa=a.aoa, V=V, q=q, p=p, rho=rho, T=T),
                   gas="two-species" if TWO else "single",
                   geometry=dict(ring=a.ring, sl_cant=a.sl_cant, vac_cant=a.vac_cant, gap=a.gap, fins=a.fins,
                                 flap_sweep=S.flap_sweep, cad=S.cad),
                   grid=dict(h=a.h, ring=a.ring, ring_h=a.ring_h, wall_h=a.wall_h,
                             cells=int(sum(np.prod(g_.n) for g_ in grids)), steps=s.step_count,
                             wall_s=time.time() - t0, solver="explicit time-accurate"),
                   jets=dict(n=len(jets), ship=n_ship, ignition=a.ignition, vac_delay=a.vac_delay,
                             full_thrust_t=meta["full_thrust_t"], engines=engine_info),
                   history=hist)
        with open(f"{a.out}/loads.json", "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        return res

    def checkpoint():
        tmp = rst_path[:-4] + "_tmp.npz"
        restart.save(runner, tmp)
        os.replace(tmp, rst_path)
        if prb is not None:
            prb.save()
        wall.save(a.out, meta=meta, vtk=False)
        write_loads()
        print(f"checkpoint: {rst_path} at t = {s.t * 1e3:.2f} ms (continue with the same command plus --resume)",
              flush=True)
    x_split = S.x_aft - 0.05 if a.gap < 0.4 else S.x_aft + 0.02         # (the RVacs hang 0.3 m below the ship)
    parts = {"ship": (0, x_split, 1e9), "booster": (0, -10.0, x_split)}
    REF = dict(S_ref=63.6, L_ref=72.3, x_ref=(0.4 * 72.3, 0.0, 0.0))
    done = 0
    t_start = s.t
    recent = []                    # (wall time, simulated time) per chunk, for the time to go
    warned_dt = 0.0
    while s.t < a.time - 1e-12:
        # the step count is an estimate (the plume's speed of sound sets dt): run to the time
        k = chunk
        if done:
            k = max(1, min(chunk, int(np.ceil((a.time - s.t) / ((s.t - t_start) / done)))))
        thr, thr_v = set_throttle(s.t)
        if patches:
            runner.run_explicit(k, chunk=k, first_order_steps=50, time_accurate=True, snapshot=snap)
        else:
            s.run(k, chunk=k, first_order_steps=50, steady=False, snapshot=snap)
        done += k
        recent.append((time.time(), s.t))
        recent = recent[-6:]
        # a collapsed time step: say which cell sets it (a near-vacuum cell running away, usually)
        if len(recent) >= 2:
            dt_now = (recent[-1][1] - recent[-2][1]) / max(k, 1)
            if dt_now < 0.25 * dt_est and time.time() - warned_dt > 600:
                warned_dt = time.time()
                try:
                    fc = max((g_.fastest_cell() for g_ in grids), key=lambda d: d["rate"])
                    print(f"WARNING time step {dt_now:.2e} s, {dt_est / max(dt_now, 1e-30):.0f}x below the estimate; "
                          f"set by the cell at x {fc['x']:.2f} y {fc['y']:.2f} z {fc['z']:.2f} m "
                          f"({fc['h']:.3f} m): rho {fc['rho']:.2e} kg/m^3, p {fc['p']:.3g} Pa, "
                          f"speed {fc['speed']:.0f} m/s, model T {fc['T']:.3g} K", flush=True)
                except Exception as e:                       # noqa: BLE001
                    print("WARNING time step collapsed; fastest-cell report failed:", e, flush=True)
        ld = runner.loads(**REF, parts=parts)
        Fs, Fb = ld["parts"]["ship"]["F"], ld["parts"]["booster"]["F"]
        hist.append((s.step_count, s.t, thr, float(Fs[0]), float(Fb[0])))
        el = time.time() - t0
        # time to go from the recent pace (the time step changes as the plume develops)
        if len(recent) >= 2 and recent[-1][1] > recent[0][1]:
            rate = (recent[-1][1] - recent[0][1]) / max(recent[-1][0] - recent[0][0], 1e-9)
        else:
            rate = (s.t - t_start) / max(el, 1e-9)
        eta = max(a.time - s.t, 0.0) / rate / 3600 if rate > 0 else float("nan")
        togo = f"~{eta:.1f} h to go" if eta >= 1 else f"~{eta * 60:.0f} min to go"
        print(f"step {s.step_count:6d}  t = {s.t*1e3:7.2f} ms  engines SL {thr:4.2f} vac {thr_v:4.2f}  axial force: ship {Fs[0]/1e3:+9.1f} kN, "
              f"booster {Fb[0]/1e3:+9.1f} kN   ({el:.0f} s, {togo})", flush=True)
        if a.checkpoint_min and time.time() - t_ckpt > 60 * a.checkpoint_min:
            checkpoint()
            t_ckpt = time.time()
    if prb is not None:
        prb.save()
    if a.snapshots:
        rec.close()
    wall.save(a.out, meta=meta)
    f = runner.fields(0) if patches else s.fields()
    write_vtk(f, f"{a.out}/flow.vtk")
    if patches:
        runner.write_patches_vtm(f"{a.out}/flow_patches.vtm")
    restart.save(runner, rst_path)
    from rocketcfd.visual3d import surface_pressure, write_vtk_surface
    xyz, tris, cp_s = surface_pressure(s, q, ((-1.5, -9.0, -9.0), (S.x_nose + 0.5, 9.0, 9.0)),
                                       grids=runner.grids if patches else None)
    write_vtk_surface(f"{a.out}/surface_cp.vtk", xyz, tris, cp_s)
    res = write_loads()
    print(f"wrote {a.out}: flow.vtk, surface_cp.vtk, loads.json, hotstage.json, hotstage_peaks.npz, hotstage_*.vtk"
          + (", snapshots/" if a.snapshots else ""))
    return res


if __name__ == "__main__":
    main()
