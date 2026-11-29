"""Booster film, 'wind' style: the air itself.

A steel booster on a dark background, and the air: nothing else (no pressure colours, no
schlieren plane, no shock sheets; vortex surfaces only with --vortices). Thousands of thin streamlines start on a plane upstream and
are drawn as dashes running along them, so the air is seen moving in, bending through the bow
shock and round the body and grid fins. They are faint where the air is undisturbed and light up
where the body deflects or slows it, so only the air that interacts with the booster is clearly
seen. The vortices the flow sheds (Q-criterion surfaces, smoothed) glow warm, coloured by how
fast they spin. A photographic bloom over the whole.

  python -m rocketcfd.windfilm results/sh_les                       film (needs 3-D snapshots)
  python -m rocketcfd.windfilm results/sh_les --still-frame 60 --out wind.png
"""
import glob
import json
import os

import numpy as np


def _levels(mesh, snap):
    """[(axes, {u, v, w})] for the base grid and its patches."""
    from .cinematic import _fill_solid
    sol = mesh["vol_solid"].astype(bool)
    out = [((mesh["vx"].astype(float), mesh["vy"].astype(float), mesh["vz"].astype(float)),
            {c: np.where(sol, 0.0, snap[f"vol_{c}"].astype(np.float32).astype(float)) for c in "uvw"})]
    for k in range(int(mesh.get("n_patches", 0))):
        if f"p{k}_u" not in snap:
            continue
        sk = mesh[f"p{k}_solid"].astype(bool)
        out.append(((mesh[f"p{k}_x"].astype(float), mesh[f"p{k}_y"].astype(float), mesh[f"p{k}_z"].astype(float)),
                    {c: np.where(sk, 0.0, snap[f"p{k}_{c}"].astype(np.float32).astype(float)) for c in "uvw"}))
    return out


def _resample(levels, box, n_max=3.0e6):
    """Velocity on a uniform grid over box (x0, x1, y0, y1, z0, z1): (axes, U (3, nx, ny, nz), h)."""
    from .cinematic import _FinestGrid
    ext = np.array([box[1] - box[0], box[3] - box[2], box[5] - box[4]])
    h = float((np.prod(ext) / n_max) ** (1 / 3))
    axes = [np.arange(box[2 * d], box[2 * d + 1] + 0.5 * h, h) for d in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    fg = _FinestGrid(levels)
    U = np.stack([fg(c, P).reshape(X.shape) for c in "uvw"])
    return axes, U, h


def _q_criterion(U, h):
    g = [[np.gradient(U[i], h, axis=j) for j in range(3)] for i in range(3)]
    S2 = sum((0.5 * (g[i][j] + g[j][i])) ** 2 for i in range(3) for j in range(3))
    O2 = sum((0.5 * (g[i][j] - g[j][i])) ** 2 for i in range(3) for j in range(3))
    wx, wy, wz = g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]
    return 0.5 * (O2 - S2), np.sqrt(wx * wx + wy * wy + wz * wz)


def render_wind(folder, out, width=1920, height=1080, fps=30, tween=4, still_frame=None, n_lines=1800,
                q_frac=0.985, start=0, title=None, progress=None, dash_speed=None, vortices=False, camera="dolly"):
    """camera: 'dolly' (three-quarter view, drifting along the body) or 'flyalong' (close, from
    the engines up to the grid fins, easing in and the air slowing to a third near the fins)."""
    import pyvista as pv
    from .cinematic import vehicle_meshes
    from .hotstage_movie import bloom
    meta = {}
    if os.path.exists(os.path.join(folder, "loads.json")):
        with open(os.path.join(folder, "loads.json")) as fh:
            meta = json.load(fh)
    body, fins = vehicle_meshes(meta)
    sd = os.path.join(folder, "snapshots")
    mesh = dict(np.load(os.path.join(sd, "mesh.npz")))
    if "vx" not in mesh:
        raise SystemExit("needs 3-D snapshots: run with --snapshots N --snap-volume 1")
    files = sorted(glob.glob(os.path.join(sd, "snap_*.npz")))[start:]
    bb = body.bounds
    L = bb[1] - bb[0]
    R = 0.5 * max(bb[3] - bb[2], bb[5] - bb[4])
    # freestream: the velocity far upstream in the first snapshot
    lv0 = _levels(mesh, dict(np.load(files[0])))
    (ax0, f0) = lv0[0]
    Vinf = np.array([np.median(f0[c][[0, -1]]) for c in "uvw"])
    cand = [np.array([np.median(f0[c][0]) for c in "uvw"]), np.array([np.median(f0[c][-1]) for c in "uvw"])]
    Vinf = max(cand, key=lambda v: np.linalg.norm(v))
    Vmag = float(np.linalg.norm(Vinf))
    vhat = Vinf / max(Vmag, 1e-9)
    # the region drawn: the body with room for the bow shock upstream and the near wake
    pad = np.array([0.18 * L, 3.2 * R, 3.2 * R])
    lo = np.array([bb[0], bb[2], bb[4]]) - pad
    hi = np.array([bb[1], bb[3], bb[5]]) + pad
    for d in range(3):
        lo[d] = max(lo[d], ax0[d][0])
        hi[d] = min(hi[d], ax0[d][-1])
    box = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    # seeds: on the faces of the box the air comes in through, each face by the air entering it
    # (the head-on face and, at an angle of attack, the windward side), just inside the box
    ctr = 0.5 * (lo + hi)
    rng = np.random.default_rng(7)
    faces_, w_ = [], []
    for d in range(3):
        for side, nrm in ((0, 1.0), (1, -1.0)):           # inward normal +/- along axis d
            flux = vhat[d] * nrm
            if flux <= 0.05:
                continue
            o = [k for k in range(3) if k != d]
            area = (hi[o[0]] - lo[o[0]]) * (hi[o[1]] - lo[o[1]])
            faces_.append((d, side, o))
            w_.append(flux * area)
    w_ = np.array(w_) / np.sum(w_)
    seeds = []
    for (d, side, o), wk in zip(faces_, w_):
        m_ = int(round(n_lines * wk))
        pts = np.empty((m_, 3))
        pts[:, d] = (lo[d] if side == 0 else hi[d]) + (1 if side == 0 else -1) * 0.02 * (hi[d] - lo[d])
        for k in o:
            pts[:, k] = rng.uniform(lo[k], hi[k], m_)
        seeds.append(pts)
    seeds = np.concatenate(seeds)
    phase0 = rng.uniform(0, 1, len(seeds))

    n = len(files)
    frames = [(i, k / tween) for i in range(n - 1) for k in range(tween)] + [(n - 1, 0.0)]
    n_all = len(frames)
    if still_frame is not None:
        frames = [frames[min(still_frame, len(frames) - 1)]]
    cache = {}

    def fields(i):
        if i not in cache:
            if len(cache) > 2:
                cache.pop(min(cache))
            cache[i] = _resample(_levels(mesh, dict(np.load(files[i]))), box)
        return cache[i]

    pl = pv.Plotter(off_screen=True, window_size=(width, height))
    pl.set_background("#020309", top="#0d1626")
    try:
        pl.enable_anti_aliasing("ssaa")
    except Exception:                                      # noqa: BLE001
        pass
    pl.remove_all_lights()
    pl.add_light(pv.Light(position=(ctr[0] + 0.3 * L, -2.5 * L, 1.5 * L), focal_point=tuple(ctr), intensity=0.9))
    pl.add_light(pv.Light(position=(ctr[0] - L, 2 * L, -0.5 * L), focal_point=tuple(ctr), intensity=0.35,
                          color="#9db8ff"))
    writer = None
    if still_frame is None:
        import imageio.v2 as imageio
        writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=None, bitrate=None, macro_block_size=8,
                                    ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"])
    steel = None
    lam = 0.09 * L                                          # dash spacing
    dash_speed = dash_speed or 0.55 * L                     # dashes per second of film, in metres
    t_dash = 0.0                                            # film time the dashes have run (slow motion)
    for fi, (i, fr) in enumerate(frames):
        k_cam = fi / max(n_all - 1, 1) if still_frame is None else min(still_frame, n_all - 1) / max(n_all - 1, 1)
        p_cam = np.sin(0.5 * np.pi * k_cam)                 # fly-along: eases in toward the fins
        if fi:
            t_dash += (1.0 - (0.67 * p_cam ** 3 if camera == "flyalong" else 0.0)) / fps
        axes, UA, h = fields(i)
        if fr:
            _, UB, _ = fields(min(i + 1, n - 1))
            U = (1 - fr) * UA + fr * UB
        else:
            U = UA
        img = pv.ImageData(dimensions=[len(a_) for a_ in axes], spacing=(h, h, h), origin=(axes[0][0], axes[1][0], axes[2][0]))
        img.point_data["V"] = np.stack([U[c].ravel(order="F") for c in range(3)], -1)
        # streamlines through this instant's flow
        src = pv.PolyData(seeds)
        sl = img.streamlines_from_source(src, vectors="V", integration_direction="forward", max_steps=4000,
                                         initial_step_length=0.5, step_unit="cl", terminal_speed=0.02 * Vmag,
                                         max_length=4.0 * L)
        pl.clear_actors()
        if sl.n_points:
            Vp = np.asarray(sl.point_data["V"])
            sp = np.linalg.norm(Vp, axis=1)
            dirdev = np.linalg.norm(Vp / np.maximum(sp[:, None], 1e-9) - vhat, axis=1)
            slow = np.clip(1.0 - sp / Vmag, 0.0, 1.0)
            dev = np.clip(1.8 * dirdev + 1.2 * slow, 0.0, 1.0)
            s_ = np.asarray(sl.point_data["IntegrationTime"]) * Vmag          # ~arc length along the line
            # line id of every point, for a per-line dash phase
            lid = np.zeros(sl.n_points, int)
            arr = np.asarray(sl.lines)
            pos, c = 0, 0
            while pos < len(arr):
                nn = arr[pos]
                lid[arr[pos + 1:pos + 1 + nn]] = c
                pos += nn + 1
                c += 1
            ph = phase0[lid % len(phase0)]
            t_film = t_dash
            u = np.mod((s_ - dash_speed * t_film) / lam + ph, 1.0)
            dash = np.clip(1.0 - np.abs(u - 0.5) * 3.2, 0.0, 1.0) ** 1.5      # a bright dash with a soft tail
            fade_in = np.clip(s_ / (0.15 * L), 0.0, 1.0)
            # the air between the camera (on the -y side) and the booster fades out, so the
            # streaks show the flow round the body instead of veiling it
            P_ = np.asarray(sl.points)
            near = np.clip((-P_[:, 1] - (0.3 if camera != "flyalong" else 0.15) * R) / (0.9 * R), 0.0, 1.0)
            alpha = (0.07 + 0.93 * dev) * (0.25 + 0.75 * dash) * fade_in * (1.0 - 0.92 * near)
            cool = np.array([0.55, 0.72, 1.0])
            white = np.array([1.0, 1.0, 1.0])
            warm = np.array([1.0, 0.78, 0.52])
            col = cool[None] * (1 - dev[:, None]) + white[None] * dev[:, None]
            col = col * (1 - 0.7 * slow[:, None]) + warm[None] * 0.7 * slow[:, None]
            rgba = np.concatenate([col, alpha[:, None]], 1)
            sl.point_data["rgba"] = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
            pl.add_mesh(sl, scalars="rgba", rgba=True, line_width=1.6, render=False)
        # vortices (off by default: the film is about the air)
        Q, om = _q_criterion(U, h) if vortices else (np.zeros(1), None)
        qpos = Q[Q > 0]
        if vortices and qpos.size:
            lev = float(np.quantile(qpos, q_frac))
            img.point_data["Q"] = Q.ravel(order="F")
            img.point_data["om"] = om.ravel(order="F")
            vort = img.contour([lev], scalars="Q")
            if vort.n_points:
                vort = vort.smooth(n_iter=40, relaxation_factor=0.1)
                omc = float(np.quantile(om[Q > lev], 0.95)) if np.any(Q > lev) else 1.0
                pl.add_mesh(vort, scalars="om", cmap="inferno", clim=[0.2 * omc, 1.2 * omc], opacity=0.8,
                            smooth_shading=True, specular=0.4, specular_power=20, show_scalar_bar=False,
                            ambient=0.35, render=False)
        if steel is None:
            from .cinematic import steel_texture, with_steel_uv
            tex, _ = steel_texture(length=L)
            steel = (with_steel_uv(body, bb[0], L), tex)
        pl.add_mesh(steel[0], texture=steel[1], smooth_shading=True, specular=0.7, specular_power=40, diffuse=0.8,
                    ambient=0.15, render=False)
        for m_ in list(fins):
            pl.add_mesh(m_, color="#b9bec6", smooth_shading=True, specular=0.6, specular_power=40, diffuse=0.75,
                        ambient=0.12, render=False)
        # camera: three-quarter view from below the windward side, dollying along the body
        if camera == "flyalong":
            # close to the hull, travelling from the engine end to the fins and swinging round
            # from beside the body to a look back down it
            focus = np.array([bb[0] + (0.12 + 0.76 * p_cam) * L, ctr[1], ctr[2]])
            az = np.radians(-100.0 + 45.0 * p_cam)
            dist = (0.42 - 0.12 * p_cam) * L
            eye = focus + np.array([dist * np.sin(np.radians(25.0)) * (1.0 - 2.2 * p_cam),
                                    dist * np.cos(-az - np.pi / 2), 0.35 * dist])
            eye[1] = focus[1] - abs(eye[1] - focus[1])          # stay on the near (-y) side
            pl.camera_position = [tuple(eye), tuple(focus), (0.0, 0.0, 1.0)]
            pl.camera.view_angle = 42.0
        else:
            k = k_cam
            focus = np.array([bb[0] + (0.38 + 0.2 * k) * L, ctr[1], ctr[2]])
            eye = focus + 1.3 * np.array([-0.5 * L + 0.45 * L * k, -0.85 * L, 0.38 * L])
            pl.camera_position = [tuple(eye), tuple(focus), (0.0, 0.0, 1.0)]
            pl.camera.view_angle = 34.0
        pl.add_text(title or "Super Heavy coming home: the air around it", position="upper_left", font_size=13,
                    color="#d8dde6")
        pl.add_text("air from upstream, brighter where the booster turns or slows it"
                    + (";  surfaces: vortices, coloured by spin" if vortices else ""), position="lower_left",
                    font_size=9, color="#8b93a0")
        pl.render()
        frame = bloom(pl.screenshot(return_img=True)[:, :, :3], strength=0.7, threshold=0.55)
        if writer is None:
            import imageio.v2 as imageio
            imageio.imwrite(out, frame)
        else:
            writer.append_data(frame)
        if progress:
            progress(fi + 1, len(frames))
    if writer is not None:
        writer.close()
    pl.close()
    return out


def render_unsteadiness(folder, out, start=0, width=1920, height=1080, title=None):
    """Where the flow is unsteady: the pressure fluctuation p' rms / q over the recorded snapshots
    as a glowing volume around the steel booster, the near half clipped away at the symmetry
    plane (NASA LAVA shows its launch-abort and pad simulations this way). A still image."""
    import pyvista as pv
    from .cinematic import vehicle_meshes, _pressure, _FinestGrid
    from .hotstage_movie import bloom
    meta = {}
    if os.path.exists(os.path.join(folder, "loads.json")):
        with open(os.path.join(folder, "loads.json")) as fh:
            meta = json.load(fh)
    body, fins = vehicle_meshes(meta)
    sd = os.path.join(folder, "snapshots")
    mesh = dict(np.load(os.path.join(sd, "mesh.npz")))
    files = sorted(glob.glob(os.path.join(sd, "snap_*.npz")))[start:]
    if len(files) < 4:
        raise SystemExit("needs at least 4 snapshots with 3-D fields (--snapshots N --snap-volume 1)")
    q_inf = float(mesh.get("q_inf", 1.0))
    sol = mesh["vol_solid"].astype(bool)
    s1 = s2 = None
    for f in files:
        sn = dict(np.load(f))
        u, v, w = (sn[f"vol_{c}"].astype(np.float32).astype(float) for c in "uvw")
        pp = _pressure(sn["vol_dp"].astype(np.float32), sn["vol_rho"].astype(float), u, v, w, mesh)
        s1 = pp if s1 is None else s1 + pp
        s2 = pp * pp if s2 is None else s2 + pp * pp
    n = len(files)
    rms = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0)) / max(q_inf, 1e-9)
    rms[sol] = 0.0
    axes = (mesh["vx"].astype(float), mesh["vy"].astype(float), mesh["vz"].astype(float))
    bb = body.bounds
    L = bb[1] - bb[0]
    R = 0.5 * max(bb[3] - bb[2], bb[5] - bb[4])
    pad = np.array([0.2 * L, 3.0 * R, 3.0 * R])
    lo = np.maximum(np.array([bb[0], bb[2], bb[4]]) - pad, [a_[0] for a_ in axes])
    hi = np.minimum(np.array([bb[1], bb[3], bb[5]]) + pad, [a_[-1] for a_ in axes])
    lo[1] = 0.0                                             # the near half (y < 0) clipped away
    h = float((np.prod(hi - lo) / 2.5e6) ** (1 / 3))
    g = [np.arange(lo[d], hi[d] + 0.5 * h, h) for d in range(3)]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    val = _FinestGrid([(axes, dict(r=rms))])("r", P)
    img = pv.ImageData(dimensions=[len(a_) for a_ in g], spacing=(h, h, h), origin=tuple(lo))
    img.point_data["r"] = np.nan_to_num(val.reshape(X.shape).ravel(order="F"), nan=0.0).astype(np.float32)
    top = float(np.percentile(rms[~sol], 99.7)) or 1.0
    pl = pv.Plotter(off_screen=True, window_size=(width, height))
    pl.set_background("#020309", top="#0d1626")
    pl.add_volume(img, scalars="r", cmap="magma", clim=[0.02 * top, top], opacity=[0, 0.02, 0.08, 0.2, 0.35, 0.5],
                  shade=False, show_scalar_bar=False)
    near = lambda m_: m_.clip(normal=(0, -1, 0), origin=(0, 0, 0), invert=False)
    for m_ in [body] + list(fins):
        cut = m_.clip(normal=(0, 1, 0), origin=(0, 0, 0), invert=False)   # keep y > 0 solid
        if cut.n_points:
            pl.add_mesh(cut, color="#c4c8ce", smooth_shading=True, specular=0.6, specular_power=40, ambient=0.15)
        nr = near(m_)
        if nr.n_points:
            pl.add_mesh(nr, color="#c4c8ce", opacity=0.12, smooth_shading=True)
    ctr = np.array([bb[0] + 0.5 * L, 0.0, 0.0])
    pl.camera_position = [tuple(ctr + np.array([-0.15 * L, -1.15 * L, 0.35 * L])), tuple(ctr), (0, 0, 1)]
    pl.camera.view_angle = 32.0
    pl.add_text(title or "Where the flow is unsteady: pressure fluctuation around Super Heavy", position="upper_left",
                font_size=13, color="#d8dde6")
    pl.add_text(f"p' rms / q over {n} snapshots (up to {top:.2f}); near half clipped at the symmetry plane",
                position="lower_left", font_size=9, color="#8b93a0")
    pl.render()
    import imageio.v2 as imageio
    imageio.imwrite(out, bloom(pl.screenshot(return_img=True)[:, :, :3], strength=0.6, threshold=0.5))
    pl.close()
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tween", type=int, default=4, help="film frames per snapshot interval")
    ap.add_argument("--still-frame", type=int, default=None)
    ap.add_argument("--lines", type=int, default=1800, help="streamlines")
    ap.add_argument("--vortices", action="store_true", help="also the vortex surfaces (Q-criterion)")
    ap.add_argument("--q-frac", type=float, default=0.985, help="vortex level: quantile of positive Q")
    ap.add_argument("--start", type=int, default=0, help="first snapshot")
    ap.add_argument("--camera", choices=["dolly", "flyalong"], default="dolly",
                    help="flyalong: close along the hull from the engines to the grid fins, slow motion at the fins")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--title", default=None)
    ap.add_argument("--unsteady", action="store_true",
                    help="instead: a still of the pressure fluctuation (p' rms) volume over the snapshots (LES runs)")
    a = ap.parse_args(argv)
    if a.unsteady:
        out = a.out or os.path.join(a.folder, "unsteadiness.png")
        render_unsteadiness(a.folder, out, start=a.start, width=a.width, height=a.height, title=a.title)
        print(f"wrote {out}")
        return
    stem = "wind" if a.camera == "dolly" else "wind_flyalong"
    out = a.out or os.path.join(a.folder, stem + (".png" if a.still_frame is not None else ".mp4"))
    render_wind(a.folder, out, a.width, a.height, tween=a.tween, still_frame=a.still_frame, n_lines=a.lines,
                q_frac=a.q_frac, start=a.start, title=a.title, vortices=a.vortices, camera=a.camera,
                progress=lambda i, n: print(f"frame {i}/{n}", flush=True) if i % 20 == 0 or i == n else None)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
