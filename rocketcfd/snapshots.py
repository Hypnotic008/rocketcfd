"""Snapshots during a run, for animations of the flow developing.

Each snapshot is small: surface Cp at the body-surface vertices (gathered on the GPU),
Mach on the two planes through the booster axis (x-z: rudder fin / tower side; x-y: catch
fins), and optionally a coarse 3-D Mach field. Saved as float16 .npz files in
<run folder>/snapshots/, played back by `python -m rocketcfd.viewer <folder> --movie evolve`.

For a physically time-accurate movie run with --time-accurate (global time step, every
cell every step); in steady mode the frames show the path to convergence instead.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

NG = 2


class SnapshotRecorder:
    def __init__(self, solver, folder, q_inf, p_inf, region, half=15.0, volume_stride=0, patches=None,
                 max_patch_cells=8e6, planes_full=False, volume_patches=None, keep_existing=False,
                 roi=None, derived=False, jets=None):
        from skimage.measure import marching_cubes
        self.s = solver
        # planes_full: pressure (float32) and speed on the axis planes too, not only density
        # (hot staging: temperature and pressure films). extras: callables returning more
        # fields for each snapshot (e.g. rocketcfd.hotstage.WallSampler)
        self.planes_full = planes_full
        self.extras = []
        self.dir = os.path.join(folder, "snapshots")
        os.makedirs(self.dir, exist_ok=True)
        n_old = 0
        for f in sorted(os.listdir(self.dir)):
            if f.startswith("snap_"):
                if keep_existing:                # a resumed run: carry on numbering after them
                    n_old += 1
                else:
                    os.remove(os.path.join(self.dir, f))
        self.q, self.p_inf = q_inf, p_inf
        ax = solver.axes
        shape = solver.phi.shape
        # body surface (fixed geometry) and its trilinear gather stencil
        rng = [np.flatnonzero((ax[d] >= region[0][d]) & (ax[d] <= region[1][d])) for d in range(3)]
        sl = tuple(slice(r[0], r[-1] + 1) for r in rng)
        v, faces, _, _ = marching_cubes(solver.phi[sl], 0.0)
        idx = v + np.array([r[0] for r in rng])
        xyz = np.stack([np.interp(idx[:, d], np.arange(len(ax[d])), ax[d]) for d in range(3)], 1)
        i0 = np.floor(idx).astype(np.int64)
        fr = idx - i0
        corners, weights = [], []
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    ii = np.minimum(i0[:, 0] + a, shape[0] - 1)
                    jj = np.minimum(i0[:, 1] + b, shape[1] - 1)
                    kk = np.minimum(i0[:, 2] + c, shape[2] - 1)
                    corners.append(np.ravel_multi_index((ii, jj, kk), shape))
                    weights.append((fr[:, 0] if a else 1 - fr[:, 0]) * (fr[:, 1] if b else 1 - fr[:, 1])
                                   * (fr[:, 2] if c else 1 - fr[:, 2]))
        dev = solver.device
        self.c_t = torch.as_tensor(np.stack(corners, 1), device=dev)
        self.w_t = torch.as_tensor(np.stack(weights, 1), dtype=solver.dtype, device=dev)
        # the two planes through the axis, cropped to +/- half around the vehicle
        x, y, z = (a_[NG:-NG] for a_ in ax)
        self.jy0 = int(np.argmin(np.abs(y))) + NG
        self.kz0 = int(np.argmin(np.abs(z))) + NG
        self.jr = np.flatnonzero(np.abs(y) <= half) + NG
        self.kr = np.flatnonzero(np.abs(z) <= half) + NG
        self.ir = np.arange(NG, NG + len(x))
        solid = ~solver.fluid
        mesh = dict(xyz=xyz.astype(np.float32), faces=faces.astype(np.int32),
                    x=x.astype(np.float32), y=ax[1][self.jr].astype(np.float32), z=ax[2][self.kr].astype(np.float32),
                    solid_xz=solid[self.ir][:, self.jy0][:, self.kr], solid_xy=solid[self.ir][:, self.jr][:, :, self.kz0],
                    q_inf=q_inf, p_inf=p_inf)
        self.vs = volume_stride
        self.derived = bool(derived)
        self.roi = roi
        if volume_stride:
            # roi = ((x0, y0, z0), (x1, y1, z1)): record the native cells inside that box.
            # --snap-volume 1 with a camera ROI keeps the solver resolution instead of the
            # default +/- half crop (and instead of a coarse uniform resample later).
            if roi is not None:
                (x0, y0, z0), (x1, y1, z1) = roi
                self.ir = np.flatnonzero((x >= x0) & (x <= x1)) + NG
                self.jr = np.flatnonzero((y >= y0) & (y <= y1)) + NG
                self.kr = np.flatnonzero((z >= z0) & (z <= z1)) + NG
                if min(len(self.ir), len(self.jr), len(self.kr)) < 2:
                    raise ValueError("snap ROI does not overlap the recorded grid")
            self.vi = self.ir[::volume_stride]
            self.vj = self.jr[::volume_stride]
            self.vk = self.kr[::volume_stride]
            mesh.update(vx=ax[0][self.vi].astype(np.float32), vy=ax[1][self.vj].astype(np.float32),
                        vz=ax[2][self.vk].astype(np.float32),
                        vol_solid=solid[self.vi][:, self.vj][:, :, self.vk], rho_inf=float(solver.W_inf[0]),
                        gamma=float(solver.gamma))
        # refinement patches (e.g. the 6 cm grids around the fins): their interiors at the same
        # stride, so 3-D movies can draw the flow through the fins from the finest grid
        self.patches = []
        vpatches = patches if volume_patches is None else volume_patches   # (a subset for the 3-D volumes)
        if volume_stride and vpatches:
            total = 0
            # finest first: if the cap bites, the coarse patches (hull shell, adapted) go first
            vpatches = sorted(vpatches, key=lambda g_: float(np.min([np.min(np.diff(a_)) for a_ in g_.axes])))
            for g in vpatches:
                ii = []
                for d, a_ in enumerate(g.axes):
                    sel = np.arange(NG, len(a_) - NG)
                    if self.roi is not None:
                        lo_r, hi_r = self.roi[0][d], self.roi[1][d]
                        sel = sel[(a_[sel] >= lo_r) & (a_[sel] <= hi_r)]
                    ii.append(sel[::volume_stride])
                if any(len(a_) < 1 for a_ in ii):
                    continue
                n = int(np.prod([len(a_) for a_ in ii]))
                if total + n > max_patch_cells:
                    print(f"snapshots: patch volumes capped at {max_patch_cells / 1e6:.0f} M cells "
                          f"({len(self.patches)} of {len(vpatches)} patches recorded; raise --snap-patch-cells "
                          f"or --snap-volume to keep them all)")
                    break
                total += n
                k = len(self.patches)
                mesh.update({f"p{k}_x": g.axes[0][ii[0]].astype(np.float32),
                             f"p{k}_y": g.axes[1][ii[1]].astype(np.float32),
                             f"p{k}_z": g.axes[2][ii[2]].astype(np.float32),
                             f"p{k}_solid": (~g.fluid)[ii[0]][:, ii[1]][:, :, ii[2]]})
                self.patches.append((g, ii))
            mesh["n_patches"] = len(self.patches)
        # the two planes through the axis at full resolution on every patch that reaches them
        # (2-D, so cheap): sharp schlieren films from the finest grid, whatever the volume stride
        self.plane_patches = []
        for g in (patches or []):
            k = len(self.plane_patches)
            inn = [np.arange(NG, len(a_) - NG) for a_ in g.axes]
            ent = {}
            for name, d in (("xy", 2), ("xz", 1)):
                c = g.axes[d][inn[d]]
                j = int(np.argmin(np.abs(c)))
                h = float(np.max(np.diff(c))) if len(c) > 1 else 1.0
                if abs(c[j]) <= 0.5 * h + 1e-9:
                    ent[name] = int(inn[d][j])
            if not ent:
                continue
            for name, jj in ent.items():
                b = 1 if name == "xy" else 2
                mesh[f"pp{k}_{name}_a"] = g.axes[0][inn[0]].astype(np.float32)
                mesh[f"pp{k}_{name}_b"] = g.axes[b][inn[b]].astype(np.float32)
                sol = ~g.fluid
                mesh[f"pp{k}_{name}_solid"] = (sol[inn[0]][:, inn[1], jj] if name == "xy" else sol[inn[0]][:, jj][:, inn[2]])
            self.plane_patches.append((g, inn, ent))
        mesh["n_plane_patches"] = len(self.plane_patches)
        if jets:
            # nozzle-exit centres and radii, so a renderer can place each plume on its bell
            mesh["jet_exit"] = np.asarray([jt["center"] for jt in jets], np.float32)
            mesh["jet_dir"] = np.asarray([jt["direction"] for jt in jets], np.float32)
            mesh["jet_radius"] = np.asarray([jt["radius"] for jt in jets], np.float32)
        np.savez_compressed(os.path.join(self.dir, "mesh.npz"), **mesh)
        self.k = n_old

    def _device_primitive(self, s=None):
        s = self.s if s is None else s
        if s.backend == "warp":
            s._wprim("U")
            return s.W_buf
        return s._prim(s.U)

    @torch.no_grad()
    def record(self, step, t):
        W = self._device_primitive()
        g = self.s.gamma
        p = W[4]
        mach = torch.sqrt(W[1] ** 2 + W[2] ** 2 + W[3] ** 2) / torch.sqrt(g * p / W[0])
        pv = (p.reshape(-1)[self.c_t] * self.w_t).sum(1)
        cp = ((pv - self.p_inf) / self.q).half().cpu().numpy()
        ir = torch.as_tensor(self.ir, device=W.device)
        jr = torch.as_tensor(self.jr, device=W.device)
        kr = torch.as_tensor(self.kr, device=W.device)
        m_xz = mach[ir][:, self.jy0][:, kr].half().cpu().numpy()
        m_xy = mach[ir][:, jr][:, :, self.kz0].half().cpu().numpy()
        out = dict(cp=cp, mach_xz=m_xz, mach_xy=m_xy, step=step, t=t,
                   rho_xz=W[0][ir][:, self.jy0][:, kr].half().cpu().numpy(),
                   rho_xy=W[0][ir][:, jr][:, :, self.kz0].half().cpu().numpy())
        if self.vs:
            vi, vj, vk = (torch.as_tensor(a_, device=W.device) for a_ in (self.vi, self.vj, self.vk))
            sub = lambda a_: a_[vi][:, vj][:, :, vk]
            out["mach_vol"] = sub(mach).half().cpu().numpy()
            # full state for 3-D movies (rocketcfd.cinematic: Q-criterion, schlieren); float16 is
            # plenty for pictures. Pressure is stored relative to the freestream to keep precision.
            out["vol_rho"] = sub(W[0]).half().cpu().numpy()
            out["vol_u"] = sub(W[1]).half().cpu().numpy()
            out["vol_v"] = sub(W[2]).half().cpu().numpy()
            out["vol_w"] = sub(W[3]).half().cpu().numpy()
            # float32: p - p_inf overflows float16 (65504 Pa) behind a strong bow shock (Mach 2.8:
            # ~220 kPa at the stagnation point), and those cells came back as inf
            out["vol_dp"] = (sub(W[4]) - self.p_inf).float().cpu().numpy()
            if getattr(self.s, "tracer", False):
                out["vol_Y"] = sub(self.s.Y_buf).half().cpu().numpy()
            if self.derived:
                out.update(self._derived_cpu(out, ax_vol=True))
        for k, (g, ii) in enumerate(self.patches):
            Wg = self._device_primitive(g)               # (may share a scratch buffer: copy out now)
            pi_, pj, pk = (torch.as_tensor(a_, device=Wg.device) for a_ in ii)
            subp = lambda a_: a_[pi_][:, pj][:, :, pk].half().cpu().numpy()
            out[f"p{k}_rho"], out[f"p{k}_u"], out[f"p{k}_v"], out[f"p{k}_w"] = (subp(Wg[c]) for c in range(4))
            out[f"p{k}_dp"] = (Wg[4][pi_][:, pj][:, :, pk] - self.p_inf).float().cpu().numpy()
            if getattr(g, "tracer", False):
                out[f"p{k}_Y"] = g.Y_buf[pi_][:, pj][:, :, pk].half().cpu().numpy()
        for k, (g, inn, ent) in enumerate(self.plane_patches):
            Wg = self._device_primitive(g)
            r = Wg[0]
            i0 = torch.as_tensor(inn[0], device=r.device)
            for name, jj in ent.items():
                if name == "xy":
                    pl = r[i0][:, torch.as_tensor(inn[1], device=r.device), jj]
                else:
                    pl = r[i0][:, jj][:, torch.as_tensor(inn[2], device=r.device)]
                out[f"pp{k}_{name}_rho"] = pl.half().cpu().numpy()
                if self.planes_full:
                    def cut(a_):
                        if name == "xy":
                            return a_[i0][:, torch.as_tensor(inn[1], device=r.device), jj]
                        return a_[i0][:, jj][:, torch.as_tensor(inn[2], device=r.device)]
                    out[f"pp{k}_{name}_p"] = cut(Wg[4]).float().cpu().numpy()
                    out[f"pp{k}_{name}_V"] = torch.sqrt(cut(Wg[1]) ** 2 + cut(Wg[2]) ** 2 + cut(Wg[3]) ** 2).half().cpu().numpy()
                    if getattr(g, "tracer", False):
                        out[f"pp{k}_{name}_Y"] = cut(g.Y_buf).half().cpu().numpy()
        if self.planes_full:
            for name, cut in (("xz", lambda a_: a_[ir][:, self.jy0][:, kr]), ("xy", lambda a_: a_[ir][:, jr][:, :, self.kz0])):
                W = self._device_primitive()
                out[f"p_{name}"] = cut(W[4]).float().cpu().numpy()
                out[f"V_{name}"] = torch.sqrt(cut(W[1]) ** 2 + cut(W[2]) ** 2 + cut(W[3]) ** 2).half().cpu().numpy()
                if getattr(self.s, "tracer", False):
                    out[f"Y_{name}"] = cut(self.s.Y_buf).half().cpu().numpy()
        for fn in self.extras:
            out.update(fn(step, t))
        self._write(os.path.join(self.dir, f"snap_{self.k:04d}.npz"), out)
        self.k += 1

    def _derived_cpu(self, out, ax_vol=True):
        """Derived LAVA fields on the CPU from the arrays already copied off the GPU.
        No extra solver VRAM: vorticity, Q, |grad rho|, temperature, Mach, speed."""
        from . import derived
        rho = np.asarray(out["vol_rho"], np.float32)
        u = np.asarray(out["vol_u"], np.float32)
        v = np.asarray(out["vol_v"], np.float32)
        w = np.asarray(out["vol_w"], np.float32)
        p = np.asarray(out["vol_dp"], np.float32) + np.float32(self.p_inf)
        x = self.s.axes[0][self.vi]
        y = self.s.axes[1][self.vj]
        z = self.s.axes[2][self.vk]
        gam = float(self.s.gamma)
        R = 287.05
        fields = dict(rho=rho, u=u, v=v, w=w, p=p)
        d = derived.compute(fields, x, y, z, ["T", "mach", "speed", "vorticity", "Q", "grad_rho"],
                            gamma=gam, R=R)
        extra = dict(vol_T=np.asarray(d["T"], np.float16),
                     vol_mach=np.asarray(d["mach"], np.float16),
                     vol_speed=np.asarray(d["speed"], np.float16),
                     vol_vort=np.asarray(d["vorticity"], np.float16),
                     vol_Q=np.asarray(d["Q"], np.float16),
                     vol_grad_rho=np.asarray(d["grad_rho"], np.float16))
        if "vol_Y" in out:
            extra["vol_exhaust"] = np.asarray(out["vol_Y"], np.float16)
        return extra

    def _write(self, path, out):
        """Compress and write on a background thread (zlib releases the GIL), so the solver keeps
        stepping: a full-resolution snapshot is ~50 MB and took seconds of GPU idle time each.
        At most two writes queue up; the data is already copied off the GPU."""
        if not hasattr(self, "_pool"):
            self._pool, self._pending = ThreadPoolExecutor(max_workers=1), []
        self._pending = [f for f in self._pending if not f.done()]
        while len(self._pending) >= 2:
            self._pending.pop(0).result()
        self._pending.append(self._pool.submit(np.savez_compressed, path, **out))

    def close(self):
        """Wait for the queued snapshot writes (also done at interpreter exit)."""
        for f in getattr(self, "_pending", []):
            f.result()
        self._pending = []
