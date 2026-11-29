"""Home: what is on this machine (GPU, memory), the recent runs and their state, and quick starts."""
import os
import subprocess
import time

from PySide6 import QtCore, QtWidgets

from .common import C, RESULTS, ROOT, card, label, pill, read_json, result_folders


def gpu_info():
    """(name, total GB, free GB, utilisation % or None); None if no CUDA GPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
    except Exception:                                      # noqa: BLE001
        return None
    util = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        util = float(parts[0])
        free = (float(parts[2]) - float(parts[1])) * 2 ** 20
        total = float(parts[2]) * 2 ** 20
    except Exception:                                      # noqa: BLE001
        pass
    return name, total / 1e9, free / 1e9, util


def run_info(folder):
    """dict(kind, state, detail) for a results folder."""
    j = read_json(os.path.join(folder, "loads.json")) or {}
    if os.path.exists(os.path.join(folder, "reentry_summary.json")):
        r = read_json(os.path.join(folder, "reentry_summary.json")) or {}
        ph = r.get("peak_heating", {})
        return dict(kind="Orbital entry", state="finished",
                    detail=f"{ph.get('q_W_cm2', 0):.0f} W/cm^2 peak, tiles {ph.get('tile_T_K', 0):.0f} K",
                    age=time.time() - os.path.getmtime(folder))
    hs = os.path.exists(os.path.join(folder, "hotstage.json")) or \
        os.path.exists(os.path.join(folder, "snapshots", "hotstage_mesh.npz"))
    if hs:
        kind = "Hot staging"
    elif os.path.exists(os.path.join(folder, "cases.csv")):
        kind = "Aero database"
    elif "jets" in j or "plume" in os.path.basename(folder):
        kind = "Plume"
    elif os.path.exists(os.path.join(folder, "adapt_criterion.npz")) or "les" in os.path.basename(folder).lower():
        kind = "Booster LES"
    else:
        kind = "Booster" if j else "Run"
    finished = os.path.exists(os.path.join(folder, "flow.vtk")) or os.path.exists(os.path.join(folder, "cases.csv"))
    snaps = os.path.join(folder, "snapshots")
    n_snap = len([f for f in os.listdir(snaps) if f.startswith("snap_")]) if os.path.isdir(snaps) else 0
    age = time.time() - os.path.getmtime(folder)
    if finished:
        state = "finished"
    elif age < 600:
        state = "running"
    elif os.path.exists(os.path.join(folder, "restart.npz")):
        state = "stopped (resumable)"
    else:
        state = "incomplete"
    bits = []
    g = j.get("grid", {})
    if g.get("cells"):
        bits.append(f"{g['cells'] / 1e6:.1f} M cells")
    hist = j.get("history") or []
    if hist and isinstance(hist[-1], (list, tuple)) and len(hist[-1]) > 1 and kind == "Hot staging":
        bits.append(f"{float(hist[-1][1]) * 1e3:.0f} ms")
    if n_snap:
        bits.append(f"{n_snap} snapshots")
    return dict(kind=kind, state=state, detail=", ".join(bits), age=age)


def _ago(sec):
    if sec < 3600:
        return f"{sec / 60:.0f} min ago"
    if sec < 86400:
        return f"{sec / 3600:.0f} h ago"
    return f"{sec / 86400:.0f} d ago"


class HomePage(QtWidgets.QWidget):
    open_folder = QtCore.Signal(str)          # results folder
    quick_start = QtCore.Signal(str, str)     # case name, preset

    QUICK = [("Hot staging", "Main run, 6 GB card (27.7 M cells, ~4.5 GB)",
              "Hot staging - Starship lights on the booster", "V3 hot stage, Raptor 3 plumes, plates, grid fins"),
             ("Hot staging preview", "Preview (~3.5 M cells, minutes)",
              "Hot staging - Starship lights on the booster", "a quick look in ~15 minutes"),
             ("Booster LES (WENO5-Z)", "Movie: unsteady LES wake",
              "Super Heavy descent - one flight condition", "unsteady wake and fins, for films"),
             ("Booster glide with fins", "Glide with fins (inviscid, patches)",
              "Super Heavy descent - one flight condition", "forces and fin loads for CatchSim"),
             ("Starship entry from orbit", "Nominal entry (65 deg, bank 50)",
              "Starship entry from orbit - trajectory, heating, tiles", "120 km to 20 km: heating, tiles (CPU, seconds)"),
             ("Starship re-entry CFD", "Standard (0.3 m)",
              "Starship re-entry - belly first at high angle of attack", "Mach 8 belly-first, flaps: shock and loads")]

    def __init__(self):
        super().__init__()
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(14)

        hero, hl = card(name="hero")
        hl.setContentsMargins(24, 20, 24, 20)
        hl.addWidget(label("rocketcfd", "pagetitle"))
        hl.addWidget(label("GPU compressible CFD for Starship and Super Heavy: booster re-entry and grid fins, "
                           "hot staging with Raptor 3 plumes as their own gas, the separation, Starship's entry "
                           "from orbit with flap pitch control, LES with WENO5-Z, LAVA-style films.", "hint", wrap=True))
        outer.addWidget(hero)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(14)
        # GPU card
        gc, gl = card()
        gl.addWidget(label("Compute", "section"))
        self.gpu_name = label("...", "big")
        self.gpu_name.setWordWrap(True)
        gl.addWidget(self.gpu_name)
        self.gpu_mem = QtWidgets.QProgressBar()
        self.gpu_mem.setFormat("memory in use %p %")
        gl.addWidget(self.gpu_mem)
        self.gpu_txt = label("", "hint", wrap=True)
        gl.addWidget(self.gpu_txt)
        gl.addStretch(1)
        gc.setMinimumWidth(330)
        row.addWidget(gc, 0)
        # quick starts
        qc, ql = card()
        ql.addWidget(label("Start something", "section"))
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(10)
        for k, (title, preset, case, sub) in enumerate(self.QUICK):
            b = QtWidgets.QPushButton(f"{title}\n{sub}")
            b.setObjectName("tile")
            b.setMinimumHeight(64)
            b.clicked.connect(lambda _=False, c=case, p=preset: self.quick_start.emit(c, p))
            grid.addWidget(b, k // 3, k % 3)
        ql.addLayout(grid)
        ql.addStretch(1)
        row.addWidget(qc, 1)
        outer.addLayout(row)

        # recent runs
        rc, rl = card()
        top = QtWidgets.QHBoxLayout()
        top.addWidget(label("Recent runs", "section"))
        top.addStretch(1)
        b = QtWidgets.QPushButton("Refresh")
        b.clicked.connect(self.refresh)
        top.addWidget(b)
        rl.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Run", "Kind", "State", "Details", "Updated"])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for c_ in range(1, 5):
            self.table.horizontalHeader().setSectionResizeMode(c_, QtWidgets.QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.open_folder.emit(self._folders[r]))
        rl.addWidget(self.table, 1)
        rl.addWidget(label("Double-click a run to open it (hot-staging runs open in the Hot staging page).", "hint"))
        outer.addWidget(rc, 1)
        self._folders = []
        self.refresh()
        QtCore.QTimer.singleShot(200, self.refresh_gpu)
        self._t = QtCore.QTimer(self)
        self._t.timeout.connect(self.refresh_gpu)
        self._t.start(5000)

    def refresh_gpu(self):
        info = gpu_info()
        if info is None:
            self.gpu_name.setText("CPU only")
            self.gpu_txt.setText("No CUDA GPU visible to PyTorch: runs use the CPU (fine for the quick tests, "
                                 "far too slow for the main runs).")
            self.gpu_mem.setValue(0)
            return
        name, tot, free, util = info
        self.gpu_name.setText(name.replace("NVIDIA ", "").replace("GeForce ", ""))
        used = max(tot - free, 0.0)
        self.gpu_mem.setValue(int(100 * used / max(tot, 1e-9)))
        t = f"{used:.1f} of {tot:.1f} GB in use"
        if util is not None:
            t += f"  |  GPU busy {util:.0f} %"
        t += "\nPlan runs at up to ~80 % of the memory (the display shares the card)."
        self.gpu_txt.setText(t)

    def refresh(self):
        from .reentry_page import reentry_folders
        folders = sorted(set(result_folders()) | set(reentry_folders()), key=lambda p: -os.path.getmtime(p))[:40]
        self._folders = folders
        if not folders:
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, 5)
            self.table.setItem(0, 0, QtWidgets.QTableWidgetItem("No runs yet: start one with a tile above or "
                                                               "on the New run page."))
            self._folders = [""]
            return
        self.table.setRowCount(len(folders))
        for r, f in enumerate(folders):
            info = run_info(f)
            name = os.path.relpath(f, ROOT)
            items = [name, info["kind"], None, info["detail"], _ago(info["age"])]
            for c_, txt in enumerate(items):
                if txt is None:
                    kind = {"finished": "ok", "running": "", "stopped (resumable)": "warn"}.get(info["state"], "bad")
                    w = QtWidgets.QWidget()
                    w.setStyleSheet("background: transparent;")
                    hl = QtWidgets.QHBoxLayout(w)
                    hl.setContentsMargins(6, 2, 6, 2)
                    hl.addWidget(pill(info["state"], kind))
                    hl.addStretch(1)
                    self.table.setCellWidget(r, c_, w)
                    continue
                it = QtWidgets.QTableWidgetItem(txt)
                self.table.setItem(r, c_, it)
            self.table.setRowHeight(r, 34)
