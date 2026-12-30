"""Hot staging: one run at a glance - state, the per-part pressure / gas temperature summary, the
report figures, the films - and one-click jobs for the report, the films, a comparison and resuming."""
import glob
import json
import os

from PySide6 import QtCore, QtGui, QtWidgets

from .common import ROOT, RESULTS, card, label, open_path, pill, read_json


def hotstage_folders():
    out = []
    if not os.path.isdir(RESULTS):
        return out
    for root, dirs, files in os.walk(RESULTS, followlinks=True):
        if root[len(RESULTS):].count(os.sep) > 2:
            dirs[:] = []
            continue
        if "hotstage.json" in files or os.path.exists(os.path.join(root, "snapshots", "hotstage_mesh.npz")):
            out.append(root)
    out.sort(key=lambda p: -os.path.getmtime(p))
    return out


class ImageView(QtWidgets.QLabel):
    """A picture that scales to the space it has."""

    def __init__(self):
        super().__init__()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumHeight(200)
        self._pm = None

    def set_image(self, path):
        self._pm = QtGui.QPixmap(path) if path and os.path.exists(path) else None
        if self._pm is None:
            self.setText("(not made yet: use 'Make report')")
        self._fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        if self._pm is not None and not self._pm.isNull():
            self.setPixmap(self._pm.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))


class HotStagePage(QtWidgets.QWidget):
    job_requested = QtCore.Signal(object)      # dict(script, args, title, out)

    FILMS = [("Cutaway film: temperature", ["--mode", "hotstage", "--tween", "3"]),
             ("Cutaway film: pressure", ["--mode", "hotstage", "--tween", "3", "--quantity", "pressure"]),
             ("Cutaway film: schlieren panels", ["--mode", "hotstage", "--tween", "3", "--panels", "schlieren"]),
             ("Outside view film", ["--mode", "hotstage", "--tween", "3", "--camera", "outside"]),
             ("Close-up: gap, bells, plumes", ["--mode", "hotstage", "--tween", "3", "--camera", "closeup",
                                               "--plume", "lava"]),
             ("LAVA-style film: exhaust fraction", ["--mode", "hotstage", "--tween", "3", "--plume", "lava"]),
             ("LAVA-style film: orbit", ["--mode", "hotstage", "--tween", "3", "--plume", "lava", "--camera", "orbit"]),
             ("Exhaust paths film (streamlines)", ["--mode", "hotstage", "--tween", "3", "--plume", "streams"]),
             ("Whole stack film (LAVA style)", ["--mode", "hotstage", "--tween", "3", "--plume", "lava", "--camera", "stack"]),
             ("Air and exhaust film (whole stack)", ["--mode", "hotstage", "--tween", "3", "--plume", "air", "--camera", "stack"]),
             ("Glowing plume film (cutaway)", ["--mode", "hotstage", "--tween", "3", "--plume", "glow"]),
             ("Glowing plume film (outside)", ["--mode", "hotstage", "--tween", "3", "--plume", "glow",
                                               "--camera", "outside"]),
             ("Whole stack: plume movie", ["--mode", "evolve", "--style", "plume"]),
             ("Whole stack: still image", ["--mode", "still", "--style", "plume"])]

    def __init__(self):
        super().__init__()
        self.folder = None
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(12)

        head, hl = card(name="hero")
        top = QtWidgets.QHBoxLayout()
        col = QtWidgets.QVBoxLayout()
        col.addWidget(label("Hot staging", "pagetitle"))
        col.addWidget(label("Gas pressure and temperature on the dome, the protection plates, the truss, the grid fins "
                            "and the ship's aft end; report figures and films.", "hint", wrap=True))
        top.addLayout(col, 1)
        top.addWidget(label("Run", "section"))
        self.pick = QtWidgets.QComboBox()
        self.pick.setMinimumWidth(320)
        self.pick.currentIndexChanged.connect(lambda _i: self.load(self.pick.currentData()))
        top.addWidget(self.pick)
        b = QtWidgets.QPushButton("Refresh")
        b.clicked.connect(self.refresh)
        top.addWidget(b)
        hl.addLayout(top)
        self.state = QtWidgets.QHBoxLayout()
        hl.addLayout(self.state)
        outer.addWidget(head)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(12)
        # left: summary + actions
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(12)
        sc, sl = card()
        sl.addWidget(label("Loads on each part (99.5th percentile; kPa, K)", "section"))
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Part", "p peak", "T peak", "p full", "T full"])
        for c_, tip in enumerate(["", "highest pressure [kPa]", "highest gas temperature [K]",
                                  "pressure at full thrust, time mean [kPa]", "gas temperature at full thrust [K]"]):
            if tip:
                self.table.horizontalHeaderItem(c_).setToolTip(tip)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        for c_ in range(1, 5):
            self.table.horizontalHeader().setSectionResizeMode(c_, QtWidgets.QHeaderView.Stretch)
        sl.addWidget(self.table, 1)
        sl.addWidget(label("Gas next to the wall, not the wall's own temperature. 'Full thrust': time mean "
                           "after all six engines are at full thrust.", "hint", wrap=True))
        left.addWidget(sc, 3)

        ac, al = card()
        al.addWidget(label("Make", "section"))
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(8)
        b = QtWidgets.QPushButton("Make report")
        b.setObjectName("primary")
        b.clicked.connect(self._report)
        grid.addWidget(b, 0, 0)
        self.b_resume = QtWidgets.QPushButton("Resume run")
        self.b_resume.clicked.connect(self._resume)
        grid.addWidget(self.b_resume, 0, 1)
        # films: one list (there are a dozen kinds) and one button
        self.film_pick = QtWidgets.QComboBox()
        for name, args in self.FILMS:
            self.film_pick.addItem(name, args)
        grid.addWidget(self.film_pick, 1, 0)
        b = QtWidgets.QPushButton("Make film")
        b.clicked.connect(lambda: self._film(self.film_pick.currentText(), self.film_pick.currentData()))
        grid.addWidget(b, 1, 1)
        b = QtWidgets.QPushButton("Compare with another run...")
        b.clicked.connect(self._compare)
        grid.addWidget(b, 2, 0, 1, 2)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 1)
        al.addLayout(grid)
        al.addWidget(label("Jobs go to the Runs page queue (films take minutes to an hour).", "hint", wrap=True))
        left.addWidget(ac, 0)

        fc, fl = card()
        fl.addWidget(label("Films and pictures in this run", "section"))
        self.media = QtWidgets.QListWidget()
        self.media.itemDoubleClicked.connect(lambda it: open_path(it.data(QtCore.Qt.UserRole)))
        fl.addWidget(self.media, 1)
        fl.addWidget(label("Double-click to open in your player / viewer.", "hint"))
        left.addWidget(fc, 2)
        lw = QtWidgets.QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(560)
        body.addWidget(lw, 0)

        # right: figures
        rc, rl = card()
        self.tabs = QtWidgets.QTabWidget()
        self.views = {}
        for key, title in (("hotstage_history.png", "History"), ("hotstage_plates.png", "Per plate"),
                           ("hotstage_dome_map.png", "Dome map"), ("compare", "Comparison"),
                           ("separation", "Separation")):
            v = ImageView()
            self.views[key] = v
            self.tabs.addTab(v, title)
        rl.addWidget(self.tabs, 1)
        body.addWidget(rc, 1)
        outer.addLayout(body, 1)
        self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self):
        cur = self.folder
        self.pick.blockSignals(True)
        self.pick.clear()
        for f in hotstage_folders():
            self.pick.addItem(os.path.relpath(f, ROOT), f)
        self.pick.blockSignals(False)
        if self.pick.count():
            i = self.pick.findData(cur) if cur else 0
            self.pick.setCurrentIndex(max(i, 0))
            self.load(self.pick.currentData())
        else:
            self.pick.addItem("(no hot-staging runs yet)", None)
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, 5)
            self.table.setItem(0, 0, QtWidgets.QTableWidgetItem("Start one on Home -> Hot staging, or New run."))

    def load(self, folder):
        if not folder:
            return
        self.folder = folder
        i = self.pick.findData(folder)
        if i < 0:
            self.pick.addItem(os.path.relpath(folder, ROOT), folder)
            i = self.pick.count() - 1
        self.pick.blockSignals(True)
        self.pick.setCurrentIndex(i)
        self.pick.blockSignals(False)
        # state pills
        while self.state.count():
            w = self.state.takeAt(0).widget()
            if w:
                w.deleteLater()
        lj = read_json(os.path.join(folder, "loads.json")) or {}
        g = lj.get("geometry", {})
        done = os.path.exists(os.path.join(folder, "flow.vtk"))
        resumable = os.path.exists(os.path.join(folder, "restart.npz")) and not done
        self.state.addWidget(pill("finished" if done else ("stopped (resumable)" if resumable else "in progress"),
                                  "ok" if done else "warn"))
        hist = lj.get("history") or []
        if hist:
            self.state.addWidget(pill(f"{float(hist[-1][1]) * 1e3:.1f} ms simulated"))
        cells = lj.get("grid", {}).get("cells")
        if cells:
            self.state.addWidget(pill(f"{cells / 1e6:.1f} M cells"))
        for k, v in (("sl_cant", "cant {} deg"), ("gap", "gap {} m"), ("fins", "fins: {}")):
            if g.get(k) not in (None, 0, 0.0, "none"):
                self.state.addWidget(pill(v.format(g[k])))
        self.state.addStretch(1)
        self.b_resume.setEnabled(resumable)
        # summary
        summ = read_json(os.path.join(folder, "hotstage_report", "summary.json")) or {}
        self.table.setRowCount(len(summ))
        for r, (part, s) in enumerate(summ.items()):
            vals = [part, s.get("peak_p_kPa"), s.get("peak_T_K"), s.get("full_thrust_p_kPa"), s.get("full_thrust_T_K")]
            for c_, v in enumerate(vals):
                txt = v if isinstance(v, str) else ("-" if v is None else f"{v:,.0f}")
                it = QtWidgets.QTableWidgetItem(txt)
                if c_:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.table.setItem(r, c_, it)
        self.table.clearSpans()
        if not summ:
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, 5)
            self.table.setItem(0, 0, QtWidgets.QTableWidgetItem("No report yet: 'Make report' below."))
        # figures
        rep = os.path.join(folder, "hotstage_report")
        for key, v in self.views.items():
            if key == "compare":
                cmp_ = sorted(glob.glob(os.path.join(folder, "compare*", "hotstage_compare.png")), key=os.path.getmtime)
                v.set_image(cmp_[-1] if cmp_ else None)
            elif key == "separation":
                # a gap run of a separation ladder: its parent holds separation.png
                sp = os.path.join(os.path.dirname(os.path.normpath(folder)), "separation.png")
                v.set_image(sp if os.path.exists(sp) else None)
                if not os.path.exists(sp):
                    v.setText("Not part of a separation ladder (python cases/hot_staging_separation.py)")
            else:
                v.set_image(os.path.join(rep, key))
        # media
        self.media.clear()
        for path in sorted(glob.glob(os.path.join(folder, "*.mp4")) + glob.glob(os.path.join(folder, "*.png")),
                           key=os.path.getmtime, reverse=True):
            it = QtWidgets.QListWidgetItem(os.path.basename(path))
            it.setData(QtCore.Qt.UserRole, path)
            self.media.addItem(it)

    # ------------------------------------------------------------------ jobs
    def _name(self):
        return os.path.basename(os.path.normpath(self.folder))

    def _report(self):
        if self.folder:
            self.job_requested.emit(dict(script="-m rocketcfd.hotstage", args=["report", self.folder],
                                         title=f"Report: {self._name()}", out=self.folder))

    def _film(self, name, args):
        if self.folder:
            self.job_requested.emit(dict(script="-m rocketcfd.cinematic", args=[self.folder] + list(args),
                                         title=f"{name}: {self._name()}", out=self.folder))

    def _compare(self):
        if not self.folder:
            return
        others = [f for f in hotstage_folders() if f != self.folder]
        if not others:
            QtWidgets.QMessageBox.information(self, "Compare", "No other hot-staging run to compare with.")
            return
        items = [os.path.relpath(f, ROOT) for f in others]
        it, ok = QtWidgets.QInputDialog.getItem(self, "Compare", "Compare with:", items, 0, False)
        if ok:
            other = others[items.index(it)]
            out = os.path.join(self.folder, "compare_" + os.path.basename(os.path.normpath(other)))
            self.job_requested.emit(dict(script="-m rocketcfd.hotstage",
                                         args=["compare", self.folder, other, "--labels", self._name(),
                                               os.path.basename(os.path.normpath(other)), "--out", out],
                                         title=f"Compare: {self._name()} vs {os.path.basename(other)}", out=self.folder))

    def _resume(self):
        """Rerun the case with the same options plus --resume (the command is in the run's log
        line only, so take the options from loads.json and the case defaults)."""
        if not self.folder:
            return
        args_file = os.path.join(self.folder, "run_args.json")
        args = None
        if os.path.exists(args_file):
            try:
                with open(args_file) as fh:
                    args = json.load(fh)
            except Exception:                                  # noqa: BLE001
                args = None
        if not args:
            QtWidgets.QMessageBox.information(
                self, "Resume", "This run was started before the app recorded its options.\n\nRerun the same command "
                "in a terminal with --resume added.")
            return
        if "--resume" not in args:
            args = args + ["--resume"]
        self.job_requested.emit(dict(script="cases/hot_staging.py", args=args, title=f"Resume: {self._name()}",
                                     out=self.folder))
