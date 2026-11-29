"""Re-entry from orbit: one engineering-model run at a glance (peak heating, tile temperature, load,
downrange), the trajectory figure and the tile-temperature map, plus one-click runs of the model."""
import os

from PySide6 import QtCore, QtWidgets

from .common import C, RESULTS, card, label, open_path, read_json
from .hotstage_page import ImageView


def reentry_folders():
    out = []
    if not os.path.isdir(RESULTS):
        return out
    for root, dirs, files in os.walk(RESULTS, followlinks=True):
        if root[len(RESULTS):].count(os.sep) > 2:
            dirs[:] = []
            continue
        if "reentry_summary.json" in files:
            out.append(root)
    out.sort(key=lambda p: -os.path.getmtime(p))
    return out


REGIMES = [
    ("> 110 km", "Free molecular", "Molecules hit the ship one by one (Kn > 10). Panel method with diffuse "
                                   "reflection; heating is small.", "#5b8def"),
    ("110 - 75 km", "Transitional", "Too thin for a continuum, too dense for free molecules. Bridged "
                                    "between the two by the Knudsen number.", "#f2a600"),
    ("75 - 40 km", "Hypersonic, real gas", "Peak heating. Shock layer at 5000-10000 K, air dissociating: a "
                                           "perfect-gas CFD is wrong here; correlations and Newtonian aero.", "#f47230"),
    ("< 40 km, M < 8", "Continuum", "Where rocketcfd's CFD applies (the 'Starship re-entry' case): shock "
                                    "shape, pressures, flap loads.", "#00b894"),
]


class ReentryPage(QtWidgets.QWidget):
    job_requested = QtCore.Signal(object)      # dict(script, args, title, out)

    STATS = [("q", "Peak heat flux", "W/cm²"), ("T", "Tile temperature", "K"), ("h", "Peak-heating altitude", "km"),
             ("g", "Peak load", "g"), ("s", "Downrange", "km"), ("Q", "Heat load", "MJ/m²")]

    def __init__(self):
        super().__init__()
        self.folder = None
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(12)

        head, hl = card(name="hero")
        top = QtWidgets.QHBoxLayout()
        col = QtWidgets.QVBoxLayout()
        col.addWidget(label("Re-entry from orbit", "pagetitle"))
        col.addWidget(label("Starship from 120 km at orbital speed to 20 km: where CFD does not reach, an "
                            "engineering model on the ship's own surface. Runs on the CPU in seconds.", "hint", wrap=True))
        top.addLayout(col, 1)
        top.addWidget(label("Run", "section"))
        self.pick = QtWidgets.QComboBox()
        self.pick.setMinimumWidth(300)
        self.pick.currentIndexChanged.connect(lambda _i: self.load(self.pick.currentData()))
        top.addWidget(self.pick)
        b = QtWidgets.QPushButton("Refresh")
        b.clicked.connect(self.refresh)
        top.addWidget(b)
        hl.addLayout(top)
        # stat tiles
        tiles = QtWidgets.QHBoxLayout()
        tiles.setSpacing(10)
        self.stat = {}
        for key, name, unit in self.STATS:
            f, fl = card(name="stat")
            fl.setContentsMargins(14, 10, 14, 10)
            fl.setSpacing(2)
            fl.addWidget(label(name, "hint"))
            v = label("-", "big")
            fl.addWidget(v)
            fl.addWidget(label(unit, "hint"))
            self.stat[key] = v
            tiles.addWidget(f, 1)
        hl.addLayout(tiles)
        outer.addWidget(head)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(12)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(12)
        ac, al = card()
        al.addWidget(label("Run the model", "section"))
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(8)
        runs = [("Nominal entry", [], "results/reentry_orbit", True),
                ("Lift up, no bank", ["--bank", "0"], "results/reentry_orbit_liftup", False),
                ("Steeper (-2 deg)", ["--gamma0", "-2"], "results/reentry_orbit_steep", False),
                ("Flap authority table", ["--flap-authority"], "results/reentry_orbit", False),
                ("Nominal entry + film", ["--film"], "results/reentry_orbit", False),
                ("Land at 2500 km", ["--target-range", "2500"], "results/reentry_orbit_2500km", False),
                ("Flaps fly the pitch (65 to 50 deg)", ["--pitch", "--aoa-final", "50"], "results/reentry_orbit_pitch", False),
                ("Rotating Earth, fly to 3 S 36 E", ["--rotate", "--target", "-3", "36"], "results/reentry_orbit_target",
                 False),
                ("Guided to 3 S 36 E, 30 dispersed flights", ["--rotate", "--target", "-3", "36", "--guidance", "replan",
                                                             "--dispersions", "30"], "results/reentry_orbit_guided",
                 False)]
        for k, (name, args, out, primary) in enumerate(runs):
            b = QtWidgets.QPushButton(name)
            if primary:
                b.setObjectName("primary")
            b.clicked.connect(lambda _=False, n=name, a=args, o=out: self.job_requested.emit(
                dict(script="-m rocketcfd.reentry", args=a + ["--out", o], title=f"Orbital entry: {n}", out=o)))
            grid.addWidget(b, k // 2, k % 2)
        al.addLayout(grid)
        al.addWidget(label("More settings (mass, angle of attack, flaps): New run > 'Starship entry from orbit'.",
                           "hint", wrap=True))
        row_ = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Open results folder")
        b.clicked.connect(lambda: self.folder and open_path(self.folder))
        row_.addWidget(b)
        self.b_film = QtWidgets.QPushButton("Play film")
        self.b_film.clicked.connect(lambda: self.folder and open_path(os.path.join(self.folder, "reentry_film.mp4")))
        row_.addWidget(self.b_film)
        al.addLayout(row_)
        left.addWidget(ac, 0)

        rc_, rl_ = card()
        rl_.addWidget(label("Flow regimes on the way down", "section"))
        for alt, name, txt, col_ in REGIMES:
            row = QtWidgets.QHBoxLayout()
            bar = QtWidgets.QFrame()
            bar.setFixedWidth(4)
            bar.setStyleSheet(f"background: {col_}; border-radius: 2px;")
            row.addWidget(bar)
            c2 = QtWidgets.QVBoxLayout()
            c2.setSpacing(0)
            c2.addWidget(label(f"<b>{name}</b>  <span style='color:{C['muted']}'>{alt}</span>"))
            c2.addWidget(label(txt, "hint", wrap=True))
            row.addLayout(c2, 1)
            rl_.addLayout(row)
        rl_.addStretch(1)
        left.addWidget(rc_, 1)
        self.notes = label("", "hint", wrap=True)
        left.addWidget(self.notes)
        lw = QtWidgets.QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(480)
        body.addWidget(lw, 0)

        fc, fl = card()
        self.tabs = QtWidgets.QTabWidget()
        self.views = {}
        for key, title in (("reentry_trajectory.png", "Trajectory and heating"), ("reentry_tiles.png", "Tile temperatures"),
                           ("reentry_dispersions.png", "Dispersions"),
                           ("reentry_pitch.png", "Pitch control")):
            v = ImageView()
            self.views[key] = v
            self.tabs.addTab(v, title)
        fl.addWidget(self.tabs, 1)
        body.addWidget(fc, 1)
        outer.addLayout(body, 1)
        self.refresh()

    def refresh(self):
        cur = self.folder
        fs = reentry_folders()
        self.pick.blockSignals(True)
        self.pick.clear()
        for f in fs:
            self.pick.addItem(os.path.relpath(f, RESULTS), f)
        self.pick.blockSignals(False)
        if fs:
            i = fs.index(cur) if cur in fs else 0
            self.pick.setCurrentIndex(i)
            self.load(fs[i])
        else:
            self.load(None)

    def load(self, folder):
        self.folder = folder
        j = read_json(os.path.join(folder, "reentry_summary.json")) if folder else None
        if not j:
            for v in self.stat.values():
                v.setText("-")
            for v in self.views.values():
                v.set_image(None)
                v.setText("No orbital-entry run yet: press 'Nominal entry' (takes seconds).")
            self.notes.setText("")
            self.b_film.setEnabled(False)
            return
        ph = j.get("peak_heating", {})
        vals = dict(q=f"{ph.get('q_W_cm2', 0):.0f}", T=f"{ph.get('tile_T_K', 0):.0f}", h=f"{ph.get('altitude_km', 0):.0f}",
                    g=f"{j.get('peak_load_g', 0):.1f}", s=f"{j.get('downrange_km', 0):,.0f}",
                    Q=f"{j.get('heat_load_MJ_m2', 0):.0f}")
        for k, v in vals.items():
            self.stat[k].setText(v)
        for key, v in self.views.items():
            v.set_image(os.path.join(folder, key))
        self.b_film.setEnabled(os.path.exists(os.path.join(folder, "reentry_film.mp4")))
        fl = j.get("flaps_deg", [0, 0, 0, 0])
        self.notes.setText(
            f"Peak heating {ph.get('t_s', 0):.0f} s after entry interface at Mach {ph.get('mach', 0):.0f} "
            f"({ph.get('regime', '')}). Flaps aft {fl[0]:.0f} / forward {fl[2]:.0f} deg; centre of pressure "
            f"{j.get('x_cp_m', float('nan')):.1f} m from the aft end (the centre of mass must sit there to trim). "
            + (f"{j['bank_reversals']} bank reversal(s), ending {abs(j.get('crossrange_km', 0)):.1f} km off the ground "
               f"track. " if "bank_reversals" in j else "") +
            (f"Flew to {j['target_deg'][0]:.2f}, {j['target_deg'][1]:.2f}: ended {j['miss_km']:.1f} km from it. "
             if "miss_km" in j else "") +
            ("Rotating Earth. " if j.get("earth_rotation") else "") +
            "Heating is a correlation: read it as +/-30 %.")
