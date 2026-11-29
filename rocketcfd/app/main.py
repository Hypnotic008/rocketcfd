"""rocketcfd desktop app: set up, run and look at simulations.

  python -m rocketcfd.app            (or double-click rocketcfd_app.bat on Windows)
"""
import os
import sys


def main():
    os.environ.setdefault("QT_API", "pyside6")
    from PySide6 import QtCore, QtGui, QtWidgets
    from .common import C, DARK_QSS, ROOT, label, nav_icon, settings

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("rocketcfd")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_QSS)
    f = app.font()
    f.setFamilies(["Segoe UI Variable", "Segoe UI", "Inter", "DejaVu Sans"])
    app.setFont(f)
    icon = os.path.join(os.path.dirname(__file__), "assets", "rocketcfd.png")
    if os.path.exists(icon):
        app.setWindowIcon(QtGui.QIcon(icon))

    from .home_page import HomePage
    from .setup_page import SetupPage
    from .run_page import RunPage
    from .results_page import ResultsPage
    from .hotstage_page import HotStagePage, hotstage_folders
    from .plots_page import PlotsPage
    from .reentry_page import ReentryPage, reentry_folders
    from .anim_page import AnimPage
    from .help_page import HelpPage

    win = QtWidgets.QMainWindow()
    win.setWindowTitle("rocketcfd")
    central = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(central)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)

    # ---- sidebar: brand, grouped navigation, device line
    side = QtWidgets.QFrame()
    side.setObjectName("sidebar")
    side.setFixedWidth(224)
    sl = QtWidgets.QVBoxLayout(side)
    sl.setContentsMargins(0, 18, 0, 12)
    sl.setSpacing(2)
    brand = QtWidgets.QHBoxLayout()
    brand.setContentsMargins(18, 0, 12, 10)
    logo = QtWidgets.QLabel()
    logo.setFixedSize(30, 30)
    pm = QtGui.QPixmap(30, 30)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    grad = QtGui.QLinearGradient(0, 0, 30, 30)
    grad.setColorAt(0, QtGui.QColor(C["accent"]))
    grad.setColorAt(1, QtGui.QColor(C["violet"]))
    p.setBrush(grad)
    p.setPen(QtCore.Qt.NoPen)
    p.drawRoundedRect(0, 0, 30, 30, 8, 8)
    p.setPen(QtGui.QPen(QtGui.QColor("white"), 2.2))
    p.drawLine(15, 6, 15, 20)
    p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(10, 11), QtCore.QPointF(15, 5), QtCore.QPointF(20, 11)]))
    p.drawLine(10, 24, 20, 24)
    p.end()
    logo.setPixmap(pm)
    brand.addWidget(logo)
    bcol = QtWidgets.QVBoxLayout()
    bcol.setSpacing(0)
    bcol.addWidget(label("rocketcfd", "brand"))
    bcol.addWidget(label("Starship / Super Heavy CFD", "brandsub"))
    brand.addLayout(bcol, 1)
    sl.addLayout(brand)

    stack = QtWidgets.QStackedWidget()
    home, setup, run, results = HomePage(), SetupPage(), RunPage(), ResultsPage()
    hot, plots, anim, helpp = HotStagePage(), PlotsPage(results), AnimPage(), HelpPage()
    entry = ReentryPage()
    sections = [("SIMULATE", [("Home", "home", home), ("New run", "new", setup), ("Runs", "run", run)]),
                ("ANALYSE", [("Hot staging", "flame", hot), ("Re-entry", "capsule", entry), ("3-D results", "cube", results),
                             ("Plots", "chart", plots), ("Movies", "film", anim)]),
                ("", [("Help", "help", helpp)])]
    pages = []
    navs = []

    def go(name):
        for k, (n, _w) in enumerate(pages):
            if n == name:
                stack.setCurrentIndex(k)
        for nv in navs:
            for i in range(nv.count()):
                it = nv.item(i)
                sel = it.text() == name
                nv.blockSignals(True)
                it.setSelected(sel)
                if sel:
                    nv.setCurrentItem(it)
                nv.blockSignals(False)

    for title, items in sections:
        if title:
            sl.addWidget(label(title, "navsection"))
        nv = QtWidgets.QListWidget()
        nv.setObjectName("nav")
        nv.setIconSize(QtCore.QSize(18, 18))
        nv.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        nv.setFrameShape(QtWidgets.QFrame.NoFrame)
        for name, ic, w in items:
            it = QtWidgets.QListWidgetItem(nav_icon(ic), name)
            nv.addItem(it)
            wrap = QtWidgets.QWidget()
            wl = QtWidgets.QVBoxLayout(wrap)
            wl.setContentsMargins(20, 16, 20, 14)
            wl.addWidget(w)
            stack.addWidget(wrap)
            pages.append((name, w))
        nv.setFixedHeight(nv.count() * 42 + 4)
        nv.itemClicked.connect(lambda it: go(it.text()))
        sl.addWidget(nv)
        navs.append(nv)
    sl.addStretch(1)
    try:
        import torch
        dev = torch.cuda.get_device_name(0).replace("NVIDIA ", "") if torch.cuda.is_available() else "CPU only"
    except Exception:                           # noqa: BLE001
        dev = "PyTorch not installed"
    devl = label(f"●  {dev}", "hint")
    devl.setContentsMargins(18, 0, 10, 0)
    devl.setStyleSheet(f"color: {C['ok'] if 'CPU' not in dev and 'not' not in dev else C['warn']};")
    sl.addWidget(devl)
    lay.addWidget(side)
    lay.addWidget(stack, 1)
    win.setCentralWidget(central)

    # ---- wiring
    setup.run_requested.connect(lambda job: (run.add(job, start=True), go("Runs")))
    setup.queue_requested.connect(lambda job: (run.add(job), go("Runs")))
    home.quick_start.connect(lambda case, preset: (setup.select(case, preset), go("New run")))
    hot.job_requested.connect(lambda job: (run.add(job, start=True), go("Runs")))
    entry.job_requested.connect(lambda job: (run.add(job, start=True), go("Runs")))

    def open_folder(folder):
        if folder in reentry_folders():
            entry.load(folder)
            go("Re-entry")
            return
        if folder in hotstage_folders():
            hot.load(folder)
            go("Hot staging")
            return
        if os.path.isdir(folder):
            results.load(folder)
            plots.load(folder)
            anim.load(folder)
            go("3-D results")

    home.open_folder.connect(open_folder)

    def finished(job):
        for p_ in (results, plots, anim):
            p_.refresh_folders() if hasattr(p_, "refresh_folders") else p_.refresh()
        home.refresh()
        hot.refresh()
        entry.refresh()
        if job.out and os.path.isdir(job.out) and job.status == "done":
            win.statusBar().showMessage(f"Finished: {job.title}  ->  {job.out}", 15000)

    run.finished.connect(finished)

    def open_results(job):
        if job.out and os.path.isdir(job.out):
            open_folder(job.out)

    run.b_open.clicked.disconnect()
    run.b_open.clicked.connect(lambda: run.queue.currentRow() >= 0 and open_results(run.jobs[run.queue.currentRow()]))

    win.statusBar().showMessage(f"project: {ROOT}")
    st = settings()
    geo = st.value("geometry")
    if geo is not None:
        win.restoreGeometry(geo)
    else:
        win.resize(1600, 980)
    app.aboutToQuit.connect(lambda: st.setValue("geometry", win.saveGeometry()))
    go("Home")
    win.show()
    if os.environ.get("ROCKETCFD_APP_SCREENSHOTS"):
        return app, win, go, dict(pages)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
