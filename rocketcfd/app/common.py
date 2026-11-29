"""Shared helpers for the rocketcfd desktop app."""
import json
import os

from PySide6 import QtCore, QtGui, QtWidgets

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "results")

# Theme: a deep blue-grey base, one accent (sky blue) for selection and primary actions, warm
# amber for "running", green / red only for status. Cards are slightly lighter panels with soft
# borders; type is set in three sizes (page title, section title, body / hint).
C = dict(bg="#0f1318", panel="#161b22", card="#1b2129", card2="#212833", line="#2a323d", line2="#364150",
         text="#e6ebf2", text2="#aeb8c6", muted="#7d8896", accent="#4ea8ff", accent2="#2f86e0",
         ok="#3fbf7f", warn="#f2a640", bad="#e5534b", violet="#a78bfa")

DARK_QSS = """
QWidget { background: %(bg)s; color: %(text)s; font-size: 10pt; }
QMainWindow, QStackedWidget { background: %(bg)s; }
QMainWindow::separator { background: %(line)s; width: 2px; }
QFrame#sidebar { background: %(panel)s; border-right: 1px solid %(line)s; }
QLabel#brand { font-size: 15pt; font-weight: 700; color: %(text)s; background: transparent; }
QLabel#brandsub { font-size: 8.5pt; color: %(muted)s; background: transparent; }
QLabel#navsection { font-size: 8pt; font-weight: 700; color: %(muted)s; letter-spacing: 1px; background: transparent;
                    padding: 10px 14px 2px 14px; }
QListWidget#nav { background: transparent; border: none; font-size: 10.5pt; outline: 0; }
QListWidget#nav::item { padding: 9px 10px; margin: 1px 8px; border-radius: 8px; color: %(text2)s; }
QListWidget#nav::item:hover { background: %(card)s; color: %(text)s; }
QListWidget#nav::item:selected { background: #1d3a5c; color: #ffffff; }
QFrame#card { background: %(card)s; border: 1px solid %(line)s; border-radius: 12px; }
QFrame#card QLabel, QFrame#card QCheckBox { background: transparent; }
QFrame#stat { background: %(bg)s; border: 1px solid %(line)s; border-radius: 10px; }
QFrame#stat QLabel { background: transparent; }
QFrame#hero { border: 1px solid %(line)s; border-radius: 14px;
              background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #13263d, stop:0.55 #161d27, stop:1 #241a33); }
QFrame#hero QLabel { background: transparent; }
QLabel#pagetitle { font-size: 18pt; font-weight: 700; color: %(text)s; background: transparent; }
QLabel#title { font-size: 15pt; font-weight: 700; color: %(text)s; }
QLabel#section { font-size: 11pt; font-weight: 700; color: %(text)s; background: transparent; }
QLabel#hint { color: %(muted)s; font-size: 9pt; background: transparent; }
QLabel#big { font-size: 20pt; font-weight: 700; color: %(text)s; background: transparent; }
QLabel#pill { background: #1d3a5c; color: #cfe6ff; border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; }
QLabel#pillok { background: #173d2c; color: #a6f0c6; border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; }
QLabel#pillwarn { background: #47341a; color: #ffd8a0; border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; }
QLabel#pillbad { background: #4a2020; color: #ffb4ae; border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; }
QGroupBox { background: %(card)s; border: 1px solid %(line)s; border-radius: 10px; margin-top: 18px;
            padding: 12px 10px 8px 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: %(accent)s; font-weight: 700; }
QGroupBox QLabel, QGroupBox QCheckBox { background: transparent; }
QPushButton { background: %(card2)s; border: 1px solid %(line2)s; border-radius: 8px; padding: 6px 14px;
              color: %(text)s; }
QPushButton:hover { background: #2a3340; border-color: #4a5668; }
QPushButton:pressed { background: #323d4c; }
QPushButton:disabled { color: #5d6774; border-color: %(line)s; }
QPushButton#primary { background: %(accent2)s; border-color: %(accent)s; color: white; font-weight: 700; }
QPushButton#primary:hover { background: %(accent)s; }
QPushButton#danger { background: #5b2424; border-color: %(bad)s; color: #ffd6d3; }
QPushButton#danger:hover { background: #7a2e2e; }
QPushButton#tile { background: %(card)s; border: 1px solid %(line)s; border-radius: 12px; padding: 14px;
                   text-align: left; font-size: 10.5pt; }
QPushButton#tile:hover { background: %(card2)s; border-color: %(accent2)s; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTableWidget, QTextBrowser, QListWidget {
    background: #121820; border: 1px solid %(line2)s; border-radius: 7px; padding: 4px 6px;
    selection-background-color: #1d3a5c; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: %(accent)s; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: %(card)s; border: 1px solid %(line2)s; selection-background-color: #1d3a5c; }
QListWidget#cases { background: transparent; border: none; outline: 0; }
QListWidget#cases::item { border: 1px solid %(line)s; border-radius: 10px; margin: 3px 2px; background: %(card)s; }
QListWidget#cases::item:selected { border: 1px solid %(accent)s; background: #172a40; }
QListWidget#cases::item:hover { background: %(card2)s; }
QTabWidget::pane { border: 1px solid %(line)s; border-radius: 8px; top: -1px; background: %(card)s; }
QTabBar::tab { background: transparent; padding: 7px 16px; border: none; color: %(text2)s; margin-right: 2px; }
QTabBar::tab:selected { color: %(text)s; border-bottom: 2px solid %(accent)s; }
QTabBar::tab:hover { color: %(text)s; }
QProgressBar { border: 1px solid %(line2)s; border-radius: 7px; text-align: center; background: #121820;
               height: 16px; color: %(text)s; }
QProgressBar::chunk { border-radius: 6px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 %(accent2)s, stop:1 %(violet)s); }
QSlider::groove:horizontal { height: 4px; background: %(line2)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(accent)s; width: 14px; margin: -6px 0; border-radius: 7px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #5d6878; border-radius: 4px; background: #121820; }
QCheckBox::indicator:checked { background: %(accent2)s; border-color: %(accent)s; }
QToolTip { background: %(card2)s; color: %(text)s; border: 1px solid %(line2)s; padding: 4px; }
QHeaderView::section { background: %(card2)s; padding: 6px; border: none; color: %(text2)s; font-weight: 700; }
QTableWidget { gridline-color: %(line)s; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: %(line2)s; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: %(line2)s; border-radius: 4px; min-width: 30px; }
QStatusBar { background: %(panel)s; color: %(muted)s; border-top: 1px solid %(line)s; }
QSplitter::handle { background: %(line)s; }
""" % C


def card(parent=None, name="card"):
    """A rounded panel; returns (frame, its QVBoxLayout)."""
    f = QtWidgets.QFrame(parent)
    f.setObjectName(name)
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(8)
    return f, lay


def label(text, name=None, wrap=False):
    lab = QtWidgets.QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def pill(text, kind=""):
    return label(text, "pill" + kind)


def nav_icon(kind, color="#aeb8c6", size=20):
    """Small line icons for the sidebar, drawn with QPainter (no image files)."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    pen = QtGui.QPen(QtGui.QColor(color), 1.7)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen)
    s = size
    if kind == "home":
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(3, 10), QtCore.QPointF(s / 2, 3), QtCore.QPointF(s - 3, 10)]))
        p.drawRect(QtCore.QRectF(5, 9, s - 10, s - 12))
    elif kind == "new":
        p.drawEllipse(QtCore.QRectF(3, 3, s - 6, s - 6))
        p.drawLine(QtCore.QPointF(s / 2, 7), QtCore.QPointF(s / 2, s - 7))
        p.drawLine(QtCore.QPointF(7, s / 2), QtCore.QPointF(s - 7, s / 2))
    elif kind == "run":
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(6, 4), QtCore.QPointF(s - 4, s / 2), QtCore.QPointF(6, s - 4)]))
    elif kind == "cube":
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(s / 2, 3), QtCore.QPointF(s - 3, 7), QtCore.QPointF(s - 3, s - 6),
                                       QtCore.QPointF(s / 2, s - 2), QtCore.QPointF(3, s - 6), QtCore.QPointF(3, 7)]))
        p.drawLine(QtCore.QPointF(3, 7), QtCore.QPointF(s / 2, 11))
        p.drawLine(QtCore.QPointF(s - 3, 7), QtCore.QPointF(s / 2, 11))
        p.drawLine(QtCore.QPointF(s / 2, 11), QtCore.QPointF(s / 2, s - 2))
    elif kind == "flame":
        path = QtGui.QPainterPath()
        path.moveTo(s / 2, 2)
        path.cubicTo(s - 2, 8, s - 3, s - 3, s / 2, s - 2)
        path.cubicTo(3, s - 3, 2, 9, s / 2, 2)
        p.drawPath(path)
        p.drawEllipse(QtCore.QRectF(s / 2 - 3, s - 9, 6, 6))
    elif kind == "chart":
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(3, s - 4), QtCore.QPointF(8, 10), QtCore.QPointF(12, 13),
                                        QtCore.QPointF(s - 3, 4)]))
        p.drawLine(QtCore.QPointF(3, s - 3), QtCore.QPointF(s - 3, s - 3))
    elif kind == "film":
        p.drawRoundedRect(QtCore.QRectF(3, 5, s - 6, s - 10), 2, 2)
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(8, 8), QtCore.QPointF(13, s / 2), QtCore.QPointF(8, s - 8)]))
    elif kind == "help":
        p.drawEllipse(QtCore.QRectF(3, 3, s - 6, s - 6))
        p.drawArc(QtCore.QRectF(7, 6, 6, 6), 30 * 16, 220 * 16)
        p.drawPoint(QtCore.QPointF(s / 2, s - 6))
    elif kind == "capsule":
        path = QtGui.QPainterPath()
        path.moveTo(s / 2 - 3, 3)
        path.lineTo(s / 2 + 3, 3)
        path.lineTo(s - 3, s - 7)
        path.quadTo(s / 2, s, 3, s - 7)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QtCore.QPointF(2, 3), QtCore.QPointF(5, 6))
        p.drawLine(QtCore.QPointF(s - 2, 3), QtCore.QPointF(s - 5, 6))
    elif kind == "globe":
        p.drawEllipse(QtCore.QRectF(3, 3, s - 6, s - 6))
        p.drawEllipse(QtCore.QRectF(s / 2 - 3, 3, 6, s - 6))
        p.drawLine(QtCore.QPointF(3, s / 2), QtCore.QPointF(s - 3, s / 2))
    p.end()
    return QtGui.QIcon(pm)


def settings():
    return QtCore.QSettings("rocketcfd", "rocketcfd-app")


def result_folders():
    """Results folders that hold something the app can show, newest first."""
    out = []
    if not os.path.isdir(RESULTS):
        return out
    for root, dirs, files in os.walk(RESULTS, followlinks=True):
        depth = root[len(RESULTS):].count(os.sep)
        if depth > 2:
            dirs[:] = []
            continue
        if any(f in files for f in ("flow.vtk", "flow_patches.vtm", "surface_cp.vtk", "loads.json", "cases.csv")) or \
                os.path.isdir(os.path.join(root, "snapshots")):
            out.append(root)
    out.sort(key=lambda p: -os.path.getmtime(p))
    return out


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:                              # noqa: BLE001
        return None


def hint(text):
    lab = QtWidgets.QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


def mpl_canvas(dark=True):
    """A matplotlib figure + canvas + toolbar in a widget. Returns (widget, figure, canvas)."""
    import matplotlib
    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 4), dpi=100, facecolor=C["card"] if dark else "white")
    canvas = FigureCanvasQTAgg(fig)
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(NavigationToolbar2QT(canvas, w))
    lay.addWidget(canvas, 1)
    return w, fig, canvas


def style_axes(ax, dark=True):
    if not dark:
        return ax
    ax.set_facecolor("#121820")
    for s in ax.spines.values():
        s.set_color(C["line2"])
    ax.tick_params(colors=C["text2"])
    ax.xaxis.label.set_color(C["text2"])
    ax.yaxis.label.set_color(C["text2"])
    ax.title.set_color(C["text"])
    ax.grid(True, color=C["line"], lw=0.6, alpha=0.9)
    return ax


def open_path(path):
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))


def python_exe():
    """The console Python next to the app's interpreter (the desktop shortcut starts the app
    with pythonw.exe, whose children would have no usable stdout)."""
    import sys
    exe = sys.executable
    if exe.lower().endswith("pythonw.exe"):
        cand = exe[:-len("pythonw.exe")] + "python.exe"
        if os.path.exists(cand):
            return cand
    return exe


def new_process(parent):
    """A QProcess in the project folder, output merged, unbuffered, no console window on Windows."""
    proc = QtCore.QProcess(parent)
    proc.setWorkingDirectory(ROOT)
    proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
    env = QtCore.QProcessEnvironment.systemEnvironment()
    env.insert("PYTHONUNBUFFERED", "1")
    env.insert("MPLBACKEND", "Agg")
    proc.setProcessEnvironment(env)
    import sys
    if sys.platform == "win32":
        try:
            def no_window(args):
                args.flags |= 0x08000000          # CREATE_NO_WINDOW
            proc.setCreateProcessArgumentsModifier(no_window)
        except Exception:                          # noqa: BLE001
            pass
    return proc
