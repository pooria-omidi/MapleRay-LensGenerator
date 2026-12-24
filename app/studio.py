"""Lens Generator — English desktop preview."""
from __future__ import annotations

import os
from pathlib import Path
import sys

from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QMainWindow, QMenu,
                               QMessageBox, QSplitter)

from controls import Sidebar
from optics import HERE
from catalogs import standard
from materials_ui import MaterialDialog, short
from panels import Details, Metrics
from style import BLUE, INK, MUTED, STYLE, box, button, fitted_content, font, label, rule
from viewport import LayoutView
from workers import Engine, Generation
from components import ready


class Studio(QMainWindow):
    def __init__(self, *, initial=True):
        super().__init__()
        self.setWindowTitle("Lens Generator")
        root = fitted_content(self, (960, 636), (1490, 934))
        root.setObjectName("root")
        self.move(self.screen().availableGeometry().center()-self.rect().center())
        self.engine = Engine()
        self.job = self.output_job = None
        self.results = []
        self.catalog = standard()
        self.export_parent = HERE / "exports"
        self.destination = self.export_parent
        main = box(root)
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(62)
        head = box(header, across=True, margin=(19, 0, 21, 0), gap=10)
        head.addWidget(label("Lens Generator", 22, 700, INK))
        head.addStretch()
        self.about = button("", "info", tip="About Lens Generator and dependencies")
        self.about.clicked.connect(self.about_dialog)
        head.addWidget(self.about)
        self.catalog_btn = button(" Materials   ·   "+short(self.catalog.name, 14), "layers", role="outline", height=35,
                                  tip="Select or import a glass catalog (Ctrl+M)")
        self.catalog_btn.clicked.connect(self.choose_catalog)
        self.catalog_btn.setToolTip("Select or import a glass catalog (Ctrl+M)\n"+self.catalog.origin)
        head.addWidget(self.catalog_btn)
        self.open_btn = button(" Open", "open", role="outline", height=35, tip="Open a training JSON (Ctrl+O)")
        self.open_btn.clicked.connect(self.open_record)
        head.addWidget(self.open_btn)
        self.export = button(" Export   ▾", "export", role="primary", height=35)
        self.export.setEnabled(False)
        self.export_menu = QMenu(self)
        self.current_export = self.export_menu.addAction("Export current lens")
        self.all_export = self.export_menu.addAction("Export batch")
        self.current_export.triggered.connect(lambda: self.export_data(False))
        self.all_export.triggered.connect(lambda: self.export_data(True))
        self.export_menu.addSeparator()
        self.open_export = self.export_menu.addAction("Open export folder")
        self.open_export.triggered.connect(self.show_exports)
        self.export.setMenu(self.export_menu)
        self.export.setToolTip("Export OpticalSmall-v3 training data")
        head.addWidget(self.export)
        main.addWidget(header)
        body = box(across=True)
        self.side = Sidebar()
        body.addWidget(self.side)
        body.addWidget(rule(True))
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setHandleWidth(14)
        self.splitter.setChildrenCollapsible(False)
        self.card = QFrame()
        self.card.setObjectName("paper")
        layout = box(self.card)
        self.view = LayoutView()
        self.stats = Metrics()
        layout.addWidget(self.view, 1)
        layout.addWidget(self.stats)
        self.details = Details()
        self.splitter.addWidget(self.card)
        self.splitter.addWidget(self.details)
        work = box(margin=(18, 16, 18, 14))
        work.addWidget(self.splitter)
        body.addLayout(work, 1)
        main.addLayout(body, 1)
        main.addWidget(rule())
        foot = QFrame()
        foot.setFixedHeight(32)
        foot.setStyleSheet("QFrame{background:white;}")
        footline = box(foot, across=True, margin=(20, 0, 20, 0), gap=8)
        self.light = label("●", 11, 600, "#179879")
        self.status = label("Ready", 12, 400, "#526886")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setMinimumWidth(0)
        footline.addWidget(self.light)
        footline.addWidget(self.status, 1)
        self.show_folder = button(" Open folder", "open", height=26, tip="Show the last verified export")
        self.show_folder.clicked.connect(self.show_exports)
        self.show_folder.hide()
        footline.addWidget(self.show_folder)
        footline.addSpacing(12)
        self.tracer = label("MapleRay native   ·   21 fields   ×   3 wavelengths   ×   128 rays", 12, 400, MUTED)
        self.tracer.setToolTip("Full STOP aiming, fixed image plane. Additional five-field, rotated-pupil and rim checks.")
        footline.addWidget(self.tracer)
        main.addWidget(foot)
        self.side.generate.connect(self.run_or_stop)
        self.side.device.items[1].toggled.connect(self.explain_device)
        self.side.restore.connect(self.use_current)
        self.side.results.currentRowChanged.connect(self.select)
        self.view.picked.connect(self.details.select)
        self.details.selected.connect(self.highlight)
        self.view.toggles["rays"].toggled.connect(self.toggle_legend)
        for seq, action in (("Ctrl+Return", self.run_or_stop), ("Ctrl+O", self.open_record),
                            ("Ctrl+M", self.choose_catalog),
                            ("Ctrl+E", lambda: self.export_data(False)),
                            ("Ctrl+Shift+E", lambda: self.export_data(True)), ("Esc", self.cancel)):
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.activated.connect(action)
        QTimer.singleShot(0, self.adjust_panels)
        self.view.setFocus()
        if initial:
            QTimer.singleShot(0, self.center_frame)
            QTimer.singleShot(100, self.first_run)

    def center_frame(self):
        frame = self.frameGeometry()
        frame.moveCenter(self.screen().availableGeometry().center())
        self.move(frame.topLeft())

    def toggle_legend(self, visible):
        for b in (*self.view.fields, self.view.wavelength):
            b.setEnabled(visible)

    def explain_device(self, gpu):
        if gpu and not ready("gpu"):
            self.set_status("First GPU run downloads 70 MiB of NVIDIA CUDA support. A compatible driver is required.")
        elif gpu:
            self.set_status("NVIDIA CUDA search   ·   Local MapleRay verification")
        else:
            self.set_status("CPU search   ·   No GPU required")

    def choose_catalog(self):
        if self.job or self.output_job:
            return
        browser = MaterialDialog(self, self.catalog)
        if browser.exec():
            self.catalog = browser.selection
            self.catalog_btn.setText(" Materials   ·   "+short(self.catalog.name, 14).replace("&", "&&"))
            self.catalog_btn.setToolTip(f"{self.catalog.name}   ·   {len(self.catalog.rows)} glasses\n"
                                        "Select or import a glass catalog (Ctrl+M)")
            self.set_status(f"{short(self.catalog.name)}   ·   {len(self.catalog.rows)} glasses selected for the next run.")
        browser.deleteLater()

    def about_dialog(self):
        info = QMessageBox(self)
        info.setWindowTitle("About Lens Generator")
        info.setText(f"Lens Generator {QApplication.applicationVersion()}")
        info.setInformativeText("Infinite conjugates only. The object is at infinity. "
            "The lens is centered and uses spherical or plane refracting surfaces in air.\n\n"
            "MapleRay traces F, d and C rays through the physical stop. "
            "Max RMS radius is the largest of 21 field radii.\n\n"
            "Copyright © 2026 Xiangjiang Bao · MIT License\n"
            "See NOTICE.md for research credits and dependency licenses.")
        info.exec()

    def adjust_panels(self):
        total = self.splitter.height()-14
        bottom = min(374, int(total*.45))
        self.splitter.setSizes([total-bottom, bottom])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "side"):
            self.side.setFixedWidth(272 if self.width()<1160 else 302)

    def set_status(self, msg, state="ok"):
        self.status.setText(msg)
        self.status.setToolTip(msg)
        color = {"ok": "#0e9870", "working": BLUE, "warning": "#d78922"}[state]
        self.light.setStyleSheet(f"color:{color};")

    def first_run(self):
        if not self.results and not self.job and not self.output_job:
            self.start(dict(self.side.params(), seed=24681))

    def use_current(self):
        if not self.results or self.job:
            return
        r = self.results[self.side.results.currentRow()]
        for field, key in ((self.side.efl, "efl"), (self.side.fno, "fno"), (self.side.field, "halfField")):
            field.entry.setText(f"{r.spec[key]:.8g}")
        self.side.elements.setCurrentText(str(len(r.lens["glass"])))
        self.side.groups.setCurrentText(str(r.groups))
        self.side.stop.setCurrentText(r.lens["stop"]["position"].title())
        self.set_status("Copied the selected lens specifications to Design inputs.")

    def run_or_stop(self):
        if self.output_job:
            return
        if self.job:
            self.cancel()
            return
        try:
            self.start(self.side.params())
        except ValueError as exc:
            self.set_status(str(exc), "warning")

    def cancel(self):
        if self.job:
            self.cancelled = True
            self.job.cancel()
            self.side.go.setEnabled(False)
            self.set_status("Stopping search…", "working")

    def start(self, params):
        params = dict(params, **self.catalog.request())
        self.pending = True
        self.show_folder.hide()
        self.side.reuse.setEnabled(False)
        self.cancelled = False
        self.job = Generation(self.engine, params, self)
        self.job.progress.connect(lambda text: self.set_status(text, "working"))
        self.job.produced.connect(self.accept_lens)
        self.job.problem.connect(self.report_problem)
        self.job.finished.connect(self.complete)
        self.export.setEnabled(False)
        self.catalog_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.side.busy(" Cancel   ·   0 / "+str(params["count"]))
        self.job.start()

    def report_problem(self, msg):
        self.set_status(msg.splitlines()[0], "warning")
        dialog = QMessageBox(QMessageBox.Warning, "Lens Generator", msg, QMessageBox.Ok, self)
        dialog.setTextFormat(Qt.PlainText)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.open()

    def accept_lens(self, result):
        if self.pending:
            self.results.clear()
            self.side.results.clear()
            self.pending = False
        self.results.append(result)
        self.side.results.append(result)
        self.side.total.setText(str(len(self.results)))
        if self.side.results.currentRow() == -1:
            self.side.results.setCurrentRow(0)
        if self.job:
            self.side.busy(f" Cancel   ·   {len(self.results)} / {self.job.params['count']}")

    def complete(self):
        job, self.job = self.job, None
        self.side.go.setEnabled(True)
        self.side.idle()
        self.open_btn.setEnabled(True)
        self.catalog_btn.setEnabled(True)
        self.update_export()
        if not job.failed:
            n = job.count
            action = "Stopped" if self.cancelled else "Generated"
            demo = "   ·   Synthetic glass" if self.catalog.demo else ""
            self.set_status(f"{action}   ·   {n} lens{'es' if n != 1 else ''}   ·   "
                            f"{job.params['device'].upper()}   ·   {job.elapsed:.2f} s   ·   Seed {job.params['seed']}{demo}")
        job.deleteLater()

    def update_export(self):
        self.export.setEnabled(bool(self.results))
        self.side.reuse.setEnabled(bool(self.results))
        self.all_export.setText(f"Export batch ({len(self.results)})")
        self.all_export.setEnabled(len(self.results)>1)
        self.open_export.setEnabled(self.destination.exists())

    def select(self, i):
        if 0 <= i < len(self.results):
            result = self.results[i]
            self.view.show_result(result, i+1)
            self.stats.set_result(result)
            self.details.show_result(result)

    def highlight(self, key):
        self.view.active = key
        self.view.update()

    def show_exports(self):
        if self.destination.is_dir():
            os.startfile(self.destination)

    def open_record(self):
        if self.job or self.output_job:
            return
        from exchange import open_training
        path, _ = QFileDialog.getOpenFileName(self, "Open a training prescription",
            str(self.destination if self.destination.exists() else HERE),
            "Lens prescription (*.json)", options=QFileDialog.DontUseNativeDialog)
        if path:
            try:
                r = open_training(Path(path))
                found = next((i for i, other in enumerate(self.results) if other.lens == r.lens), None)
                if found is None:
                    self.pending = False
                    self.accept_lens(r)
                    found = len(self.results)-1
                self.side.results.setCurrentRow(found)
                self.update_export()
                self.set_status(f"Opened and traced {Path(path).name} in MapleRay")
            except Exception as exc:
                self.report_problem(str(exc))

    def export_data(self, batch):
        if not self.results or self.job or self.output_job:
            return
        from exchange import Export, ExportDialog
        rows = self.results[:] if batch else [self.results[self.side.results.currentRow()]]
        dialog = ExportDialog(self, self.export_parent, len(rows))
        if dialog.exec():
            self.show_folder.hide()
            self.output_job = Export(rows, dialog.directory, self)
            self.output_job.saved.connect(self.export_done)
            self.output_job.problem.connect(self.report_problem)
            self.output_job.finished.connect(self.export_finished)
            self.set_status("Writing training data and checking the tensor cache…" if ready("export")
                            else "Preparing the training writer (255 MiB), then exporting…", "working")
            for b in (self.open_btn, self.export, self.side.go, self.catalog_btn):
                b.setEnabled(False)
            self.output_job.start()
        dialog.deleteLater()

    def export_done(self, path):
        self.destination = Path(path)
        self.export_parent = self.destination.parent
        self.show_folder.show()
        self.set_status(f"Verified export   ·   {self.destination.name}")

    def export_finished(self):
        self.output_job.deleteLater()
        self.output_job = None
        self.open_btn.setEnabled(True)
        self.catalog_btn.setEnabled(True)
        self.side.go.setEnabled(True)
        self.update_export()

    def closeEvent(self, event):
        if self.output_job and self.output_job.isRunning():
            event.ignore()
            self.set_status("Finishing export. Close the window after verification.", "working")
            return
        if self.job:
            self.job.cancel()
            self.job.wait()
        self.engine.stop()
        super().closeEvent(event)


def application():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LensGenerator.Desktop")
    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
    app = QApplication(sys.argv)
    app.setApplicationName("Lens Generator")
    app.setApplicationVersion((HERE / "VERSION").read_text(encoding="ascii").strip())
    app.setStyle("Fusion")
    app.setFont(font(13))
    app.setStyleSheet(STYLE)
    return app


if __name__ == "__main__":
    app = application()
    window = Studio()
    window.show()
    sys.exit(app.exec())
