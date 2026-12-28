"""Lens Generator desktop application."""
from __future__ import annotations

import os
from pathlib import Path
import sys

from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QMainWindow, QMenu,
                               QMessageBox, QSplitter, QStackedWidget, QSizePolicy)

from controls import Sidebar
from optics import HERE
from catalogs import standard
from materials_ui import MaterialDialog, short
from panels import Details, Metrics
from style import BLUE, INK, MUTED, STYLE, box, button, fitted_content, font, label, rule
from viewport import LayoutView
from workers import Engine, Generation, ApplicationGeneration
from components import ready
from batch import Session, Specialty, modes, SPHERICAL, thresholds
from application_panels import Summary, ApplicationDetails
from decisions import DecisionBar


class Studio(QMainWindow):
    def __init__(self, *, initial=True):
        super().__init__()
        self.setWindowTitle("Lens Generator")
        root = fitted_content(self, (1010, 695), (1490, 950))
        root.setObjectName("root")
        self.move(self.screen().availableGeometry().center()-self.rect().center())
        self.engine = Engine()
        self.job = self.output_job = None
        self.sessions = {k:Session(m) for k,m in modes().items()}
        self.session = self.sessions["infinity"]
        self.catalog = standard()
        self.export_parent = HERE / "exports"
        self.destination = self.export_parent
        main = box(root)
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(62)
        head = box(header, across=True, margin=(19, 0, 21, 0), gap=10)
        head.addWidget(label("Lens Generator", 22, 700, INK))
        version = label(QApplication.applicationVersion(),12,600,BLUE)
        version.setStyleSheet("color:#315fe8;background:#edf3ff;border-radius:5px;padding:3px 7px;")
        version.setFixedHeight(24)
        head.addWidget(version)
        head.addStretch()
        self.version_badge = version
        self.about = button("", "info", tip="About Lens Generator and dependencies")
        self.about.clicked.connect(self.about_dialog)
        head.addWidget(self.about)
        self.report_btn = button(" Run report","chart",role="outline",height=35,
                                 tip="View the most recent search, including skipped candidates and optimization history")
        self.report_btn.setEnabled(False)
        self.report_btn.clicked.connect(self.run_report)
        head.addWidget(self.report_btn)
        self.unique = False
        self.debug_btn = button(" Review", "table", role="outline", height=35,
                                tip="Sort measurements and accept or reject multiple designs (Ctrl+R)")
        self.debug_btn.clicked.connect(self.review_batch)
        head.addWidget(self.debug_btn)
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
        self.accepted_export = self.export_menu.addAction("Save accepted prescriptions as JSON")
        self.accepted_export.triggered.connect(self.save_accepted)
        self.review_export = self.export_menu.addAction("Save review log")
        self.review_export.triggered.connect(self.save_review)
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
        self.application_stats = Summary()
        self.stats_stack = QStackedWidget()
        self.stats_stack.addWidget(self.stats)
        self.stats_stack.addWidget(self.application_stats)
        self.stats_stack.setFixedHeight(71)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.stats_stack)
        layout.addWidget(rule())
        self.decisions = DecisionBar()
        self.decisions.choice.connect(self.decide)
        self.decisions.inspect.connect(self.edit_limits)
        layout.addWidget(self.decisions)
        self.details = Details()
        self.application_details = ApplicationDetails()
        self.inspector = QStackedWidget()
        self.inspector.addWidget(self.details)
        self.inspector.addWidget(self.application_details)
        self.empty = label("",14,500,MUTED)
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setStyleSheet("background:white;color:#576d8b;border:1px solid #dfe5ee;border-radius:10px;padding:32px;")
        self.inspector.addWidget(self.empty)
        self.splitter.addWidget(self.card)
        self.splitter.addWidget(self.inspector)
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
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footline.addWidget(self.light)
        footline.addWidget(self.status, 1)
        self.rejected_btn = button("Review rejected", role="outline", height=26,
                                   tip="Replace the previous batch with candidates from this run")
        self.rejected_btn.clicked.connect(self.inspect_rejected)
        self.rejected_btn.hide()
        footline.addWidget(self.rejected_btn)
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
        self.side.changed.connect(self.switch_system)
        self.side.limits_changed.connect(self.limit_change)
        self.side.advanced.connect(self.debug_panel)
        self.side.reset_search.connect(self.reset_search)
        self.side.load_preset.connect(self.open_preset)
        self.side.save_preset.connect(self.save_preset)
        self.side.filter.currentIndexChanged.connect(self.filter_results)
        self.side.device.items[1].toggled.connect(self.explain_device)
        self.side.restore.connect(self.use_current)
        self.side.results.currentRowChanged.connect(self.select)
        self.view.picked.connect(self.details.select)
        self.details.selected.connect(self.highlight)
        self.view.toggles["rays"].toggled.connect(self.toggle_legend)
        self.switch_system("infinity")
        for seq, action in (("Ctrl+Return", self.run_or_stop), ("Ctrl+O", self.open_record),
                            ("Ctrl+M", self.choose_catalog), ("Ctrl+S", self.save_preset),
                            ("Ctrl+R", self.review_batch),
                            ("Ctrl+Shift+O", self.open_preset),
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

    def run_report(self):
        from run_report import Report, ApplicationReport
        if self.last_run is None:
            return
        panel = (Report if self.session.mode.key in SPHERICAL else ApplicationReport)(self)
        panel.exec()
        panel.deleteLater()

    def debug_panel(self):
        from debug_panel import DebugPanel
        panel = DebugPanel(self)
        if panel.exec():
            self.unique = panel.unique.isChecked()
            self.debug_limits = panel.limits.options()
        panel.deleteLater()

    def choose_catalog(self):
        if self.job or self.output_job:
            return
        browser = MaterialDialog(self, self.catalog)
        if browser.exec():
            self.set_catalog(browser.selection)
            self.set_status(f"{short(self.catalog.name)}   ·   {len(self.catalog.rows)} glasses selected for the next run.")
        browser.deleteLater()

    def set_catalog(self, catalog):
        self.catalog = catalog
        self.catalog_btn.setText(" Materials   ·   "+short(catalog.name, 14).replace("&", "&&"))
        self.catalog_btn.setToolTip(f"{catalog.name}   ·   {len(catalog.rows)} glasses\n"
                                    "Select or import a glass catalog (Ctrl+M)")

    def save_preset(self):
        if self.job or self.output_job:
            return
        from presets import capture
        try:
            self.save_local(self.side.kind+"-preset.json", capture(self))
        except ValueError as exc:
            self.set_status(str(exc), "warning")

    def open_preset(self):
        if self.job or self.output_job:
            return
        from presets import load
        path, _ = QFileDialog.getOpenFileName(self, "Open parameter preset",
                str(self.export_parent if self.export_parent.exists() else HERE),
                "Parameter presets (*.json)", options=QFileDialog.DontUseNativeDialog)
        if path:
            try:
                load(self, Path(path))
                self.set_status(f"Loaded {Path(path).name}   ·   Thresholds applied to this batch   ·   Ready to generate")
            except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
                self.report_problem(str(exc))

    def about_dialog(self):
        info = QMessageBox(self)
        info.setWindowTitle("About Lens Generator")
        info.setText(f"Lens Generator {QApplication.applicationVersion()}")
        info.setInformativeText("Design spherical, macro, telecentric, periscope and anamorphic systems. "
            "Infinity and finite use a CPU or CUDA seed. Application solvers run on the CPU.\n\n"
            "RMS is a geometric spot radius. Check the sampling protocol in the export. "
            "Only infinity prescriptions support POWER export.\n\n"
            "Copyright © 2026 Xiangjiang Bao · MIT License\n"
            "See NOTICE.md for research credits and dependency licenses.")
        info.exec()

    def adjust_panels(self):
        total = self.splitter.height()-14
        bottom = min(351, int(total*.41))
        self.splitter.setSizes([total-bottom, bottom])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "side"):
            self.version_badge.setVisible(self.width()>=1140)
            self.side.setFixedWidth(306 if self.width()<1160 else 340)
            self.tracer.setVisible(self.width()>=1150)

    def set_status(self, msg, state="ok"):
        self.status.setText(msg)
        self.status.setToolTip(msg)
        color = {"ok": "#0e9870", "working": BLUE, "warning": "#d78922"}[state]
        self.light.setStyleSheet(f"color:{color};")

    @property
    def results(self):
        return [item.result for item in self.session.accepted]

    @property
    def unique(self):
        return self.session.unique

    @unique.setter
    def unique(self, value):
        self.session.unique = value

    def reset_search(self):
        self.unique = False
        self.set_status("Default search settings and thresholds restored. Glass selection stays unchanged.")

    @property
    def debug_limits(self):
        return self.session.limits

    @debug_limits.setter
    def debug_limits(self, values):
        self.side.thresholds[self.side.kind].restore(values)

    @property
    def last_run(self):
        return self.session.report

    def current(self):
        i = self.side.results.currentRow()
        if 0 <= i < len(self.session.entries) and not self.side.results.item(i).isHidden():
            return self.session.entries[i]
        return None

    def switch_system(self, key):
        self.session = self.sessions[key]
        block = self.side.filter.blockSignals(True)
        self.side.filter.setCurrentIndex(0)
        self.side.filter.blockSignals(block)
        self.report_btn.setEnabled(self.last_run is not None and not self.job)
        if key in SPHERICAL:
            self.tracer.setText("MapleRay   ·   21 fields   ×   3 wavelengths   ×   128 rays")
            self.tracer.setToolTip("Fixed image plane. Additional rotated pupil, five-field and rim checks.")
        else:
            self.tracer.setText("CPU   ·   Physical ray tracing   ·   F / d / C")
            self.tracer.setToolTip("See the exported evidence for the field and pupil sampling protocol.")
        self.refresh_list()
        self.set_status(self.session.mode.title + "   ·   " +
                        ("Saved batch in this session" if self.session.entries else "Ready to generate"))

    def refresh_list(self):
        items = self.side.results
        block = items.blockSignals(True)
        items.clear()
        for item in self.session.entries:
            items.append(item)
        items.blockSignals(block)
        self.filter_results()
        self.update_export()

    def filter_results(self, *_):
        index = self.side.filter.currentIndex()
        view = self.side.results
        if view.count() != len(self.session.entries):
            return
        chosen = self.session.selected
        visible = []
        block = view.blockSignals(True)
        for i, item in enumerate(self.session.entries):
            show = not index or (index == 1) == item.accepted
            view.item(i).setHidden(not show)
            if show:
                visible.append(i)
        if chosen not in visible:
            chosen = visible[0] if visible else -1
        view.setCurrentRow(chosen)
        view.blockSignals(block)
        self.select(chosen)

    def empty_state(self):
        mode = self.session.mode
        if self.session.entries:
            text = "No designs in this view. Select All to see the full batch."
        else:
            text = ("Searching for a verified prescription…" if self.job else
                    "Choose your settings and select Generate to trace a new design.")
        self.view.clear(mode.title, text)
        self.stats_stack.hide()
        self.decisions.hide()
        self.inspector.setCurrentWidget(self.empty)
        self.empty.setText(mode.description+"\n\n"+"Open Thresholds to set the acceptance rules for "+mode.title+".")
        self.side.thresholds[mode.key].show_entry(None)

    def first_run(self):
        if (self.side.kind == "infinity" and not self.session.entries
                and not self.job and not self.output_job):
            self.start(dict(self.side.params(), seed=24681))

    def use_current(self):
        item = self.current()
        if not item or self.job:
            return
        if self.side.mode.index() == 2:
            self.side.mode.items[1].click()
        r = item.result
        if isinstance(r, Specialty):
            self.side.editors[r.kind].restore(r.request["settings"])
            self.side.seed.setText(str(r.seed))
        else:
            fields = [(self.side.efl,"efl"),(self.side.fno,"fno")]
            fields.extend([(self.side.distance,"object_distance_mm"),(self.side.height_field,"object_height_mm")]
                          if r.finite else [(self.side.field,"halfField")])
            for field, key in fields:
                field.entry.setText(f"{r.spec[key]:.8g}")
            self.side.elements.setCurrentText(str(len(r.lens["glass"])))
            self.side.groups.setCurrentText(str(r.groups))
            self.side.stop.setCurrentText(r.lens["stop"]["position"].title())
        self.side.section.items[0].click()
        self.set_status("Copied the selected lens settings. Material selection stays unchanged.")

    def edit_limits(self):
        if not self.job:
            self.side.section.items[1].click()

    def review_batch(self):
        if self.job or self.output_job or not self.session.entries:
            return
        from review_panel import BatchReview
        dialog = BatchReview(self)
        dialog.exec()
        dialog.deleteLater()

    def limit_change(self, values):
        self.session.apply(values)
        for i,item in enumerate(self.session.entries):
            self.side.results.update_decision(i,item)
        self.filter_results()
        if self.session.entries:
            self.set_status(f"Rechecked {len(self.session.entries)} designs   ·   {len(self.results)} accepted   ·   Manual decisions retained")
        else:
            self.set_status(f"{len(values)} thresholds active for the next run.")

    def decide(self, override):
        item = self.current()
        if item is None or item.hard:
            return
        self.decide_many([self.side.results.currentRow()], override)

    def decide_many(self, indexes, override):
        if self.job or self.output_job:
            return
        for i in indexes:
            item = self.session.entries[i]
            if not item.hard:
                item.override = override
                self.side.results.update_decision(i, item)
        self.filter_results()
        self.set_status(f"{len(self.results)} / {len(self.session.entries)} accepted   ·   Export includes accepted designs only")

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
        self.rejected_btn.hide()
        self.side.filter.setCurrentIndex(0)
        self.side.filter.setEnabled(False)
        self.side.reuse.setEnabled(False)
        self.cancelled = False
        cls = Generation if self.side.kind in SPHERICAL else ApplicationGeneration
        self.job = cls(self.engine, params, self)
        self.job.debug_limits = self.debug_limits.copy()
        self.job.unique = self.unique
        self.report_btn.setEnabled(False)
        self.debug_btn.setEnabled(False)
        self.job.progress.connect(lambda text: self.set_status(text, "working"))
        self.job.produced.connect(self.accept_lens)
        self.job.problem.connect(self.report_problem)
        self.job.finished.connect(self.complete)
        for control in (self.export, self.catalog_btn, self.open_btn, self.decisions):
            control.setEnabled(False)
        self.side.progress.setRange(0, params["count"])
        self.side.progress.setValue(0)
        self.side.busy(" Cancel   ·   0 / "+str(params["count"]))
        if not self.session.entries:
            self.empty_state()
        self.job.start()

    def report_problem(self, msg):
        self.set_status(msg.splitlines()[0], "warning")
        dialog = QMessageBox(QMessageBox.Warning, "Lens Generator", msg, QMessageBox.Ok, self)
        dialog.setTextFormat(Qt.PlainText)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.open()

    def begin_batch(self):
        self.session.entries.clear()
        self.session.selected = 0
        self.side.results.clear()
        self.pending = False

    def accept_lens(self, result):
        if self.pending:
            self.begin_batch()
        entry = self.session.add(result)
        self.side.results.append(entry)
        self.side.total.setText(str(len(self.session.entries)))
        if self.side.results.currentRow() == -1:
            self.side.results.setCurrentRow(0)
        if self.job:
            n = len(self.session.entries)
            self.side.progress.setValue(n)
            self.side.busy(f" Cancel   ·   {n} / {self.job.params['count']}")

    def inspect_rejected(self):
        if self.job or self.output_job or not self.session.deferred:
            return
        self.begin_batch()
        for r in self.session.deferred:
            self.session.add(r)
        self.session.deferred.clear()
        self.side.filter.setCurrentIndex(0)
        self.refresh_list()
        self.set_status("Rejected candidates loaded for review. Edit thresholds to reclassify them.")

    def complete(self):
        job, self.job = self.job, None
        self.session.report = job.report()
        self.session.deferred.clear()
        kept_previous = bool(self.pending and self.session.entries and
                             (self.cancelled or self.side.kind in SPHERICAL or not job.held))
        if kept_previous:
            # Preserve the prior selection. The new failed run has its own report.
            self.session.deferred = job.held
        elif job.held:
            if self.pending:
                self.begin_batch()
            for result in job.held:
                self.side.results.append(self.session.add(result))
        self.pending = False
        self.report_btn.setEnabled(True)
        self.debug_btn.setEnabled(True)
        self.side.go.setEnabled(True)
        self.side.idle()
        for control in (self.open_btn,self.catalog_btn,self.side.filter,self.decisions):
            control.setEnabled(True)
        self.filter_results()
        n = job.count
        action = "Stopped" if self.cancelled else ("Stopped early" if n < job.params["count"] else "Completed")
        status = f"{action}   ·   {n} / {job.params['count']} accepted   ·   {job.elapsed:.2f} s   ·   Seed {job.params['seed']}"
        if job.filtered:
            status += f"   ·   {job.filtered} filtered"
        if kept_previous:
            status = f"{action}   ·   Showing previous batch   ·   0 / {job.params['count']} accepted   ·   See Run report"
        elif not n and not self.cancelled and job.reasons:
            status += "   ·   "+job.reasons.most_common(1)[0][0]
        elif self.catalog.demo:
            status += "   ·   Synthetic glass"
        self.set_status(status, "warning" if n < job.params["count"] else "ok")
        job.deleteLater()

    def update_export(self):
        rows = self.session.entries
        count = len(self.session.accepted)
        item = self.current()
        idle = self.job is None and self.output_job is None
        self.rejected_btn.setVisible(idle and bool(self.session.deferred))
        self.side.total.setText(f"{count}/{len(rows)}" if rows else "0")
        self.side.total.setToolTip("Accepted / available for inspection. See Run report for all attempts.")
        self.side.reuse.setEnabled(idle and item is not None)
        limits = len(self.session.limits)
        self.side.section.items[1].setText(" Thresholds" + (f" ({limits})" if limits else ""))
        self.export.setEnabled(idle and bool(rows))
        self.debug_btn.setEnabled(idle and bool(rows))
        self.export.setToolTip("Export only accepted lenses or save the review log")
        kind = self.side.kind
        suffix = " · POWER" if kind=="infinity" else " · Finite JSON" if kind=="finite" else " · JSON"
        self.current_export.setText("Export current lens"+suffix)
        self.current_export.setEnabled(bool(idle and item and item.accepted))
        self.all_export.setText(f"Export accepted ({count})"+suffix)
        self.all_export.setEnabled(idle and count > 0 and (len(rows) > 1 or not (item and item.accepted)))
        self.accepted_export.setVisible(kind in SPHERICAL)
        self.accepted_export.setEnabled(idle and count>0)
        self.open_export.setEnabled(self.destination.exists())

    def select(self, i):
        if 0 <= i < len(self.session.entries):
            self.session.selected = i
            entry = self.session.entries[i]
            result = entry.result
            redraw = self.view.result is not result
            if redraw:
                self.view.show_result(result, i+1)
            self.stats_stack.show()
            self.decisions.show()
            if isinstance(result, Specialty):
                self.stats_stack.setCurrentWidget(self.application_stats)
                self.application_stats.display(entry)
                self.inspector.setCurrentWidget(self.application_details)
                if redraw:
                    self.application_details.display(entry,self.debug_limits)
                else:
                    self.application_details.update_checks(entry, self.debug_limits)
            else:
                self.stats_stack.setCurrentWidget(self.stats)
                self.stats.set_result(result, "rms" in entry.failures)
                self.inspector.setCurrentWidget(self.details)
                if redraw:
                    self.details.show_result(result)
            self.decisions.display(entry,self.debug_limits)
            self.side.thresholds[self.side.kind].show_entry(entry)
        else:
            self.empty_state()
        self.update_export()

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
                self.side.family.setCurrentIndex(0)
                self.side.filter.setCurrentIndex(0)
                found = next((i for i, other in enumerate(self.session.entries) if other.result.lens == r.lens), None)
                if found is None:
                    self.pending = False
                    self.accept_lens(r)
                    found = len(self.session.entries)-1
                self.side.results.setCurrentRow(found)
                self.update_export()
                self.set_status(f"Opened and traced {Path(path).name} in MapleRay")
            except Exception as exc:
                self.report_problem(str(exc))

    def save_local(self, name, data):
        from run_report import save
        try:
            path = save(self, self.export_parent, name, data)
            if path:
                self.destination = self.export_parent = path.parent
                self.show_folder.show()
                self.set_status(f"Saved   ·   {path.name}")
                self.update_export()
        except (OSError,ValueError,TypeError) as exc:
            self.report_problem(str(exc))

    def save_accepted(self):
        self.save_local(self.side.kind+"-accepted.json",self.session.export())

    def save_review(self):
        items = self.session.entries
        log = dict(schema="lensgenerator.review.1", kind=self.side.kind,
                   review_only=True, auto_include=False, thresholds=thresholds(self.session.mode,self.debug_limits),
                   entries=[dict(number=i, seed=r.seed, metrics=r.metrics, sweep_point=r.request.get("sweep_point"),
                                 catalog=r.result.catalog_name, request=r.request,
                                 raw_index=(None if isinstance(r.result, Specialty) else
                                            r.result.record["provenance"].get("raw_index")),
                                 **r.decision())
                            for i,r in enumerate(items,1)])
        self.save_local(self.side.kind+"-review.json",log)

    def export_data(self, batch):
        if self.job or self.output_job:
            return
        from exchange import Export, ExportDialog
        item = self.current()
        selected = self.session.accepted if batch else ([item] if item and item.accepted else [])
        if not selected:
            self.set_status("Accept a design before exporting.", "warning")
            return
        rows = [v.result for v in selected]
        if self.side.kind not in SPHERICAL:
            self.save_local(self.side.kind+"-lenses.json",self.session.export(selected))
            return
        if rows[0].finite:
            data = self.session.export(selected)
            data.update(schema="lensgenerator.finite.1",experimental=True)
            self.save_local("finite-lenses.json",data)
            return
        dialog = ExportDialog(self, self.export_parent, len(rows))
        if dialog.exec():
            self.show_folder.hide()
            self.output_job = Export(rows, dialog.directory, self)
            self.output_job.saved.connect(self.export_done)
            self.output_job.problem.connect(self.report_problem)
            self.output_job.finished.connect(self.export_finished)
            self.set_status("Writing training data and checking the tensor cache…" if ready("export")
                            else "Preparing the training writer (255 MiB), then exporting…", "working")
            for b in (self.open_btn, self.export, self.side.go, self.catalog_btn, self.side.form,
                      self.decisions, self.debug_btn, self.side.reuse):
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
        for b in (self.open_btn, self.catalog_btn, self.side.go, self.side.form,
                  self.decisions, self.debug_btn):
            b.setEnabled(True)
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
