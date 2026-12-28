"""End-to-end desktop tests using real controls, workers, glass and native optics."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import verify
from verify import HOME, QFontDatabase, Window, application, settle
from batch import SPHERICAL, defaults, modes
from run_report import ApplicationReport


def save_action(action, path):
    with patch("run_report.QFileDialog.getSaveFileName", return_value=(str(path), "")):
        assert action.isEnabled()
        action.trigger()
    return json.loads(path.read_bytes())


def exercise(app, w, directory, screens):
    def capture(name, widget=w):
        for _ in range(3):
            app.processEvents()
        if screens:
            (HOME/"screens").mkdir(exist_ok=True)
            assert widget.grab().save(str(HOME/"screens"/(name+".png")))

    w.resize(1450, 920)
    w.show()
    app.processEvents()
    w.adjust_panels()
    side = w.side
    assert side.family.count() == 7
    history = {}
    for k, mode in modes().items():
        side.family.setCurrentIndex(side.family.findData(k))
        assert side.kind == k and w.session.mode == mode and not w.session.entries
        assert w.debug_limits == defaults(mode)
        if k not in SPHERICAL:
            editor = side.editors[k]
            values = editor.values()
            slider = next(iter(editor.sliders.values()))
            slider.setValue(slider.value()+1)
            assert editor.values() != values
            editor.restore()
            assert values == editor.values() and not side.device.isVisible()
        side.mode.items[1].click()
        side.count.setValue(2)
        side.seed.setText(str(mode.seed))
        side.go.click()
        assert w.job and not w.export.isEnabled() and not side.family.isEnabled()
        settle(w)
        assert len(w.results) == 2, w.last_run.get("rejections")
        assert w.current_export.isEnabled() and w.all_export.isEnabled()
        assert side.filter.geometry().right() < side.width()
        assert side.results.count() == len(w.session.entries)
        first, second = w.session.entries[:2]
        assert first.accepted and second.accepted
        print(k, "nominal max RMS", first.metrics.get("rms_um", first.metrics.get("rms")), flush=True)
        history[k] = first
        if k in SPHERICAL:
            from math import atan2, degrees, radians, tan
            r = first.result
            height = r.paths[1, 2, 3, -1, 1]
            ideal = (r.span*r.record["first"]["paraxial_magnification"] if r.finite else
                     r.spec["efl"]*tan(radians(r.span)))
            assert first.metrics["distortion"] + 1.e-9 >= 100.*abs(height/ideal-1)
            dz, dy = r.paths[1,2,3,-1] - r.paths[1,2,3,-2]
            assert abs(r.chief[-1,1]-degrees(atan2(abs(dy),dz))) < 1.e-9
            for metric, multiplier in (("chief",.9), ("distortion",.9), ("track",.9), ("image_gap",1.1)):
                w.debug_limits = {metric:first.metrics[metric]*multiplier}
                assert first.failures==[metric]
            w.debug_limits = {}
        capture("batch-"+k)
        report = w.last_run
        if k not in SPHERICAL:
            assert len(report["attempts"]) <= side.attempts.value()
            assert sum(r["accepted"] for r in report["attempts"]) == len(w.results)
            assert w.view.special and w.view.section_pick.isVisible()
            panel = w.application_details
            for tab in [1, 2, 3, 0]:
                panel.tabs[tab][0].click()
                assert panel.stack.currentIndex() == tab
                if tab == 1:
                    capture("spots-"+k)
            if k == "anamorphic":
                assert w.view.section_pick.isEnabled()
                w.view.section_pick.menu().actions()[1].trigger()
                assert w.view.section == 1
                capture("cylinder-y")
        side.section.items[1].click()
        assert side.gate_area.isVisible()
        check, limit, actual = side.thresholds[k].rows["rms" if k in SPHERICAL else "rms_um"]
        assert actual.text() != "—"
        if k == "periscope":
            limit.setValue(3.)
            assert first.accepted and not second.accepted
            side.results.setCurrentRow(1)
            w.application_details.tab(3)
            capture("thresholds")
            side.results.setCurrentRow(0)
        w.view.zoom_by(1.24)
        if not check.isChecked():
            check.click()
        limit.setValue(0.01)
        assert not w.results and not w.current_export.isEnabled() and not w.all_export.isEnabled()
        assert w.view.zoom > 1 and w.current() is first
        assert first.failures and not first.hard and w.last_run == report
        assert not w.session.accepted
        try:
            w.session.export([first])
        except ValueError:
            pass
        else:
            raise AssertionError("Rejected design exported")
        w.view.fit()
        if k not in SPHERICAL:
            w.application_details.tab(3)
            capture("gates-"+k)
        w.decisions.actions[True].click()
        assert w.results == [first.result] and first.override and not first.decision()["threshold_pass"]
        w.side.filter.setCurrentIndex(2)
        assert w.current() is second and w.all_export.isEnabled() and not w.current_export.isEnabled()
        saved = save_action(w.accepted_export if k in SPHERICAL else w.all_export, directory/(k+".json"))
        assert not saved["auto_include"] and saved["count"] == len(saved["lenses"]) == 1
        row = saved["lenses"][0]
        assert row["review"]["accepted"] and row["review"]["manual"] and row["review"]["failed_thresholds"]
        assert ("design" if k in SPHERICAL else "prescription") in row
        w.decisions.actions[False].click()
        w.side.filter.setCurrentIndex(1)
        assert w.current() is first
        w.decisions.actions[None].click()
        assert not w.current() and not w.results and w.view.result is None
        w.side.filter.setCurrentIndex(0)
        side.thresholds[k].restore(defaults(mode))
        assert first.accepted and not second.accepted and second.override is False
        log = save_action(w.review_export, directory/(k+"-review.json"))
        assert len(log["entries"]) == len(w.session.entries) and log["entries"][1]["manual"] is False
        side.results.setCurrentRow(1)
        w.decisions.actions[None].click()
        assert w.results == [first.result, second.result]
        side.results.setCurrentRow(0)
        w.use_current()
        assert side.section.index() == 0
        if k not in SPHERICAL:
            assert side.editors[k].values() == first.result.request["settings"]
            w.application_details.tab(0)
        w.resize(1040, 695)
        w.adjust_panels()
        capture("small-"+k)
        assert side.filter.geometry().right() < side.width()
        w.resize(1450,920)
        w.adjust_panels()

    for k in reversed(modes()):
        side.family.setCurrentIndex(side.family.findData(k))
        assert w.current() is history[k] and w.current().accepted
    side.family.setCurrentIndex(side.family.findData("periscope"))
    side.mode.items[0].click()
    side.attempts.setValue(1)
    side.seed.setText("24682")
    side.editors["periscope"].controls["fold_scale"].setValue(.74)
    side.go.click()
    settle(w)
    assert not w.results and w.current().hard and not w.decisions.actions[True].isEnabled()
    w.debug_limits = {}
    w.decide(True)
    assert not w.results and not w.current_export.isEnabled()
    assert w.last_run["status"] == "Attempt limit reached"
    w.application_details.tab(3)
    capture("invalid-periscope")
    report = ApplicationReport(w)
    report.show()
    capture("application-report", report)
    with patch("run_report.QFileDialog.getSaveFileName", return_value=(str(directory/"run.json"), "")):
        report.export.click()
    report.close()
    payload = json.loads((directory/"run.json").read_bytes())
    assert len(payload["attempts"]) == 1 and payload["attempts"][0]["hard_failures"]
    assert payload["accepted"] == 0
    side.reset_mode()
    previous = w.current()
    side.count.setValue(100)
    side.go.click()
    assert w.job is not None
    side.go.click()
    settle(w)
    assert w.last_run["status"] == "cancelled" and w.current() is previous
    assert "torch" not in sys.modules
    print("PASS   ·   seven systems, live gates, manual review, hard rejection, JSON, reports and cancellation")


if __name__ == "__main__":
    app = verify.app = application()
    if len(QFontDatabase.families()) < 4:
        for name in ("segoeui", "seguisb", "segoeuib", "CascadiaMono", "consola", "arial"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+name+".ttf")
    window = Window(initial=False)
    window.failure = None
    try:
        with TemporaryDirectory(dir=HOME/".runtime") as folder:
            exercise(app, window, Path(folder), "--screens" in sys.argv)
    finally:
        window.close()
        app.processEvents()
