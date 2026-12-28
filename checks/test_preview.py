"""Exercise 0.2.0 through GUI controls, with no network or model runtime."""
import json
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import time
import verify
from verify import Window, application, HOME, QFontDatabase
import numpy as np
from debug_panel import DebugPanel
from run_report import Report, write_json
from review import Diversity, first_order
from optics import measure


def exercise_preview(app, w, folder, screens=False, gpu=False):
    def capture(widget, name):
        app.processEvents()
        if screens:
            (HOME/"screens").mkdir(exist_ok=True)
            assert widget.grab().save(str(HOME/"screens"/(name+".png")))

    w.resize(1450,920)
    w.show()
    app.processEvents()
    w.adjust_panels()
    side = w.side
    side.seed.setText("24681")
    if gpu:
        side.device.items[1].click()
    w.unique = True
    w.debug_limits = dict(rms=3.,center=1.,diameter=12.,edge=.5,clearance=.2,air=.25)
    side.go.click()
    verify.settle(w)
    assert len(w.results)==4
    report = w.last_run
    assert report["status"]=="complete"
    assert sum(report["diversity"]["class_sizes"])==4
    assert len(report["diversity"]["class_sizes"])==4
    assert all(len(b["annealing"])==6 for b in report["batches"])
    assert sum(b["kept"] for b in report["batches"])==4
    write_json(folder/"run.json", report)
    assert json.loads((folder/"run.json").read_bytes())["schema"]=="lensgenerator.run.1"
    for row, result in zip(report["lenses"],w.results):
        assert row["checks"]["rms"]<=3.000001
        assert len(row["dls"])==43
        assert np.all(np.diff(np.array(row["dls"])[:,-4])<=0)
        assert np.all(np.diff(np.array(row["dls"])[:,-3])>0)
        assert len(row["first_order"])==1+result.groups
        for m in row["first_order"]:
            np.testing.assert_allclose(m["A"]*m["D"]-m["B_mm"]*m["C_per_mm"],1.)
        assert abs(row["first_order"][0]["efl_mm"]-50.)<1.e-7
    div = Diversity()
    assert div.add(w.results[0])==1 and div.add(w.results[0],True) is None
    assert div.add(w.results[0])==1 and div.summary()["effective_classes"]==1
    w.details.tabs[3][0].click()
    capture(w,"first-order")
    for cls, name in ((DebugPanel,"constraints"),(Report,"report")):
        panel = cls(w)
        if cls is DebugPanel:
            panel.resize(595,810)
        panel.show()
        capture(panel,name)
        if cls is Report:
            assert panel.pick.parentWidget().rect().contains(panel.pick.geometry())
            panel.pick.setCurrentIndex(1)
            assert panel.plot.values == [step[-4] for step in report["lenses"][1]["dls"]]
        panel.close()
    side.conjugate.items[1].click()
    side.seed.setText("24681")
    if gpu:
        side.device.items[1].click()
    side.count.setValue(2)
    side.go.click()
    verify.settle(w)
    assert side.conjugate.index()==1
    assert len(w.results)==2 and "Finite" in w.all_export.text()
    capture(w,"finite")
    w.use_current()
    assert side.distance.get()==500 and side.height_field.get()==25
    for i in [1,2,0]:
        w.details.tabs[i][0].click()
        capture(w,"finite-"+str(i))
    with patch("run_report.QFileDialog.getSaveFileName",return_value=(str(folder/"finite.json"),"")):
        w.all_export.trigger()
    data = json.loads((folder/"finite.json").read_bytes())
    assert data["schema"]=="lensgenerator.finite.1" and not data["auto_include"]
    assert len(data["lenses"])==2
    for row in data["lenses"]:
        design = row["design"]
        r = measure(design)
        assert r.passed and r.finite
        assert r.aim_error<1.e-8 and r.lens["stop"]["position"]=="front"
        np.testing.assert_allclose(r.paths[:,:,:,0,0],-500)
        np.testing.assert_allclose(r.paths[:,2,:,0,1],25)
        np.testing.assert_allclose(r.rms,row["verification"]["rms_um"])
        assert r.centers[-1,1]<0
        m = first_order(r.lens)[0]
        gap = design["first"]["paraxial_gap_mm"]
        assert abs((m["A"]+gap*m["C_per_mm"])*500+m["B_mm"]+gap*m["D"])<1.e-7
    assert "torch" not in sys.modules
    side.reset()
    assert side.conjugate.index()==0
    # Check that a failed run keeps the previous selection and has its own report.
    before = w.current().result
    w.debug_limits = dict(rms=.01)
    assert not w.results and not w.current_export.isEnabled()
    side.seed.setText("24681")
    side.go.click()
    while w.job:
        app.processEvents()
        time.sleep(.01)
    assert not w.failure and w.last_run["rejections"] and not w.last_run["lenses"]
    assert w.current().result is before and w.report_btn.isEnabled()
    assert w.rejected_btn.isVisible() and w.session.deferred
    w.rejected_btn.click()
    assert not w.results and w.current().result is not before
    assert not w.session.deferred and not w.current_export.isEnabled()
    w.debug_limits = {}
    assert w.results and all(r.passed for r in w.results)
    print("Preview checks passed")


if __name__=="__main__":
    app = verify.app = application()
    if len(QFontDatabase.families())<4:
        for n in ("segoeui","seguisb","segoeuib","CascadiaMono","consola","arial"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+n+".ttf")
    window = Window(initial=False)
    window.failure = None
    try:
        with TemporaryDirectory(dir=HOME/".runtime") as path:
            exercise_preview(app, window, verify.Path(path), "--screens" in sys.argv, "--gpu" in sys.argv)
    finally:
        window.close()
        app.processEvents()
