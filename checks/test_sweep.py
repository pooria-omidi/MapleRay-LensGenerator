"""Deterministic controls, coverage and preset tests for the public desktop."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import verify
from verify import HOME, QFontDatabase, QFileDialog, Window, application, settle
from batch import modes, SPHERICAL
from presets import capture, restore, validate
from sweep import Plan, targets
from sweep_panel import SweepPanel, Coverage
from review_panel import BatchReview
from PySide6.QtCore import Qt, QItemSelectionModel


def invalid(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Invalid preset or sweep was accepted.")


def exercise(app, studio, folder):
    def shot(widget, filename):
        for _ in range(3):
            app.processEvents()
        if "--screens" in sys.argv:
            (HOME/"screens").mkdir(exist_ok=True)
            assert widget.grab().save(str(HOME/"screens"/(filename+".png")))

    w = studio
    s = w.side
    w.resize(1450,920)
    w.show()
    app.processEvents()
    w.adjust_panels()

    # A deliberately unsuccessful middle target cannot donate its quota.
    spec = dict(key="efl", start=65., end=35., points=3)
    req = dict(kind="infinity", count=7, attempts=11, sweep=spec)
    plan = Plan(req)
    while (point := plan.next()) is not None:
        plan.record(point, int(point["index"] != 2))
    assert [p["target"] for p in plan.points] == [3,2,2]
    assert [p["accepted"] for p in plan.points] == [3,0,2]
    assert [p["attempts"] for p in plan.points] == [3,4,2]
    for invalid_spec in (dict(spec, end=65.), dict(spec, points=9), dict(spec, key="not_a_parameter"),
                         dict(spec, start=float("nan")), dict(spec, end=0.), dict(spec, end=64.999)):
        invalid(targets, "infinity", invalid_spec, 7, 11)

    for key, mode in modes().items():
        s.family.setCurrentIndex(s.family.findData(key))
        s.example.trigger()
        for idx in [0,1,2]:
            s.mode.items[idx].click()
            source = capture(w)
            assert "materials" not in json.dumps(source)
            validate(w, source)
            s.seed.clear()
            restore(w, source)
            assert capture(w) == source
        s.count.setValue(4)
        s.seed.setText("24681")
        s.go.click()
        settle(w)
        rows = w.last_run["coverage"]
        assert len(rows)==2 and sum(r["accepted"] for r in rows) == len(w.results)
        assert all(r["attempts"] <= r["budget"] and r["target"] == 2 for r in rows)
        assert len(w.results) == 4, (key, rows)
        for item in w.session.accepted:
            point = item.request["sweep_point"]
            r = rows[point["index"]-1]
            assert point["value"] == r["value"]
            if key in SPHERICAL:
                assert item.result.spec[r["key"]] == r["value"]
            else:
                assert item.request["settings"][r["key"]] == r["value"]
        print(key, [(r["value"],r["accepted"],r["attempts"]) for r in rows])
        if key == "periscope":
            s.section.items[1].click()
            w.application_details.tab(3)
            shot(w, "sweep-rejections")
        if key == "finite":
            s.sweeps[key] = dict(key="object_distance_mm", start=400., end=60., points=2)
            invalid(s.params)
            s.reset_mode()

    s.family.setCurrentIndex(0)
    s.example.trigger()
    s.count.setValue(6)
    s.mode.items[2].click()
    editor = SweepPanel(s)
    editor.show()
    editor.points.setValue(3)
    editor.end.setValue(editor.start.value())
    assert not editor.apply.isEnabled()
    editor.end.setValue(65)
    assert editor.apply.isEnabled() and editor.table.rowCount()==3
    s.sweeps[s.kind] = editor.spec
    shot(editor,"sweep-dialog")
    editor.close()
    s.sweep_display()
    s.idle()
    w.debug_limits = {"rms": 10.}
    w.unique = True
    s.seed.setText("24681")
    original = capture(w)
    path = folder/"lens.json"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path),"")):
        s.presets.actions()[-1].trigger()
    assert json.loads(path.read_bytes()) == original
    s.family.setCurrentIndex(6)
    s.mode.items[1].click()
    s.count.setValue(2)
    s.family.setCurrentIndex(0)
    assert capture(w) == original
    s.family.setCurrentIndex(6)
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path),"")):
        s.presets.actions()[-2].trigger()
    assert capture(w) == original
    for update in ({"device":"other"}, {"seed":-1}, {"count":101}, {"elements":80}, {"groups":1},
                   {"attempts":0}, {"sweep":{"points":90}}, {"materials":[]}, {"efl":1.e15}):
        bad = deepcopy(original)
        bad["request"].update(update)
        invalid(restore, w, bad)
        assert capture(w) == original
    for update in ({"thresholds":{"rms":.0001}}, {"thresholds":{"unknown":41}}, {"catalog":{}},
                   {"skip_similar":"yes"}, {"schema":"optical.matched.1"}):
        invalid(restore, w, dict(original, **update))
        assert capture(w)==original
    w.unique = False
    s.go.click()
    settle(w)
    assert [r.spec["efl"] for r in w.results]==[35.,50.,65.,35.,50.,65.]
    shot(w,"sweep-example")
    if "--power" in sys.argv:
        from types import SimpleNamespace
        verify.options = SimpleNamespace(screens=False)
        verify.export_ui(w, folder, True)
    review = BatchReview(w)
    review.resize(1110, 495)
    review.show()
    table = review.table
    table.sortItems(4, Qt.DescendingOrder)
    table.clearSelection()
    selection = table.selectionModel()
    for i in (0, 2):
        selection.select(table.model().index(i,0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    choice = {j for _,j in review.selected()}
    assert len(choice) == 2
    review.actions[False].click()
    assert {i for i,e in enumerate(w.session.entries) if e.override is False}==choice
    assert len(w.results)==4
    shot(review, "review-batch")
    review.actions[None].click()
    assert len(w.results)==6
    table.selectRow(3)
    selected = review.selected()[0][1]
    review.inspect.click()
    assert w.current() is w.session.entries[selected]
    review.close()
    panel = Coverage(w)
    panel.show()
    shot(panel,"sweep-coverage")
    panel.close()
    w.resize(1040,695)
    w.adjust_panels()
    shot(w,"sweep-compact")
    tile = s.results.itemWidget(s.results.item(0))
    assert tile.width() <= s.results.viewport().width()
    # A physical aperture failure cannot be compensated by another sweep value.
    s.family.setCurrentIndex(s.family.findData("periscope"))
    s.example.trigger()
    s.count.setValue(4)
    s.mode.items[2].click()
    s.sweeps["periscope"] = dict(key="fold_scale", start=.74, end=1., points=2)
    s.sweep_display()
    s.attempts.setValue(4)
    s.go.click()
    settle(w)
    assert len(w.results)==2 and len(w.session.entries)==4
    assert [r["accepted"] for r in w.last_run["coverage"]] == [0,2]
    assert [r["attempts"] for r in w.last_run["coverage"]] == [2,2]
    assert all(r.hard for r in w.session.entries[2:])
    assert len(w.session.export()["lenses"]) == 2
    review = BatchReview(w)
    review.table.selectAll()
    review.actions[True].click()
    assert len(w.results)==2 and all(r.override is None for r in w.session.entries[2:])
    review.close()
    print("PASS   ·   mixed specifications, allocation, actual shortfall, presets and invalid inputs")


if __name__ == "__main__":
    app = verify.app = application()
    if len(QFontDatabase.families()) < 4:
        for name in ("segoeui","seguisb","segoeuib","CascadiaMono","consola","arial"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+name+".ttf")
    window = Window(initial=False)
    window.failure = None
    try:
        with TemporaryDirectory(dir=HOME/".runtime") as folder:
            exercise(app,window,Path(folder))
    finally:
        window.close()
        app.processEvents()
