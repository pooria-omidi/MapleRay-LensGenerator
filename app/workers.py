"""Isolated search workers and a separate CPU-only training exporter."""
from __future__ import annotations
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from PySide6.QtCore import QThread, Signal
from optics import HERE, measure, refocus, Rejected
from review import Diversity, failed, measurements, snapshot
from components import MODEL, ensure, ready
from batch import Specialty, Entry, modes, public_request, thresholds
from design_api import Cancelled
from sweep import Plan, at_point


def runtime(device):
    """Both search backends use the GUI's NumPy. Only training export needs torch."""
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    if device != "export":
        program = Path(sys.executable).with_name("python.exe") if os.name=="nt" else Path(sys.executable)
    else:
        ensure("export")
        program = MODEL
    if not program.is_file():
        raise RuntimeError(f"Python runtime not found at {program}")
    return program, env


def spawn(device, script, *args):
    program, env = runtime(device)
    return subprocess.Popen([str(program), "-B", "-X", "utf8", "-u", str(HERE / script), *args],
                            env=env, cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class Engine:
    """At most one worker is alive. Keep compiled CUDA code warm between jobs."""
    def __init__(self):
        self.process = self.device = self.name = None

    def stop(self):
        proc, self.process = self.process, None
        if proc:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            proc.stdin.close()
            proc.stdout.close()

    def kill(self):
        proc = self.process
        if proc and proc.poll() is None:
            proc.kill()

    def _read(self):
        errors = []
        for line in self.process.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                errors.append(line)
                continue
            if "error" in msg:
                raise RuntimeError(msg["error"])
            return msg
        raise RuntimeError("".join(errors[-4:]).strip() or "The solver stopped.")

    def start(self, device):
        if self.process and self.process.poll() is None and self.device == device:
            return
        self.stop()
        self.device = device
        self.selection = None
        self.process = (spawn("cpu", "engine/systems.py") if device == "specialty"
                        else spawn(device, "engine/search.py", device))
        self.name = self._read()["ready"]

    def batch(self, req):
        selection = req.get("catalog_selection")
        if selection == self.selection and "materials" in req:
            req = {k:v for k, v in req.items() if k != "materials"}
        self.process.stdin.write(json.dumps(req)+"\n")
        self.process.stdin.flush()
        answer = self._read()
        self.selection = selection
        return answer


class Generation(QThread):
    progress = Signal(str)
    produced = Signal(object)
    problem = Signal(str)

    def __init__(self, engine, params, parent=None):
        super().__init__(parent)
        self.engine, self.params = engine, params
        self.count = self.starts = 0
        self.elapsed = 0.
        self.failed = False
        self.debug_limits = {}
        self.filtered = 0
        self.unique = False
        self.reasons = Counter()
        self.diversity = Diversity()
        self.accepted = []
        self.held = []
        self.batches = []
        self.stop_reason = "complete"
        self.plan = Plan(params)

    def report(self):
        return dict(schema="lensgenerator.run.1", auto_include=False, review_only=True,
                    coverage=self.plan.points,
                    request=public_request(self.params),
                    limits=self.debug_limits, skip_similar=self.unique,
                    starts=self.starts, elapsed_s=self.elapsed, status=self.stop_reason,
                    rejections=dict(self.reasons), batches=self.batches,
                    diversity=self.diversity.summary(), lenses=self.accepted,
                    reviewable_rejections=len(self.held),
                    dls_columns=["free curvature × EFL (one per surface except last)",
                                 "focus shift / (0.06 × EFL)", "normalized squared loss",
                                 "evaluations", "accepted steps", "damping"])

    def cancel(self):
        self.requestInterruption()
        self.engine.kill()

    def run(self):
        t0 = time.perf_counter()
        try:
            self.work()
        except Cancelled:
            self.stop_reason = "cancelled"
        except Exception as exc:
            self.engine.stop()
            if not self.isInterruptionRequested():
                self.failed = True
                self.stop_reason = str(exc)
                traceback.print_exc()
                self.problem.emit(str(exc))
        finally:
            if self.isInterruptionRequested():
                self.stop_reason = 'cancelled'
            self.elapsed = time.perf_counter()-t0

    def work(self):
        req = self.params
        device = req["device"]
        want = req["count"]
        if device == "gpu" and not ready("gpu"):
            self.progress.emit("Checking the NVIDIA driver and preparing GPU support (70 MiB)…")
        else:
            self.progress.emit("Starting the CUDA solver…" if device == "gpu" else "Starting the CPU solver…")
        if self.isInterruptionRequested():
            return
        self.engine.start(device)
        max_empty = 8
        empty = 0
        batch = 0
        last_problem = ""
        seen = set()
        budget = req.get("attempts", max(8, want*4))
        while self.count < want and not self.isInterruptionRequested() and batch < budget:
            point = self.plan.next()
            if point is None and (self.plan.points or empty >= max_empty):
                break
            item = at_point(req, point) if point else dict(req)
            item["seed"] = (req["seed"]+batch) % 1_000_000_000
            name = f"{point['label']} {point['value']:g} {point['unit']}" if point else "Annealing + DLS"
            self.progress.emit(f"{device.upper()}   ·   Round {batch+1}   ·   {name}   ·   {self.count} / {want} kept")
            pool = self.engine.batch(item)
            self.starts += pool["starts"]
            self.reasons.update(pool["rejections"])
            self.batches.append(dict(seed=item["seed"], starts=pool["starts"], sweep_point=item.get("sweep_point"),
                                     annealing=pool["annealing"],
                                     shortlisted=len(pool["candidates"]), verified=0, kept=0))
            self.progress.emit(f"MapleRay   ·   {self.starts:,} starts   ·   {len(pool['candidates'])} candidates   ·   {self.count} / {want} kept")
            before = self.count
            quota = min(want-self.count, max(1, min(6, want//5)))
            if point:
                quota = min(quota, point["target"]-point["accepted"])
                self.plan.record(point, 0)
            for i, raw in enumerate(pool["candidates"]):
                if self.isInterruptionRequested():
                    return
                raw["provenance"].update(batch=batch, raw_index=i, run_seed=req["seed"])
                token = tuple((s["z"], s["c"]) for s in raw["final"]["surfaces"])
                if token in seen:
                    self.reasons["Exact duplicate"] += 1
                    continue
                self.batches[-1]["verified"] += 1
                try:
                    if "object_distance_mm" in req:
                        result = self.finite_result(raw, item)
                    else:
                        result = measure(raw)
                except (Rejected, ValueError) as exc:
                    last_problem = str(exc)
                    self.reasons['Ray failure' if last_problem.startswith('Ray ') else last_problem] += 1
                    continue
                if self.isInterruptionRequested():
                    return
                if not result.passed:
                    self.reasons["RMS limit (25 µm)"] += 1
                    last_problem = "Spot radius above the 25 µm limit."
                    self.hold(result)
                    continue
                if self.debug_limits:
                    from debug_panel import FIELDS
                    bad = failed(measurements(result), self.debug_limits)
                    if bad:
                        self.filtered += 1
                        self.reasons.update(FIELDS[k][0] for k in bad)
                        last_problem = "Constraints: " + ", ".join(FIELDS[k][0] for k in bad)
                        self.hold(result)
                        continue
                group = self.diversity.add(result, self.unique)
                if group is None:
                    self.reasons["Similar layout"] += 1
                    last_problem = "Similar layout"
                    continue
                self.accepted.append(dict(snapshot(result), geometry_class=group))
                self.batches[-1]["kept"] += 1
                self.count += 1
                if point:
                    point["accepted"] += 1
                    point["empty"] = 0
                self.produced.emit(result)
                seen.add(token)
                # Use fresh structures for small batches. Avoid a single family
                # occupying all the results in a large exploratory run.
                if self.count-before >= quota:
                    break
            batch += 1
            empty = empty+1 if before == self.count else 0
        if self.count != want and not self.isInterruptionRequested():
            self.stop_reason = ("Sweep budgets exhausted" if self.plan.points else
                                "Eight consecutive empty rounds" if empty >= max_empty else "Round limit reached")
            self.last_problem = last_problem

    def hold(self, result):
        # A bounded inspection sample. All rejection counts stay in the run report.
        if len(self.held) < 100:
            self.held.append(result)

    def finite_result(self, raw, req):
        from finite import refine
        refocus(raw, req["object_distance_mm"], req["object_height_mm"])
        rounds = req.get("refine_steps", 10)
        if not rounds:
            return measure(raw)
        refined = refine(raw, rounds, self.isInterruptionRequested)
        options = []
        for design in (raw, refined):
            try:
                options.append(measure(design))
            except (Rejected, ValueError):
                continue
        if not options:
            raise Rejected("Finite ray verification failed")
        # Prefer a usable result. Keep the original when fitting damages the detector checks.
        def rank(r):
            actual = measurements(r)
            return not r.passed, bool(failed(actual, self.debug_limits)), actual["rms"]
        return min(options, key=rank)


class ApplicationGeneration(Generation):
    """One independently seeded solve per attempt. Hard failures never count."""
    def work(self):
        req = self.params
        mode = modes()[req["kind"]]
        self.progress.emit(f"Preparing {mode.title}…")
        if self.isInterruptionRequested():
            return
        self.engine.start("specialty")
        for i in range(req["attempts"]):
            if self.isInterruptionRequested() or self.count >= req["count"]:
                return
            point = self.plan.next()
            if self.plan.points and point is None:
                break
            current = at_point(req, point) if point else dict(req)
            current["seed"] = (req["seed"]+i) % 1_000_000_000
            name = f"{point['label']} {point['value']:g} {point['unit']}" if point else mode.title
            self.progress.emit(f"{name}   ·   Attempt {i+1} / {req['attempts']}   ·   "
                               f"{self.count} / {req['count']} accepted")
            t0 = time.perf_counter()
            reply = self.engine.batch(current)
            if self.isInterruptionRequested():
                return
            self.starts += 1
            row = dict(seed=current["seed"], elapsed_s=time.perf_counter()-t0, accepted=False,
                       sweep_point=current.get("sweep_point"))
            self.batches.append(row)
            if "rejection" in reply:
                self.plan.record(point, 0)
                row["reason"] = reply["rejection"]
                self.reasons[row["reason"]] += 1
                continue
            result = Specialty(reply["design"], public_request(current))
            item = Entry(result)
            item.apply(self.debug_limits)
            row.update(item.decision(), metrics=item.metrics)
            self.plan.record(point, int(item.accepted))
            if item.accepted:
                self.count += 1
                self.produced.emit(result)
            else:
                self.hold(result)
                self.reasons.update(item.hard)
                self.reasons.update(g.label for g in mode.gates if g.key in item.failures)
                self.filtered += 1
        if self.count < req["count"]:
            self.stop_reason = "Sweep budgets exhausted" if self.plan.points else "Attempt limit reached"

    def report(self):
        return dict(schema="lensgenerator.application-run.1", auto_include=False, review_only=True,
                    coverage=self.plan.points,
                    request=public_request(self.params), elapsed_s=self.elapsed, status=self.stop_reason,
                    thresholds=thresholds(modes()[self.params["kind"]], self.debug_limits),
                    rejections=dict(self.reasons), attempts=self.batches, accepted=self.count,
                    reviewable_rejections=len(self.held))
