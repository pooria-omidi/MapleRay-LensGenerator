"""Isolated search workers and a separate CPU-only training exporter."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from PySide6.QtCore import QThread, Signal
from optics import HERE, measure, Rejected
from components import MODEL, ensure, ready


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
        self.process = spawn(device, "engine/search.py", device)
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

    def cancel(self):
        self.requestInterruption()
        self.engine.kill()

    def run(self):
        t0 = time.perf_counter()
        try:
            self.work()
        except Exception as exc:
            self.engine.stop()
            if not self.isInterruptionRequested():
                self.failed = True
                traceback.print_exc()
                self.problem.emit(str(exc))
        finally:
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
        while self.count < want and not self.isInterruptionRequested() and empty < max_empty:
            self.progress.emit(f"Searching on {device.upper()}  ·  {self.count} / {want} lenses")
            item = dict(req, seed=req["seed"]+batch)
            pool = self.engine.batch(item)
            self.starts += pool["starts"]
            self.progress.emit(f"Tracing in MapleRay  ·  {self.starts:,} starts  ·  {self.count} / {want} lenses")
            before = self.count
            for i, raw in enumerate(pool["candidates"]):
                if self.isInterruptionRequested() or self.count == want:
                    return
                raw["provenance"].update(batch=batch, raw_index=i, run_seed=req["seed"])
                token = tuple((s["z"], s["c"]) for s in raw["final"]["surfaces"])
                if token in seen:
                    continue
                try:
                    result = measure(raw)
                except (Rejected, ValueError) as exc:
                    last_problem = str(exc)
                    continue
                if self.isInterruptionRequested():
                    return
                if not result.passed:
                    last_problem = "Spot radius above the 25 µm limit."
                    continue
                self.count += 1
                self.produced.emit(result)
                seen.add(token)
                # Use fresh structures for small batches. Avoid a single family
                # occupying all the results in a large exploratory run.
                if self.count-before >= max(1, min(6, want//5)):
                    break
            batch += 1
            empty = empty+1 if before == self.count else 0
        if self.count != want and not self.isInterruptionRequested():
            self.failed = True
            self.problem.emit(f"Found {self.count} of {want} lenses after {self.starts:,} starts. "
                              "Try a larger F-number, a smaller field or more elements."
                              + (f"\n\nLast check: {last_problem}" if last_problem else ""))
