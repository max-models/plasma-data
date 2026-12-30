"""Several points of a scan at the same time, each in a process of its own."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from multiprocessing import Pipe
from pathlib import Path

import cloudpickle
import numpy as np
import pytest
import xarray as xr

from plasma_data import RunOutput, ScanCode, ScanPoints, _workers, run_scan
from plasma_data.scan import _Job, _Reader


class Line(RunOutput):
    """A number and an array."""

    def __init__(self, height):
        self.height = height

    def keys(self):
        return ("line",)

    def _read(self, name):
        x = np.arange(3) / 3
        return xr.DataArray(self.height * x, dims="x", coords={"x": x}, name=name)


def run(setup, folder):
    time.sleep(setup.get("pause", 0.0))
    if setup["height"] == 13.0:
        raise ValueError("bad luck")
    if setup["height"] == 11.0:
        os.kill(os.getpid(), signal.SIGSEGV)
    if folder is not None:
        with (folder.parent / "runs.txt").open("a") as file:
            file.write(f"{setup['height']}\n")
        (folder / "out.json").write_text(json.dumps(setup["height"]))
    return Line(setup["height"])


CODE = ScanCode(
    name="plasma-data",
    run=run,
    open=lambda setup, folder: Line(json.loads((folder / "out.json").read_text())),
    is_finished=lambda folder: (folder / "out.json").exists(),
    describe=lambda setup: {k: v for k, v in setup.items() if k != "seed"},
)


def heights(*values, **others):
    return ScanPoints.product({"height": list(values), **others})


def scan(points, code=CODE, **options):
    return run_scan(points, code, **({"workers": 2, "progress": None} | options))


def test_the_results_are_those_of_one_after_the_other(tmp_path):
    factor = 2.0
    # the first run ends last
    points = ScanPoints(
        tuple({"height": h, "pause": p} for h, p in ((1.0, 0.5), (2.0, 0.0), (3.0, 0))),
        {"height": 3},
        {"height": ("height", [1.0, 2.0, 3.0])},
    )
    options = {"measure": lambda out: {"top": factor * out.height}, "products": "line"}
    alone = scan(points, workers=1, **options)
    for folder in (None, tmp_path, tmp_path):  # the last time they are only read
        lines = []
        ds = scan(points, folder=folder, progress=lines.append, **options)
        xr.testing.assert_identical(ds, alone)
        assert len(lines) == 3
    assert all(line.endswith("kept") for line in lines)
    assert len((tmp_path / "runs.txt").read_text().split()) == 3
    np.testing.assert_array_equal(ds.top, [2.0, 4.0, 6.0])


def test_two_runs_are_made_at_the_same_time(tmp_path):
    def meet(setup, folder):
        (tmp_path / f"{setup['height']}").touch()
        for _ in range(2000):
            if len(list(tmp_path.iterdir())) == 2:
                return Line(float(os.getpid()))
            time.sleep(0.01)
        raise TimeoutError("the other run did not start")

    code = ScanCode("plasma-data", meet, CODE.open, CODE.is_finished, CODE.describe)
    ds = scan(heights(1.0, 2.0), code, measure=lambda out: {"pid": out.height})
    assert (ds.failure == "").all()
    assert len({os.getpid(), *ds.pid.values}) == 3


@pytest.mark.parametrize("workers", [1, 3])
def test_equal_points_are_one_run(tmp_path, workers):
    points = heights(1.0, seed=[1, 2, 3, 4])  # the code does not use the seed
    ds = scan(points, folder=tmp_path, measure=lambda out: out.height, workers=workers)
    assert (ds["value"] == 1.0).all()
    assert (tmp_path / "runs.txt").read_text().split() == ["1.0"]


def test_a_run_that_fails_or_ends_its_process_is_one_failure(tmp_path):
    points = heights(11.0, 1.0, 13.0, 2.0, 3.0)
    ds = scan(points, folder=tmp_path, measure=lambda out: {"top": out.height})
    np.testing.assert_array_equal(ds.top, [np.nan, 1.0, np.nan, 2.0, 3.0])
    died, _, failed, *_ = ds.failure.values.tolist()
    assert died == "Died: its process ended with signal SIGSEGV"
    assert failed == "ValueError: bad luck"
    records = [json.loads(p.read_text()) for p in tmp_path.glob("*/point.json")]
    assert sorted(r["error"] for r in records if "error" in r) == [died, failed]
    assert not any("running" in record for record in records)


def test_a_mistake_in_measure_ends_the_other_runs(tmp_path):
    points = ScanPoints(
        ({"height": 1.0}, {"height": 2.0, "pause": 60.0}),
        {"height": 2},
        {"height": ("height", [1.0, 2.0])},
    )
    started = time.monotonic()
    with pytest.raises(AttributeError, match="nothing") as raised:
        scan(points, folder=tmp_path, measure=lambda out: out.nothing)
    assert time.monotonic() - started < 30
    if sys.version_info >= (3, 11):
        assert raised.value.__notes__[0] == "in the results of height=1.0"
    # both points can be run again
    points = heights(1.0, 2.0)
    assert (scan(points, folder=tmp_path, measure=lambda o: 1.0).failure == "").all()


SCRIPT = """
import os, signal, sys, time
from pathlib import Path
from plasma_data import ScanCode, ScanPoints, run_scan

here = Path(sys.argv[1])
signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell job ignores it

def run(setup, folder):
    (here / f"{setup['a']}.pid").write_text(str(os.getpid()))
    time.sleep(120)

code = ScanCode("plasma-data", run, None, lambda f: False, lambda s: s)
run_scan(ScanPoints.product({"a": [1, 2]}), code, measure=lambda o: 1, workers=2)
"""


@pytest.mark.parametrize("how", [signal.SIGINT, signal.SIGKILL])
def test_the_workers_end_with_the_scan(tmp_path, how):
    script = tmp_path / "scan.py"  # without `if __name__ == "__main__"`
    script.write_text(textwrap.dedent(SCRIPT))
    process = subprocess.Popen(
        [sys.executable, script, tmp_path],
        env=os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        stderr=subprocess.PIPE,
    )

    def pids():
        return [int(p.read_text() or 0) for p in tmp_path.glob("*.pid")]

    def wait(condition):
        for _ in range(3000):
            if condition():
                return True
            time.sleep(0.01)
        return False

    assert wait(lambda: len(pids()) == 2 and all(pids())), process.stderr.read()
    process.send_signal(how)
    process.communicate(timeout=30)
    assert process.returncode != 0

    def gone(pid):
        state = Path(f"/proc/{pid}/stat")
        if state.exists():  # one that nobody has waited for is gone too
            return state.read_text().rsplit(")", 1)[1].split()[0] == "Z"
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    assert wait(lambda: all(gone(pid) for pid in pids()))


def test_the_workers_share_the_threads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8,2")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "0")
    monkeypatch.setenv("OMP_PROC_BIND", "true")
    env = _workers._environment(3)
    assert (env["OMP_NUM_THREADS"], env["OMP_PROC_BIND"]) == ("2", "false")
    assert "OMPI_COMM_WORLD_RANK" not in env
    assert _workers._environment(20)["OMP_NUM_THREADS"] == "1"
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert 1 <= _workers._threads() <= os.cpu_count()
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert _workers._threads() == os.cpu_count()


class Locked(Exception):
    """An error that cannot be sent."""

    def __init__(self, one, two):
        super().__init__("locked")
        self.lock = threading.Lock()


def test_what_a_worker_answers():
    ours, theirs = Pipe()

    def work(task):
        if task == "locked":
            raise Locked(1, 2)
        return 1 / task

    thread = threading.Thread(target=_workers.serve, args=(theirs,))
    thread.start()
    ours.send_bytes(cloudpickle.dumps(work))
    answers = []
    for task in (4, 0, "locked"):
        ours.send_bytes(cloudpickle.dumps(task))
        answers.append(cloudpickle.loads(ours.recv_bytes()))
    ours.close()
    thread.join(10)
    assert not thread.is_alive()
    assert answers[0] == (True, 0.25)
    assert answers[1][0] is False
    assert isinstance(answers[1][1], ZeroDivisionError)
    assert isinstance(answers[2][1], RuntimeError)
    assert "Locked: locked" in str(answers[2][1])


@pytest.mark.parametrize("kept", [False, True])
def test_the_work_on_a_point(tmp_path, kept):
    job = _Job(CODE, _Reader(lambda out: {"top": out.height}, ["line"]))
    if kept:
        (tmp_path / "out.json").write_text("2.0")
    seconds, failure, results = job(({"height": 2.0}, tmp_path, {}, kept))
    assert seconds >= 0
    assert failure is None
    assert results[0] == {"top": (2.0, {})}
    np.testing.assert_allclose(results[1]["line"], [0, 2 / 3, 4 / 3])
    *_, failure, results = job(({"height": 13.0}, tmp_path / "no", {}, False))
    assert failure.error == "ValueError: bad luck"
