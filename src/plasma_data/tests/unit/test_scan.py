"""Parameter scans over a small code whose runs take no time."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import weakref
from dataclasses import dataclass, field

import numpy as np
import pytest
import xarray as xr

from plasma_data import (
    RunOutput,
    ScanCode,
    ScanPoints,
    collect_scan,
    prepare_scan,
    run_scan,
    scan,
)

OUTPUTS: weakref.WeakSet = weakref.WeakSet()


class DecayOutput(RunOutput):
    """``height * exp(-rate t)`` over the times and a grid."""

    def __init__(self, height, rate, steps=3, cells=4) -> None:
        OUTPUTS.add(self)
        t = np.arange(steps) * 0.5
        self._data = {
            "signal": xr.DataArray(
                height * np.exp(-rate * t),
                dims="t",
                coords={"t": t},
                attrs={"units": "V"},
            ),
            "profile": xr.DataArray(
                np.full((steps, cells), float(height)),
                dims=("t", "x"),
                coords={"t": t, "x": np.arange(cells) / cells},
                attrs={"units": "V"},
            ),
        }

    def keys(self):
        return tuple(self._data)

    def _read(self, name):
        return self._data[name]


@dataclass
class Decay:
    """The code: it counts its runs and can fail or stop at one of them."""

    base: dict = field(default_factory=lambda: {"height": 2.0, "rate": 1.0})
    ran: list = field(default_factory=list)
    alive: list = field(default_factory=list)
    trouble: dict = field(default_factory=dict)

    def run(self, setup, folder):
        gc.collect()
        self.alive.append(len(OUTPUTS))
        self.ran.append(dict(setup))
        trouble = self.trouble.get(len(self.ran))
        if trouble is not None:
            if folder is not None:
                (folder / "half").touch()
            raise trouble
        settings = {k: v for k, v in (self.base | setup).items() if k != "seed"}
        if folder is not None:
            assert [p.name for p in folder.iterdir()] == ["point.json"]
            (folder / "out.json").write_text(json.dumps(settings))
        return DecayOutput(**settings)

    def code(self, **changes) -> ScanCode:
        methods = {
            "name": "plasma-data",
            "run": self.run,
            "open": lambda setup, f: DecayOutput(
                **json.loads((f / "out.json").read_text())
            ),
            "is_finished": lambda f: (f / "out.json").exists(),
            "describe": lambda setup: self.base | setup,
        }
        return ScanCode(**(methods | changes))


def first(out):
    return out.evaluate("signal", t=0)


def rate(out):
    signal = out.evaluate("signal")
    return -np.polyfit(signal.t, np.log(signal), 1)[0]


@pytest.fixture
def decay():
    return Decay()


def quiet(*args, **kwargs):
    return run_scan(*args, progress=None, **kwargs)


def test_a_product_puts_every_value_at_its_place(decay):
    points = ScanPoints.product({"height": [1.0, 3.0], "rate": [0.5, 1.0, 2.0]})
    ds = quiet(
        points,
        decay.code(),
        measure=lambda out: {"rate_found": rate(out), "top": first(out)},
    )
    assert ds.rate_found.dims == ("height", "rate")
    for h in (1.0, 3.0):
        for r in (0.5, 1.0, 2.0):
            here = ds.sel(height=h, rate=r)
            assert (here.rate_found.item(), here.top.item()) == pytest.approx((r, h))
    assert ds.top.attrs == {"units": "V"}
    assert (ds.failure == "").all()
    assert ds.attrs["code"] == "plasma-data"
    assert decay.ran[1] == {"height": 1.0, "rate": 1.0}


def test_a_zip_and_no_parameter_at_all(decay):
    pairs = ScanPoints(
        ({"height": 1.0, "rate": 2.0}, {"height": 3.0, "rate": 4.0}),
        {"height": 2},
        {
            "height": ("height", [1.0, 3.0]),
            "rate": ("height", [2.0, 4.0], {"units": "Hz"}),
        },
    )
    ds = quiet(pairs, decay.code(), measure=lambda out: {"found": rate(out)})
    assert ds.found.dims == ("height",)
    np.testing.assert_allclose(ds.found, ds["rate"])
    assert ds["rate"].attrs == {"units": "Hz"}
    with pytest.raises(ValueError, match="'rate' has the name of a scanned parameter"):
        quiet(ScanPoints.product({"rate": [1.0]}), decay.code(), measure=rate)
    single = quiet(ScanPoints.product({}), decay.code(), measure=rate)
    assert single["rate"].item() == pytest.approx(1.0)


def test_the_result_can_be_plotted_and_written(decay, tmp_path):
    charts = pytest.importorskip("plasma_plots.charts")
    points = ScanPoints.product({"height": [1.0, 3.0], "seed": [1, 2, 3]})
    ds = quiet(points, decay.code(), measure=first, products=["profile"])
    drawn = charts.prepare_scan(ds["first"], samples="seed")
    np.testing.assert_allclose(drawn.value, [1.0, 3.0])
    ds.to_netcdf(tmp_path / "scan.nc")
    with xr.open_dataset(tmp_path / "scan.nc") as again:
        np.testing.assert_array_equal(again["first"], ds["first"])


def test_only_one_output_is_in_memory(decay):
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0, 4.0]})
    quiet(points, decay.code(), measure=first, products=["profile"])
    assert decay.alive == [0, 0, 0, 0]


# folders ----------------------------------------------------------------------------------


def test_a_stopped_scan_goes_on(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0]})
    decay.trouble = {2: KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        quiet(points, decay.code(), measure=first, folder=tmp_path)
    with pytest.raises(ValueError, match="needs a measure or products"):
        collect_scan(points, decay.code(), tmp_path)
    ds = collect_scan(points, decay.code(), tmp_path, measure=first)
    np.testing.assert_allclose(ds["first"], [1.0, np.nan, np.nan])
    assert ds.failure.values.tolist() == ["", "not finished", "not started"]
    assert len(decay.ran) == 2

    lines = []
    ds = run_scan(
        points, decay.code(), measure=first, folder=tmp_path, progress=lines.append
    )
    np.testing.assert_allclose(ds["first"], [1.0, 2.0, 3.0])
    assert len(decay.ran) == 4
    assert lines[0] == "1 of 3 (height=1.0): kept"
    # another base case is another run
    decay.base["rate"] = 1.0000001
    quiet(points, decay.code(), measure=first, folder=tmp_path)
    assert len(decay.ran) == 7
    assert len(list(tmp_path.iterdir())) == 6


def test_close_values_have_their_own_folders(decay, tmp_path):
    points = ScanPoints.product({"rate": [1.0, 1.0 + 1e-15]})
    quiet(points, decay.code(), measure=first, folder=tmp_path)
    assert len(list(tmp_path.iterdir())) == 2
    # the same value twice is one run
    points = ScanPoints.product({"rate": [3.0, 3.0]})
    ds = quiet(points, decay.code(), measure=first, folder=tmp_path)
    assert len(decay.ran) == 3
    assert not ds["first"].isnull().any()


def test_a_folder_of_something_else_is_kept(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0]})
    quiet(points, decay.code(), measure=first, folder=tmp_path)
    (folder,) = tmp_path.iterdir()
    for text in ("{}", "no json", json.dumps({"code": "other", "setup": {}})):
        (folder / "point.json").write_text(text)
        with pytest.raises(
            FileExistsError, match="is not the folder of the point height=1"
        ):
            quiet(points, decay.code(), measure=first, folder=tmp_path)
    assert (folder / "out.json").exists()


def test_a_point_that_another_process_runs_is_refused(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0]})
    decay.trouble = {1: KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        quiet(points, decay.code(), measure=first, folder=tmp_path)
    (folder,) = tmp_path.iterdir()
    record = json.loads((folder / "point.json").read_text())
    assert record["running"]["pid"] == os.getpid()
    with subprocess.Popen([sys.executable, "-c", "input()"], stdin=-1) as other:
        record["running"]["pid"] = other.pid
        (folder / "point.json").write_text(json.dumps(record))
        with pytest.raises(RuntimeError, match=f"in use by the process {other.pid}"):
            quiet(points, decay.code(), measure=first, folder=tmp_path)
        other.communicate(b"\n")
    quiet(points, decay.code(), measure=first, folder=tmp_path)


def test_runs_of_another_version_are_kept_with_a_warning(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0]})
    quiet(points, decay.code(), measure=first, folder=tmp_path)
    (folder,) = tmp_path.iterdir()
    record = json.loads((folder / "point.json").read_text())
    record["versions"] = {}
    (folder / "point.json").write_text(json.dumps(record))
    with pytest.warns(UserWarning, match="1 of 1 points were run by another version"):
        quiet(points, decay.code(), measure=first, folder=tmp_path)
    assert len(decay.ran) == 1


def test_a_setup_without_a_file_form_needs_no_folder(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0]})
    code = decay.code(describe=lambda setup: {"wave": np.sin})
    quiet(points, code, measure=first)
    with pytest.raises(TypeError, match="height=1.0.*cannot be kept in a folder"):
        quiet(points, code, measure=first, folder=tmp_path / "scan")
    assert len(decay.ran) == 1
    described = {"a": np.float64(1), "b": np.arange(2), "c": tmp_path}
    quiet(
        points, decay.code(describe=lambda s: described), measure=first, folder=tmp_path
    )


# failures ---------------------------------------------------------------------------------


def with_input(decay):
    """Return the code with an input file, which refuses a height of 9."""

    def write(setup, folder):
        (folder / "in.json").write_text(json.dumps(decay.base | setup))
        if setup["height"] == 9.0:
            raise TypeError("no file form")

    return decay.code(write=write)


def test_a_prepared_scan_is_run_here_or_elsewhere(decay, tmp_path):
    code, root = with_input(decay), tmp_path / "scan"
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0, 1.0]})
    folders = prepare_scan(points, code, root)
    assert [f.name.split("_")[0] for f in folders] == [
        "height=1.0",
        "height=2.0",
        "height=3.0",
    ]
    assert sorted(root.iterdir()) == sorted(folders)
    with pytest.raises(RuntimeError, match="not started"):
        collect_scan(points, code, root, measure=first)
    # another program runs one and starts another
    (folders[0] / "in.json").rename(folders[0] / "out.json")
    (folders[1] / "log").touch()
    assert prepare_scan(points, code, root) == folders
    assert (folders[1] / "log").exists()
    ds = collect_scan(points, code, root, measure=first)
    assert ds.failure.values.tolist() == ["", "not finished", "not started", ""]
    with pytest.raises(RuntimeError, match="another program"):
        quiet(points, code, measure=first, folder=root)
    (folders[1] / "log").unlink()
    ds = quiet(points, code, measure=first, folder=root)
    assert ds["first"].values.tolist() == [1.0, 2.0, 3.0, 1.0]
    assert [run["height"] for run in decay.ran] == [2.0, 3.0]


def test_a_scan_without_files_is_refused_before_one_is_written(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0, 9.0]})
    with pytest.raises(ValueError, match="no input file"):
        prepare_scan(points, decay.code(), tmp_path / "scan")
    with pytest.raises(ValueError, match="height=9.0: no file form"):
        prepare_scan(points, with_input(decay), tmp_path / "scan")
    assert not list((tmp_path / "scan").glob("*"))
    (taken,) = prepare_scan(
        ScanPoints.product({"height": [2.0]}), with_input(decay), tmp_path / "scan"
    )
    (taken / "point.json").write_text("{}")
    points = ScanPoints.product({"height": [1.0, 2.0]})
    with pytest.raises(FileExistsError):
        prepare_scan(points, with_input(decay), tmp_path / "scan")
    assert list((tmp_path / "scan").iterdir()) == [taken]


#: sbatch that runs the tasks of the array at once, and sacct that tells how they ended
SBATCH = """#!/bin/bash
tasks=$(sed -n 's/^#SBATCH --array=\\([0-9,-]*\\).*/\\1/p' "$1" | tr ',' ' ')
for range in $tasks; do for task in $(seq ${range%-*} ${range#*-}); do
  SLURM_ARRAY_JOB_ID=7 SLURM_ARRAY_TASK_ID=$task bash "$1" \\
    && state=COMPLETED || state=FAILED
  echo "7_$task|$state" >> "$SLURM_LOG"
done; done
echo "Submitted batch job 7"
"""
COMMAND = """\
import json, os
settings = json.load(open("in.json"))
if settings["height"] == 3.0 and not os.path.exists("tried"):
    open("tried", "w").close()
    raise SystemExit("broken node")
json.dump(settings, open("out.json", "w"))
"""


@pytest.mark.skipif(os.name != "posix", reason="needs bash")
def test_a_job_array_runs_a_scan_and_again_what_failed(decay, tmp_path, monkeypatch):
    slurm = pytest.importorskip("slurm_script_generator")
    if not hasattr(slurm, "RunSet"):
        pytest.skip("the release of slurm-script-generator has no RunSet yet")
    log, programs = tmp_path / "log", tmp_path / "bin"
    programs.mkdir()
    for name, text in (
        ("sbatch", SBATCH),
        ("sacct", '#!/bin/bash\ncat "$SLURM_LOG"\n'),
        ("squeue", "#!/bin/bash\n"),
    ):
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SLURM_LOG", str(log))
    (tmp_path / "command.py").write_text(COMMAND)

    code = with_input(decay)
    points = ScanPoints.product({"height": [1.0, 3.0], "rate": [0.5, 1.0]})
    script = slurm.SlurmScript(
        nodes=1, custom_commands=[f"{sys.executable} {tmp_path / 'command.py'}"]
    )

    def submit():
        folders = prepare_scan(points, code, tmp_path / "scan")
        runs = slurm.RunSet(folders, script, is_finished=code.is_finished)
        return runs.submit()

    (tmp_path / "scan").mkdir()
    done = prepare_scan(
        ScanPoints.product({"height": [3.0], "rate": [1.0]}), code, tmp_path / "scan"
    )
    (done[0] / "tried").touch()  # so that only one of the four fails
    assert submit() == 7
    assert len(log.read_text().splitlines()) == 4
    ds = collect_scan(points, code, tmp_path / "scan", measure=first)
    assert ds.failure.values.tolist() == [["", ""], ["not finished", ""]]
    np.testing.assert_allclose(ds["first"], [[1.0, 1.0], [np.nan, 3.0]])
    assert submit() == 7
    assert len(log.read_text().splitlines()) == 5
    ds = collect_scan(points, code, tmp_path / "scan", measure=first)
    assert (ds.failure == "").all()
    assert submit() is None
    assert not decay.ran


def test_a_failed_run_is_nan_and_runs_again(decay, tmp_path):
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0]})
    decay.trouble = {2: FloatingPointError("the field is nan")}
    ds = quiet(
        points, decay.code(), measure=first, products=["signal"], folder=tmp_path
    )
    np.testing.assert_allclose(ds["first"], [1.0, np.nan, 3.0])
    assert ds.signal.isnull().any("t").values.tolist() == [False, True, False]
    text = "FloatingPointError: the field is nan"
    assert ds.failure.values.tolist() == ["", text, ""]
    ds = collect_scan(points, decay.code(), tmp_path, measure=first)
    assert ds.failure[1] == text
    ds = quiet(points, decay.code(), measure=first, folder=tmp_path)
    np.testing.assert_allclose(ds["first"], [1.0, 2.0, 3.0])
    assert len(decay.ran) == 4


def test_no_result_at_all_is_an_error(decay):
    points = ScanPoints.product({"height": [1.0, 2.0]})
    decay.trouble = {1: ValueError("first cause"), 2: ValueError("second")}
    with pytest.raises(RuntimeError, match="(?s)none of the 2 points.*first cause"):
        quiet(points, decay.code(), measure=first)


def test_what_measure_gives(decay):
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0]})

    def picky(out):
        top = float(first(out))
        if top == 2.0:
            raise ValueError("no growth")
        return {"top": top} if top == 1.0 else {"top": np.nan, "extra": 1 + 2j}

    ds = quiet(points, decay.code(), measure=picky)
    np.testing.assert_array_equal(ds.top, [1.0, np.nan, np.nan])
    np.testing.assert_array_equal(ds.extra, [np.nan, np.nan, 1 + 2j])
    assert ds.failure.values.tolist() == ["", "ValueError: no growth", ""]
    assert "value" in quiet(points, decay.code(), measure=lambda out: 1)


def test_a_mistake_in_measure_stops_the_scan(decay):
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0]})
    for measure, error in (
        (lambda out: out.evaluate("signal"), TypeError),
        (lambda out: out.nothing, AttributeError),
        (lambda out: out.evaluate("nothing"), KeyError),
        (lambda out: {"failure": 1.0}, ValueError),
    ):
        decay.ran.clear()
        with pytest.raises(error) as raised:
            quiet(points, decay.code(), measure=measure)
        if error is not ValueError and sys.version_info >= (3, 11):
            assert raised.value.__notes__ == ["in the results of height=1.0"]
        assert len(decay.ran) == 1


def test_every_point_is_checked_before_the_first_run(decay):
    def check(setup):
        if setup["height"] > 1:
            raise NotImplementedError("too high")

    points = ScanPoints.product({"height": [1.0, 2.0]})
    with pytest.raises(ValueError, match="plasma-data cannot run height=2.0: too high"):
        quiet(points, decay.code(check=check), measure=first)
    assert not decay.ran


def test_points_that_do_not_fill_the_dimensions(decay):
    with pytest.raises(ValueError, match="'height' has no values"):
        ScanPoints.product({"height": []})
    with pytest.raises(ValueError, match="has 2 points, got 1"):
        quiet(ScanPoints(({"a": 1},), {"a": 2}, {}), decay.code(), measure=first)
    names = ScanPoints.product({"model": ["a", len], "on": [True, False]})
    assert names.coords["model"][1].tolist() == ["a", "len"]
    assert len(names) == 4


def first_two(out):
    return out.evaluate("signal", t=slice(2))


# products ---------------------------------------------------------------------------------


def test_products_with_the_same_times_keep_them(decay):
    points = ScanPoints.product({"height": [1.0, 2.0]})
    ds = quiet(
        points,
        decay.code(),
        products={
            "end": lambda out: out.evaluate("profile", t=-1),
            "signal": first_two,
        },
    )
    assert ds.end.dims == ("height", "x")
    assert "t" not in ds.end.coords  # the runs may end at other times
    assert ds.signal.dims == ("height", "t")
    assert ds.signal.attrs == {"units": "V"}
    np.testing.assert_allclose(ds.end.sel(height=2.0), 2.0)
    assert "signal" in quiet(points, decay.code(), products="signal")


def test_a_product_by_the_name_of_the_shared_format(decay, monkeypatch):
    monkeypatch.setattr(DecayOutput, "format_names", {"profile": "potential"})
    points = ScanPoints.product({"height": [1.0, 2.0]})
    ds = quiet(points, decay.code(), products=["profile", "potential"])
    np.testing.assert_array_equal(ds.potential, ds.profile)
    with pytest.raises(KeyError, match="nothing.*potential.*profile"):
        quiet(points, decay.code(), products=["nothing"])


def test_products_with_other_times_are_not_interpolated(decay):
    points = ScanPoints.product({"steps": [2, 4]})
    ds = quiet(points, decay.code(), products=["signal"])
    assert ds.signal.dims == ("steps", "record")
    np.testing.assert_array_equal(ds.t[0], [0.0, 0.5, np.nan, np.nan])
    np.testing.assert_array_equal(ds.t[1], [0.0, 0.5, 1.0, 1.5])
    np.testing.assert_array_equal(ds.signal.isnull(), ds.t.isnull())


def test_products_on_other_grids_keep_them(decay):
    points = ScanPoints.product({"height": [1.0, 2.0], "cells": [2, 4]})
    ds = quiet(points, decay.code(), products=["profile"])
    assert ds.profile.dims == ("height", "cells", "t", "x_index")
    np.testing.assert_array_equal(
        ds.x.sel(height=2.0, cells=2), [0, 0.5, np.nan, np.nan]
    )
    assert ds.profile.sel(cells=2).notnull().sum() == 2 * 3 * 2


def profile(out):
    return out.evaluate("profile")


def test_products_recorded_at_other_times_in_one_run(decay):
    points = ScanPoints.product({"height": [1.0, 2.0]})
    ds = quiet(points, decay.code(), products={"signal": first_two, "profile": profile})
    assert ds.signal.dims == ("height", "t")
    assert ds.profile.dims == ("height", "profile_t", "x")
    assert ds.profile_t.size == 3
    assert not ds.profile.isnull().any() and not ds.signal.isnull().any()


def test_products_that_are_not_alike_are_refused(decay):
    def sometimes(out):
        found = out.evaluate("profile")
        return found if found.max() == 1.0 else found.mean("x")

    points = ScanPoints.product({"height": [1.0, 2.0], "rate": [1.0]})
    with pytest.raises(
        ValueError, match=r"the dimensions .* in height \(1.0 and 2.0\)"
    ):
        quiet(points, decay.code(), products={"p": sometimes})
    a = xr.DataArray([1.0, 2.0], dims="species", coords={"species": ["e", "i"]})
    b = a.assign_coords(species=["e", "n"])
    assert "other names along 'species'" in scan._unlike(a, b)
    with pytest.raises(ValueError, match=r"\['x'\] are dimensions of the product"):
        quiet(ScanPoints(({},), {"x": 1}, {}), decay.code(), products=["profile"])


def test_a_product_with_the_name_of_a_parameter_is_refused_before_a_run(decay):
    points = ScanPoints.product({"signal": [1.0, 2.0]})
    for products in (["signal"], {"signal": first}, "failure"):
        with pytest.raises(ValueError, match="has the name of a scanned parameter"):
            quiet(points, decay.code(), products=products)
    assert not decay.ran


def test_a_zip_is_told_apart_by_its_dimension(decay, tmp_path):
    pairs = ScanPoints(
        ({"height": 1.0, "rate": 2.0}, {"height": 3.0, "rate": 4.0}),
        {"height": 2},
        {"height": ("height", [1.0, 3.0]), "rate": ("height", [2.0, 4.0])},
    )
    lines = []
    run_scan(pairs, decay.code(), measure=first, folder=tmp_path, progress=lines.append)
    assert [line.split(": ")[0] for line in lines] == [
        "1 of 2 (height=1.0)",
        "2 of 2 (height=3.0)",
    ]
    folders = sorted(tmp_path.iterdir())
    assert [f.name.rsplit("_", 1)[0] for f in folders] == ["height=1.0", "height=3.0"]
    record = json.loads((folders[0] / "point.json").read_text())
    assert record["parameters"] == {"height": "1.0", "rate": "2.0"}


def wait_until(condition):
    pause = threading.Event()
    for _ in range(1000):
        if condition():
            return
        pause.wait(0.01)
    raise TimeoutError


# ranks ------------------------------------------------------------------------------------


class ThreadComm:
    """A communicator of threads, with what the scan uses."""

    def __init__(self, size: int) -> None:
        self.size, self.here = size, threading.local()
        self.barrier = threading.Barrier(size)
        self.arrived, self.lock = 0, threading.Lock()
        self.slots, self.aborted = [None] * size, []

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return self.here.rank

    def allgather(self, value):
        self.slots[self.here.rank] = value
        self.barrier.wait(10)
        values = list(self.slots)
        self.barrier.wait(10)
        return values

    def bcast(self, value, root=0):
        return self.allgather(value)[root]

    def Ibarrier(self):
        with self.lock:
            round_ = self.arrived // self.size
            self.arrived += 1

        class Request:
            def Test(_):
                return self.arrived >= (round_ + 1) * self.size

            def Wait(_):
                self.barrier.wait(10)

        # both ways to wait end once every rank has arrived
        request = Request()
        request.Wait = lambda: wait_until(request.Test)
        return request

    def Abort(self, code):
        self.aborted.append(code)

    def run(self, function):
        results = [None] * self.size

        def work(rank):
            self.here.rank = rank
            try:
                results[rank] = function(rank)
            except Exception as error:  # noqa: BLE001 -- compared in the test
                results[rank] = error

        threads = [threading.Thread(target=work, args=(r,)) for r in range(self.size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        assert not any(thread.is_alive() for thread in threads)
        return results


@pytest.mark.parametrize("failing", [(), (0,), (1,), (0, 1)])
def test_every_rank_gets_the_same_dataset(tmp_path, failing):
    comm = ThreadComm(2)
    points = ScanPoints.product({"height": [1.0, 2.0, 3.0]})
    lines = []

    def work(rank):
        decay = Decay()

        def run(setup, folder):
            if setup["height"] == 2.0 and rank in failing:
                raise ValueError("broken")
            # only the output of rank 0 can be read, and only it writes
            return decay.run(setup, folder) if rank == 0 else None

        code = decay.code(run=run)
        return run_scan(
            points,
            code,
            measure=first,
            products=["signal"],
            folder=tmp_path,
            comm=comm,
            progress=lines.append,
        )

    one, two = comm.run(work)
    assert isinstance(one, xr.Dataset), one
    xr.testing.assert_identical(one, two)
    expected = [1.0, np.nan if failing else 2.0, 3.0]
    np.testing.assert_allclose(one["first"], expected)
    assert len(lines) == 3
    assert not comm.aborted


def test_an_error_of_rank_0_is_raised_on_every_rank(decay):
    comm = ThreadComm(2)
    points = ScanPoints.product({"height": [1.0]})
    results = comm.run(
        lambda rank: quiet(
            points, Decay().code(), measure=lambda o: o.nothing, comm=comm
        )
    )
    assert [type(result) for result in results] == [AttributeError, AttributeError]


def test_a_rank_that_fails_alone_ends_the_others(monkeypatch, capsys):
    monkeypatch.setattr(scan, "_PATIENCE", 0.05)
    comm = ThreadComm(2)
    comm.here.rank = 1
    scan._meet(comm, "ValueError: broken")  # the other rank never comes
    assert comm.aborted == [1]
    assert "failed on rank 1 alone:\nValueError: broken" in capsys.readouterr().err


def test_workers_are_for_one_rank(decay):
    points = ScanPoints.product({"height": [1.0]})
    with pytest.raises(ValueError, match="2 workers.*2 MPI ranks"):
        quiet(points, decay.code(), measure=first, comm=ThreadComm(2), workers=2)
    with pytest.raises(ValueError, match="at least one worker"):
        quiet(points, decay.code(), measure=first, workers=0)
