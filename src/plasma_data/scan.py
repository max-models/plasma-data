"""Parameter scans: a run for each point, collected as one ``xarray.Dataset``.

:func:`run_scan` makes a run for each point of a scan and returns what `measure` found in it, with
the scanned parameters as the dimensions. A code whose output is a
:class:`~plasma_data.run_output.RunOutput` describes itself once with a :class:`ScanCode`::

    points = ScanPoints.product({"drive": [1.0, 2.0, 4.0], "seed": [1, 2]})
    ds = run_scan(points, code, measure=growth_rate, folder="runs/drive")
    ds.growth_rate  # over (drive, seed)

The scan can also be a ``plasma_params.Scan``, or any sequence of setups with its ``points``,
``sizes`` and ``coords``.

**Folders.** With a ``folder`` each point has a folder of its own in it, with the output of the
code and ``point.json``: the setup, the scanned values, the versions of the code and the error of
a run that failed. A point is run again unless its folder has a finished run of the same setup, so
a scan that was stopped goes on where it was, and a change of the base case runs all of it again.
:func:`collect_scan` reads the folders without a run, and :func:`prepare_scan` writes them
for runs made elsewhere, such as in a SLURM job array.

**Workers.** The runs are made one after the other, or with ``workers`` several at a time in
processes of their own, which share the threads of one run.

**Failures.** A run that fails gives NaN and its error in the variable ``failure``, and the scan goes
on. When every run fails the scan raises.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import socket
import sys
import time
import traceback
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from plasma_data._lazy import lazy_module
from plasma_data._workers import Died, Workers
from plasma_data.catalog import code_versions
from plasma_data.run_output import RunOutput

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["ScanCode", "ScanPoints", "collect_scan", "prepare_scan", "run_scan"]

logger = logging.getLogger(__name__)

#: the file that describes a point in its folder
POINT = "point.json"
#: the variable with the errors of the runs
FAILURE = "failure"
#: what a mistake in ``measure`` raises: it would come back at every point
_MISTAKES = (AttributeError, ImportError, KeyError, NameError, TypeError)
#: how long a rank that failed waits for the others before it ends all of them [s]
_PATIENCE = 60.0


class ScanLike(Protocol):
    """What a scan has: a sequence of setups, and the shape of a result over them."""

    @property
    def points(self) -> Sequence[Mapping[str, Any]]:
        """The scanned values of each setup, by the names of the parameters."""
        ...

    @property
    def sizes(self) -> Mapping[str, int]:
        """The dimensions and their lengths; the last one varies fastest."""
        ...

    @property
    def coords(self) -> Mapping[str, Any]:
        """The coordinates, as ``xarray.Dataset(coords=...)`` takes them."""
        ...

    def __iter__(self) -> Iterator[Any]:
        """Iterate over the setups."""
        ...


def _text(value: Any) -> str:
    """Return a value as a short text."""
    name = getattr(value, "__name__", None)
    return str(value) if name is None else str(name)


@dataclass(frozen=True)
class ScanPoints:
    """A scan over the arguments of a function: the setups are the points themselves."""

    points: tuple[dict[str, Any], ...]
    sizes: dict[str, int]
    coords: dict[str, Any]

    @classmethod
    def product(cls, values: Mapping[str, Iterable[Any]]) -> ScanPoints:
        """Return every combination of the values; the last parameter varies fastest.

        Parameters
        ----------
        values : mapping of str to iterable
            The values of each parameter.

        Returns
        -------
        ScanPoints
            The scan. Values that are not all numbers have texts as their coordinate.

        Raises
        ------
        ValueError
            If a parameter has no values.
        """
        lists = {name: list(each) for name, each in values.items()}
        for name, each in lists.items():
            if not each:
                raise ValueError(f"the scanned parameter {name!r} has no values")
        points = tuple(
            dict(zip(lists, pick, strict=True))
            for pick in itertools.product(*lists.values())
        )
        coords = {}
        for name, each in lists.items():
            numbers = all(
                np.ndim(v) == 0 and np.asarray(v).dtype.kind in "iuf" for v in each
            )
            coords[name] = (
                name,
                np.array(each if numbers else [_text(v) for v in each]),
            )
        return cls(points, {name: len(each) for name, each in lists.items()}, coords)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over the points."""
        return iter(self.points)

    def __len__(self) -> int:
        """Return the number of points."""
        return len(self.points)


@dataclass(frozen=True)
class ScanCode:
    """How :func:`run_scan` works with a code.

    Parameters
    ----------
    name : str
        The name of the code's distribution, e.g. ``"picnic"``.
    run : callable
        ``run(setup, folder)`` makes the whole run of a setup and returns its `RunOutput`. The
        folder is empty but for ``point.json``, or ``None`` for a run in memory. With MPI every
        rank calls it; the output of rank 0 is read.
    open : callable
        ``open(setup, folder)`` returns the `RunOutput` of a finished run of a setup.
    is_finished : callable
        ``is_finished(folder)`` tells whether the run in a folder came to its end.
    describe : callable
        ``describe(setup)`` returns all that determines the run, as a mapping for JSON. Leave out
        where the output goes. Runs with the same description are the same run.
    check : callable, optional
        ``check(setup)`` raises for a setup that the code cannot run. All points are checked
        before the first run. Default: no check.
    write : callable, optional
        ``write(setup, folder)`` writes the input file with which the code's own command makes
        the run in this folder, for :func:`prepare_scan`. Default: the code has none.
    """

    name: str
    run: Callable[[Any, Path | None], RunOutput]
    open: Callable[[Any, Path], RunOutput]
    is_finished: Callable[[Path], bool]
    describe: Callable[[Any], Mapping[str, Any]]
    check: Callable[[Any], object] | None = None
    write: Callable[[Any, Path], object] | None = None


def _shown(point: Mapping[str, Any], sizes: Mapping[str, int]) -> dict[str, Any]:
    """Return the values that tell a point from the others: one for each dimension."""
    return {name: point[name] for name in point if name in sizes} or dict(point)


def _describe_point(point: Mapping[str, Any]) -> str:
    """Return the scanned values of a point for a message."""
    text = ", ".join(f"{name}={_text(value)}" for name, value in point.items())
    return text or "the only point"


# The ranks ------------------------------------------------------------------------------#


def _size(comm: Any) -> int:
    return 1 if comm is None else comm.Get_size()


def _is_root(comm: Any) -> bool:
    return comm is None or comm.Get_rank() == 0


def _meet(comm: Any, error: str | None) -> None:
    """Wait for the other ranks; a rank that failed alone ends all of them.

    The others may be waiting for it inside the run, where nothing else would wake them.
    """
    request = comm.Ibarrier()
    if error is None:
        request.Wait()
        return
    end = time.monotonic() + _PATIENCE
    while not request.Test():
        if time.monotonic() > end:
            print(
                f"a run of the scan failed on rank {comm.Get_rank()} alone:\n{error}",
                file=sys.stderr,
                flush=True,
            )
            comm.Abort(1)
            return
        time.sleep(0.02)


@dataclass(frozen=True)
class _Failure:
    """An error as text: an exception would keep the memory of its run."""

    error: str
    trace: str

    @classmethod
    def of(cls, error: Exception) -> _Failure:
        return cls(
            f"{type(error).__name__}: {error}",
            "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        )


def _on_every_rank(action: Callable[[], Any], comm: Any) -> tuple[Any, _Failure | None]:
    """Return what an action gives on this rank, or the first failure of any rank."""
    result, failure = None, None
    try:
        result = action()
    except Exception as error:  # noqa: BLE001 -- every failure of a run is recorded
        failure = _Failure.of(error)
    if _size(comm) > 1:
        _meet(comm, None if failure is None else failure.trace)
        failure = next((each for each in comm.allgather(failure) if each), None)
    return (None, failure) if failure else (result, None)


def _on_root(action: Callable[[], Any], comm: Any) -> Any:
    """Return on every rank what an action returns on rank 0, or raise its error there."""
    result, problem = None, None
    if _is_root(comm):
        try:
            result = action()
        except Exception as error:
            if _size(comm) == 1:
                raise
            problem = error
    if _size(comm) > 1:
        result, problem = comm.bcast((result, problem), root=0)
    if problem is not None:
        raise problem
    return result


def _product(out: RunOutput, name: str) -> xr.DataArray:
    """Return a product by the code's name or by the one of the shared format."""
    own = list(out.keys())
    if name in own:
        return out.evaluate(name)
    shared = out.dataset(samples=False)
    if name in shared:
        return shared[name]
    names = sorted({*own, *map(str, shared.data_vars)})
    raise KeyError(f"no product {name!r}; the run has {names}")


# The folders ----------------------------------------------------------------------------#


def _plain(value: Any) -> Any:
    """Return a NumPy value or a path for JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{value!r} cannot be written to a file")


def _is_alive(pid: Any) -> bool:
    """Return whether a process of this machine exists."""
    try:
        os.kill(int(pid), 0)
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False
    return True


def _names(folder: Path) -> list[str]:
    """Return the names of what is in the folder of a point besides ``point.json``."""
    return sorted(path.name for path in folder.iterdir() if path.name != POINT)


class _PointFolder:
    """The folder of one point. Only rank 0 uses its methods."""

    def _label(self) -> str:
        """Return the scanned values as the start of the folder's name."""
        parts = [
            f"{name.rsplit('.', 1)[-1]}={_text(value).replace(' ', '')}"
            for name, value in self._shown.items()
        ]
        text = re.sub(r"[^\w.=+-]+", "-", "_".join(parts), flags=re.ASCII)[:60]
        return f"{text}_" if text else ""

    def __init__(
        self,
        root: Path,
        code: ScanCode,
        setup: Any,
        point: Mapping[str, Any],
        shown: Mapping[str, Any],
        versions: Mapping[str, Any],
    ) -> None:
        try:
            self._setup = json.dumps(
                {"code": code.name, "setup": code.describe(setup)},
                default=_plain,
                sort_keys=True,
            )
        except TypeError as error:
            raise TypeError(
                f"{_describe_point(shown)}: {error}, so the scan cannot be kept in a folder"
            ) from error
        self._code, self._point, self._versions = code, point, versions
        self._shown = shown
        self.digest = hashlib.sha256(self._setup.encode()).hexdigest()[:12]
        found = sorted(p for p in root.glob(f"*{self.digest}") if p.is_dir())
        self.path = found[0] if found else root / f"{self._label()}{self.digest}"

    def _read(self) -> dict[str, Any] | None:
        """Return ``point.json``, or ``None`` for a folder that is new or empty."""
        if not self.path.exists() or not any(self.path.iterdir()):
            return None
        try:
            record = json.loads((self.path / POINT).read_text())
            stored = json.dumps(
                {"code": record["code"], "setup": record["setup"]}, sort_keys=True
            )
        except (OSError, ValueError, KeyError, TypeError):
            stored = record = None
        if record is None or stored != self._setup:
            raise FileExistsError(
                f"{self.path} is not the folder of the point {_describe_point(self._shown)}: "
                "remove it or give the scan another folder"
            )
        return record

    def _write(self, folder: Path, **state: Any) -> None:
        """Write ``point.json``; the old one is there until the new one is complete."""
        record = json.loads(self._setup) | {
            "parameters": {name: _text(value) for name, value in self._point.items()},
            "versions": self._versions,
            **state,
        }
        part = folder / f"{POINT}.part"
        part.write_text(json.dumps(record, indent=1))
        part.replace(folder / POINT)

    def status(self) -> str:
        """Return ``finished``, ``old`` (finished by another version), ``new`` or the state."""
        record = self._read()
        if record is None:
            return "new"
        if self._code.is_finished(self.path):
            same = record.get("versions") == json.loads(json.dumps(self._versions))
            return "finished" if same else "old"
        if record.get("prepared") == _names(self.path):
            return "not started"
        return str(record.get("error") or "not finished")

    def _draft(self) -> Path:
        return self.path.with_name(f".{self.path.name}.part")

    def draft(self, setup: Any) -> bool:
        """Write the input file of the run aside; False for a point that has a folder."""
        if self._read() is not None:
            return False
        assert self._code.write is not None
        self.drop()
        draft = self._draft()
        draft.mkdir(parents=True)
        self._code.write(setup, draft)
        self._write(draft, prepared=_names(draft))
        return True

    def drop(self) -> None:
        """Remove a draft."""
        shutil.rmtree(self._draft(), ignore_errors=True)

    def publish(self) -> None:
        """Give a draft its name."""
        self._draft().replace(self.path)

    def begin(self) -> None:
        """Make the folder for a run, without what an earlier one left in it."""
        record = self._read() or {}
        if "prepared" in record and record["prepared"] != _names(self.path):
            raise RuntimeError(
                f"{self.path} was prepared for another program, which has started there: "
                "collect the scan, or remove the folder to make the run here"
            )
        running = record.get("running") or {}
        pid = running.get("pid")
        if running.get("host") == socket.gethostname() and pid != os.getpid():
            if _is_alive(pid):
                raise RuntimeError(
                    f"{self.path} is in use by the process {pid}: two scans cannot run the "
                    "same point"
                )
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        self._write(
            self.path, running={"host": socket.gethostname(), "pid": os.getpid()}
        )

    def end(self, failure: _Failure | None) -> None:
        """Note that the run is over, and how it failed."""
        self._write(
            self.path,
            **({"error": failure.error, "traceback": failure.trace} if failure else {}),
        )


# The results ----------------------------------------------------------------------------#


def _numbers(measured: Any, measure: Callable[[Any], Any]) -> dict[str, Any]:
    """Return what ``measure`` gave as ``{name: (number, attributes)}``."""
    if not isinstance(measured, Mapping):
        name = getattr(measure, "__name__", "value")
        measured = {name if name.isidentifier() else "value": measured}
    numbers = {}
    for name, value in measured.items():
        array = np.asarray(value)
        if array.ndim or array.dtype.kind not in "biufc":
            raise TypeError(
                f"measure gives numbers, got {type(value).__name__} for {name!r}: return a "
                "number or a mapping from names to numbers, and give arrays as products"
            )
        numbers[str(name)] = (array.item(), dict(getattr(value, "attrs", {})))
    return numbers


def _same_axis(first: xr.DataArray, second: xr.DataArray, dim: Any) -> bool:
    """Return whether two arrays have the same values along a dimension."""
    return first.sizes[dim] == second.sizes[dim] and np.array_equal(
        first[dim].values, second[dim].values
    )


def _agrees(ds: xr.Dataset, array: xr.DataArray, label: str) -> bool:
    """Return whether a dimension or coordinate is new to the dataset or the same in both."""
    if label in ds.coords and label in array.coords:
        return ds[label].equals(array[label])
    if label in ds.sizes and label in array.sizes:
        return ds.sizes[label] == array.sizes[label]
    return True


def _unlike(first: xr.DataArray, second: xr.DataArray) -> str | None:
    """Return why two arrays cannot be stacked, or ``None``."""
    if first.dims != second.dims:
        return f"the dimensions {first.dims} and {second.dims}"
    for dim in first.dims:
        if first[dim].dtype.kind not in "iuf" and not _same_axis(first, second, dim):
            return f"other names along {dim!r}"
    return None


class _Results:
    """What the points gave, joined into a Dataset."""

    def __init__(self, scan: ScanLike) -> None:
        self._points = scan.points
        self._base = xr.Dataset(coords=dict(scan.coords))
        self._sizes = dict(scan.sizes)
        shape = tuple(self._sizes.values())
        self._places = list(np.ndindex(*shape))
        if len(self._places) != len(self._points):
            raise ValueError(
                f"a scan of the sizes {self._sizes} has {len(self._places)} points, got "
                f"{len(self._points)}"
            )
        self._shape = shape
        self._numbers: dict[int, dict[str, Any]] = {}
        self._arrays: dict[int, dict[str, xr.DataArray]] = {}
        self._failures: dict[int, _Failure] = {}

    def check_names(self, names: Iterable[str]) -> None:
        """Raise for a result that has the name of a parameter or of the failures."""
        for name in names:
            if name in {FAILURE, *self._base.coords, *self._sizes}:
                raise ValueError(
                    f"the result {name!r} has the name of a scanned parameter or of the "
                    f"variable {FAILURE!r}: give one of them another name"
                )

    def add(self, number: int, numbers: dict[str, Any], arrays: dict[str, Any]) -> None:
        """Add the results of a point, or raise for a product that does not fit the others."""
        self.check_names([*numbers, *arrays])
        for name in numbers:
            if name in arrays:
                raise ValueError(f"{name!r} is a measured number and a product")
        for first, others in self._arrays.items():
            for name, array in arrays.items():
                problem = _unlike(others[name], array)
                if problem:
                    changed = [
                        f"{key} ({_text(self._points[first][key])} and {_text(value)})"
                        for key, value in self._points[number].items()
                        if _text(self._points[first][key]) != _text(value)
                    ]
                    raise ValueError(
                        f"the product {name!r} has {problem} at two points that differ in "
                        f"{', '.join(changed)}, so it cannot be stacked"
                    )
            break
        for name, array in arrays.items():
            shared = set(array.dims) & set(self._sizes)
            if shared:
                raise ValueError(
                    f"{sorted(shared)} are dimensions of the product {name!r} and of the scan"
                )
        self._numbers[number], self._arrays[number] = numbers, arrays

    def fail(self, number: int, failure: _Failure) -> None:
        """Note the failure of a point."""
        self._failures[number] = failure

    def _filled(self, rest: tuple[int, ...], dtype: Any) -> np.ndarray:
        """Return an array over the scan of NaN."""
        dtype = np.result_type(dtype, np.float32) if dtype.kind != "c" else dtype
        return np.full((*self._shape, *rest), np.nan, dtype=dtype)

    def _stacked(self, name: str) -> xr.DataArray:
        """Return a product over the scan and its own dimensions."""
        arrays = {n: arrays[name] for n, arrays in self._arrays.items()}
        first = next(iter(arrays.values()))
        sizes = [max(a.sizes[dim] for a in arrays.values()) for dim in first.dims]
        dims, scan_dims, coords = [], tuple(self._sizes), {}
        for dim, size in zip(first.dims, sizes, strict=True):
            if all(_same_axis(first, array, dim) for array in arrays.values()):
                dims.append(dim)
                continue
            # each run keeps its own values, over their number
            dims.append("record" if dim == "t" else f"{dim}_index")
            own = self._filled((size,), np.dtype(float))
            for number, array in arrays.items():
                own[self._places[number]][: array.sizes[dim]] = array[dim].values
            coords[dim] = ((*scan_dims, dims[-1]), own, first[dim].attrs)
        coords |= {
            label: values
            for label, values in first.coords.items()
            if values.dims
            and set(values.dims) <= set(dims)
            and all(
                label in a.coords and values.equals(a[label]) for a in arrays.values()
            )
        }
        values = self._filled(
            tuple(sizes), np.result_type(*(a.dtype for a in arrays.values()))
        )
        for number, array in arrays.items():
            part = values[self._places[number]]
            part[tuple(slice(n) for n in array.shape)] = array.values
        return xr.DataArray(
            values, dims=(*scan_dims, *dims), coords=coords, attrs=first.attrs
        )

    def dataset(self) -> xr.Dataset:
        """Return the Dataset over the scan.

        Raises
        ------
        RuntimeError
            If no point has a result.
        """
        if not self._numbers:
            first = self._failures[min(self._failures)]
            raise RuntimeError(
                f"none of the {len(self._points)} points has a result; the first one: "
                f"{first.trace or first.error}"
            )
        # the points can come in any order
        self._numbers = dict(sorted(self._numbers.items()))
        self._arrays = dict(sorted(self._arrays.items()))
        ds = self._base.copy()
        names = dict.fromkeys(name for each in self._numbers.values() for name in each)
        for name in names:
            found = {n: each[name] for n, each in self._numbers.items() if name in each}
            values = self._filled(
                (), np.result_type(float, *(type(v) for v, _ in found.values()))
            )
            for number, (value, _) in found.items():
                values[self._places[number]] = value
            ds[name] = (tuple(self._sizes), values, next(iter(found.values()))[1])
        for name in next(iter(self._arrays.values())):
            stacked = self._stacked(name)
            # an assignment would fill the array up to the labels of the products before it
            others = {
                label: f"{name}_{label}"
                for label in {*stacked.dims, *stacked.coords} - {*self._sizes}
                if not _agrees(ds, stacked, str(label))
            }
            ds[name] = stacked.rename(others)
        errors = np.full(self._shape, "", dtype=object)
        for number, failure in self._failures.items():
            errors[self._places[number]] = failure.error
        ds[FAILURE] = (tuple(self._sizes), errors.astype(str))
        ds[FAILURE].attrs["long_name"] = "why a point has no result"
        return ds


# The scan -------------------------------------------------------------------------------#


Products = Sequence[str] | Mapping[str, Callable[[Any], "xr.DataArray"]]


def _check(
    code: ScanCode, setups: Sequence[Any], points: Sequence[Mapping[str, Any]]
) -> None:
    """Raise for the first point that the code cannot run."""
    if code.check is None:
        return
    for setup, point in zip(setups, points, strict=True):
        try:
            code.check(setup)
        except Exception as error:
            raise ValueError(
                f"{code.name} cannot run {_describe_point(point)}: {error}"
            ) from error


def _folders(
    code: ScanCode,
    setups: Sequence[Any],
    points: Sequence[Mapping[str, Any]],
    shown: Sequence[Mapping[str, Any]],
    root: Path,
    versions: Mapping[str, Any],
) -> list[_PointFolder]:
    """Return the folder of each point; points with the same setup have the same one."""
    places = [
        _PointFolder(root, code, setup, point, label, versions)
        for setup, point, label in zip(setups, points, shown, strict=True)
    ]
    paths: dict[str, Path] = {}
    for place in places:
        place.path = paths.setdefault(place.digest, place.path)
    return places


@dataclass(frozen=True)
class _Reader:
    """What to keep of an output."""

    measure: Callable[[Any], Any] | None
    products: Products

    def __call__(self, out: Any, point: Mapping[str, Any]) -> tuple[Any, ...]:
        """Return the results of an output, or its failure; a mistake is raised."""
        try:
            numbers = (
                {}
                if self.measure is None
                else _numbers(self.measure(out), self.measure)
            )
            getters = (
                self.products.items()
                if isinstance(self.products, Mapping)
                else [(n, lambda o, n=n: _product(o, n)) for n in self.products]
            )
            # a copy, so that the output can be dropped
            arrays = {name: get(out).copy(deep=True) for name, get in getters}
        except _MISTAKES as error:
            if sys.version_info >= (3, 11):
                error.add_note(f"in the results of {_describe_point(point)}")
            raise
        except Exception as error:  # noqa: BLE001 -- recorded as the failure of the point
            return None, None, _Failure.of(error)
        return numbers, arrays, None


@dataclass(frozen=True)
class _Job:
    """The work on one point in a process of its own."""

    code: ScanCode
    reader: _Reader

    def __call__(
        self, task: tuple[Any, Path | None, Mapping[str, Any], bool]
    ) -> tuple[float, _Failure | None, tuple[Any, ...]]:
        """Return the seconds of a run, its failure and its results."""
        setup, path, point, kept = task
        started = time.monotonic()
        code = self.code

        def output() -> RunOutput:
            if kept:
                assert path is not None
                return code.open(setup, path)
            return code.run(setup, path)

        out, failure = _on_every_rank(output, None)
        seconds = time.monotonic() - started
        try:
            results = (None, None, None) if failure else self.reader(out, point)
        finally:
            out = None
            gc.collect()
        return seconds, failure, results


class _Scan:
    """The points of a scan, and the work on them."""

    def __init__(
        self,
        scan: ScanLike,
        code: ScanCode,
        *,
        measure: Callable[[Any], Any] | None,
        products: Products,
        folder: str | Path | None,
        progress: Callable[[str], None] | None,
        runs: bool,
    ) -> None:
        if isinstance(products, str):
            products = [products]
        if measure is None and not products:
            raise ValueError(
                "a scan needs a measure or products, else its runs are for nothing"
            )
        self._code, self._runs, self._progress = code, runs, progress
        self._setups, points = list(scan), scan.points
        self._shown = [_shown(point, scan.sizes) for point in points]
        self._results = _Results(scan)
        self._results.check_names(products)
        self._read = _Reader(measure, products)
        if runs:
            _check(code, self._setups, self._shown)
        self._versions = code_versions([code.name])
        self._folder = folder
        self._places: list[_PointFolder] | None = None
        if folder is not None:
            self._places = _folders(
                code, self._setups, points, self._shown, Path(folder), self._versions
            )
        self._old = 0

    def _place(self, number: int) -> _PointFolder | None:
        return None if self._places is None else self._places[number]

    def _say(self, number: int, text: str) -> None:
        point = _describe_point(self._shown[number])
        line = f"{number + 1} of {len(self._shown)} ({point}): {text}"
        logger.info(line)
        if self._progress is not None:
            self._progress(line)

    def _keep(self, number: int, results: tuple[Any, ...], text: str) -> None:
        """Keep the results of a point, or its failure."""
        numbers, arrays, failure = results
        if failure is None:
            self._results.add(number, numbers, arrays)
        else:
            self._results.fail(number, failure)
        self._say(number, text if failure is None else failure.error)

    def one_by_one(self, comm: Any) -> None:
        """Run or read one point after the other, on every rank of a communicator."""
        code = self._code
        if not _is_root(comm):
            self._progress = None
        for number, setup in enumerate(self._setups):
            place = self._place(number)
            started = time.monotonic()
            status = "new" if place is None else _on_root(place.status, comm)
            kept = status in ("finished", "old")
            self._old += status == "old"
            out, failure = None, None
            path = None if place is None else place.path
            if kept:
                assert path is not None
                out, failure = _on_every_rank(
                    lambda setup=setup, path=path: (
                        code.open(setup, path) if _is_root(comm) else None
                    ),
                    comm,
                )
            elif not self._runs:
                failure = _Failure("not started" if status == "new" else status, "")
            else:
                if place is not None:
                    _on_root(place.begin, comm)
                out, failure = _on_every_rank(
                    lambda setup=setup, path=path: code.run(setup, path), comm
                )
                if place is not None:
                    _on_root(lambda place=place, f=failure: place.end(f), comm)
            results = (None, None, failure)
            if failure is None:
                results = _on_root(
                    lambda out=out, n=number: self._read(out, self._shown[n]), comm
                )
            self._keep(
                number,
                results,
                "kept" if kept else f"{time.monotonic() - started:.3g} s",
            )
            out = None
            gc.collect()  # a simulation and its output often refer to each other

    def at_once(self, workers: int) -> None:
        """Run or read several points at a time, each in a process of its own.

        The folders are looked after here, so that they belong to this process.
        """
        waiting = list(range(len(self._setups)))
        used: dict[int, Path | None] = {}
        kept: dict[int, bool] = {}

        def next_point() -> int | None:
            """Return a point whose folder no worker uses: two equal points have the same."""
            for number in waiting:
                place = self._place(number)
                if place is None or place.path not in used.values():
                    return number
            return None

        with Workers(workers, _Job(self._code, self._read)) as pool:
            while waiting or pool.is_working:
                while pool.has_room and (number := next_point()) is not None:
                    waiting.remove(number)
                    place = self._place(number)
                    status = "new" if place is None else place.status()
                    kept[number] = status in ("finished", "old")
                    self._old += status == "old"
                    if place is not None and not kept[number]:
                        place.begin()
                    used[number] = None if place is None else place.path
                    pool.submit(
                        number,
                        (
                            self._setups[number],
                            used[number],
                            self._shown[number],
                            kept[number],
                        ),
                    )
                for number, success, result in pool.done():
                    if success:
                        seconds, failure, results = result
                    elif isinstance(result, Died):
                        seconds, failure, results = 0.0, _Failure.of(result), ()
                    else:
                        raise result
                    place = self._place(number)
                    if place is not None and not kept[number]:
                        place.end(failure)
                    del used[number]
                    self._keep(
                        number,
                        (None, None, failure) if failure else results,
                        "kept" if kept[number] else f"{seconds:.3g} s",
                    )

    def dataset(self, warn: bool) -> xr.Dataset:
        """Return the results, with a warning about those of another version."""
        code = self._code.name
        if self._old and warn:
            warnings.warn(
                f"{self._old} of {len(self._shown)} points were run by another version of "
                f"{code}; remove their folders in {self._folder} to run them again",
                stacklevel=3,
            )
        ds = self._results.dataset()
        ds.attrs.update(
            code=code,
            code_version=self._versions[code]["version"],
            git_hash=self._versions[code]["commit"],
        )
        return ds


def run_scan(
    scan: ScanLike,
    code: ScanCode,
    *,
    measure: Callable[[Any], Any] | None = None,
    products: Products = (),
    folder: str | Path | None = None,
    comm: Any = None,
    workers: int = 1,
    progress: Callable[[str], None] | None = print,
) -> xr.Dataset:
    """Run every point of a scan and return the results.

    The output of a point is dropped before the next one starts, so the memory is that of one
    run (or of one for each worker) and of the results.

    Parameters
    ----------
    scan : plasma_params.Scan or ScanPoints
        The setups with the scanned values.
    code : ScanCode
        The code that runs them.
    measure : callable, optional
        ``measure(output)`` returns a number, or a mapping from names to numbers; a 0-dimensional
        ``DataArray`` keeps its attributes. A single number is named as the function. When it
        raises what a mistake raises (`AttributeError`, `ImportError`, `KeyError`, `NameError`,
        `TypeError`), the scan stops; another error is recorded as that of the point.
    products : sequence of str or mapping of str to callable, optional
        Whole arrays to stack over the scan: names of products, the code's own or those of the
        shared format, or functions of the output by the names of their results. Nothing is
        interpolated: where the runs have different times the dimension is ``record`` and ``t``
        has the times of each run, filled with NaN after a shorter one, and a grid that differs
        is treated alike (``x_index``). A product with other times than the one before keeps
        them as ``<name>_t``.
    folder : str or Path, optional
        Where the runs are kept, each in its own folder. A finished run of the same setup is
        read instead of made again. Default: in memory, without a trace.
    comm : MPI communicator, optional
        The ranks of the runs; every rank calls this function and gets the results. Default: one.
    workers : int, optional
        How many points are run at the same time, each in a new process, for many small runs on
        one machine. The workers share the threads that one run would have (``OMP_NUM_THREADS``,
        else all cores), and each needs the memory of a run. What the code, ``measure`` and
        ``products`` use is copied to them: a change they make to a variable stays there. A run
        that ends its process is the failure of its point alone. Not with several ranks.
        Default: 1, one after the other in this process.
    progress : callable, optional
        Called with a line for each point, on rank 0. Default: `print`.

    Returns
    -------
    xarray.Dataset
        The results over the scanned parameters, NaN where a run failed, and ``failure``, the
        reason there.

    Raises
    ------
    ValueError
        If there is nothing to measure, the code cannot run a point, a result has the name of a
        parameter, a product has other dimensions at two points, or there are workers and
        several ranks.
    FileExistsError
        If the folder of a point has something else in it.
    RuntimeError
        If no point has a result, or another process runs the same point.

    Examples
    --------
    >>> from plasma_data.scan import ScanPoints
    >>> points = ScanPoints.product({"drive": [1.0, 2.0], "seed": [1, 2, 3]})
    >>> len(points), points.sizes
    (6, {'drive': 2, 'seed': 3})
    """
    if workers < 1:
        raise ValueError(f"a scan needs at least one worker, got {workers}")
    if workers > 1 and _size(comm) > 1:
        raise ValueError(
            f"{workers} workers are for a scan in one process, this one has {_size(comm)} "
            "MPI ranks: the ranks work on one point together"
        )
    work = _Scan(
        scan,
        code,
        measure=measure,
        products=products,
        folder=folder,
        progress=progress,
        runs=True,
    )
    if workers > 1:
        work.at_once(workers)
    else:
        work.one_by_one(comm)
    return work.dataset(_is_root(comm))


def collect_scan(
    scan: ScanLike,
    code: ScanCode,
    folder: str | Path,
    *,
    measure: Callable[[Any], Any] | None = None,
    products: Products = (),
    comm: Any = None,
) -> xr.Dataset:
    """Return the results of the finished runs of a scan, without a run.

    Parameters
    ----------
    scan, code, folder, measure, products, comm
        As in :func:`run_scan`.

    Returns
    -------
    xarray.Dataset
        As from :func:`run_scan`; ``failure`` tells which points are not started or not finished.

    Raises
    ------
    RuntimeError
        If no point is finished.
    """
    work = _Scan(
        scan,
        code,
        measure=measure,
        products=products,
        folder=folder,
        progress=None,
        runs=False,
    )
    work.one_by_one(comm)
    return work.dataset(_is_root(comm))


def prepare_scan(scan: ScanLike, code: ScanCode, folder: str | Path) -> list[Path]:
    """Write a folder with an input file for every point, for runs outside of this process.

    The code's own command makes the runs, for example as a SLURM job array with ``RunSet`` of
    slurm-script-generator; :func:`collect_scan` reads them. A point that has a folder keeps it
    as it is, so a second call adds only new points.

    Parameters
    ----------
    scan : plasma_params.Scan or ScanPoints
        The setups with the scanned values.
    code : ScanCode
        The code, with ``write``.
    folder : str or Path
        Where the folders go.

    Returns
    -------
    list of Path
        The folders of the points, in the order of the scan.

    Raises
    ------
    ValueError
        If the code cannot run a point or has no input file for it. Nothing is written then.
    FileExistsError
        If the folder of a point has something else in it.
    """
    setups, points = list(scan), [_shown(p, scan.sizes) for p in scan.points]
    if code.write is None:
        raise ValueError(f"{code.name} has no input file for the points of this scan")
    _check(code, setups, points)
    versions = code_versions([code.name])
    places = _folders(code, setups, scan.points, points, Path(folder), versions)
    drafts: dict[Path, _PointFolder] = {}  # two equal points are one run
    try:
        for place, setup, point in zip(places, setups, points, strict=True):
            try:
                if place.draft(setup):
                    drafts[place.path] = place
            except FileExistsError:
                raise
            except Exception as error:
                place.drop()
                raise ValueError(
                    f"no input file for {_describe_point(point)}: {error}"
                ) from error
    except Exception:
        for place in drafts.values():
            place.drop()
        raise
    for place in drafts.values():
        place.publish()
    return list(dict.fromkeys(place.path for place in places))
