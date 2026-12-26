r"""Compression of fields, moments and marker trajectories with a largest error.

A compressed variable differs from the original by at most a given error at every stored
value, so also at every recorded time. :func:`plasma_data.write` compresses with
``compress=`` and :func:`plasma_data.read` gives the dataset back::

    plasma_data.write(ds, "run.nc", compress=1e-3)  # 0.1 % of each variable's range
    plasma_data.write(
        ds,
        "run.nc",
        compress={"density": 1e-3, "sample_x": Tolerance(absolute=1e-6)},
    )
    ds = plasma_data.read("run.nc")

Every species of a variable is compressed on its own: a number is a share of its own range,
so that neither the ions' flux is lost next to the electrons' nor the electrons' stored too
precisely. A mapping gives an error per species, and one it does not name is kept exactly::

    compress={"sample_x": {"electrons": 1e-3, "ions": Tolerance(absolute=1e-6)}}

Three methods, of which ``"auto"`` keeps the smallest result per variable and species:

- ``"sz3"``: the SZ3 compressor as an HDF5 filter, which uses the neighbours in space and
  time. The best for most fields; any HDF5 reader with ``hdf5plugin`` opens it.
- ``"knots"``: every node or marker is a series in time, joined linearly between knots
  chosen so that the line stays within the error (a swing filter: one pass over the
  times). A knot is stored only when the series bends, so slow quantities (ion orbits, ion
  densities) cost hardly more when they are recorded more often.
- ``"prediction"``: every value is rounded to a multiple of twice the error and predicted
  from the ones before by a linear recurrence fitted to the variable. The recurrence
  learns a gyration, so it suits electrons with few steps per gyration.

The integers of the last two are packed with pcodec and stored as a byte variable that only
:func:`decompress` understands. Their encoding and decoding are NumPy operations over all
series at once, and every result is decoded and compared with the original before it is
kept: one that misses the error is not used. A species, or a variable without the dim, that
no method makes smaller, that is constant or that has infinities is stored without loss.

In the file a variable with species is one variable per species, ``flux_x_species_0``, ...

:func:`compress` and :func:`decompress` work on any ``xarray.Dataset``. Needs the
``compression`` extra: ``uv pip install "plasma-data[compression]"``.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from plasma_data._lazy import lazy_module

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["METHODS", "Tolerance", "compress", "decompress", "open_dataset"]

#: The compression methods; ``"auto"`` tries all of them.
METHODS = ("sz3", "knots", "prediction")

#: The attribute of a compressed variable in a file: how to decode it, as JSON.
ATTRIBUTE = "plasma_data_compression"
_VERSION = 2
#: The root attribute of a file written in blocks: the number of complete ones.
BLOCKS = "plasma_data_blocks"
#: The attribute of a variable in a block: its dims, and whether it is a coordinate.
_LAYOUT = "plasma_data_layout"
#: The attributes of a decoded variable that say what was lost.
_LOSS = ("compression_method", "compression_error", "compression_species")

#: The error of one variable, as a user gives it.
_Error: TypeAlias = "float | Tolerance | Mapping[Any, float | Tolerance]"

#: The orders of the recurrences tried by the prediction, and the fixed point of their
#: coefficients (integers, so that every machine decodes the same numbers).
_ORDERS = (4, 8)
_FIXED_BITS = 20
#: The largest quantised value: products with a coefficient or a number of steps fit int64.
_LARGEST = 2**36
#: How the other variables are stored: higher levels take longer for a few per cent.
_EXACT = {"zlib": True, "shuffle": True, "complevel": 1}
#: The spacing of the knots' values, in units of the error.
_KNOT_STEPS = (0.5, 1.0)
#: The largest HDF5 chunk [bytes of the array]: the frames that SZ3 compresses together.
_CHUNK_BYTES = 2**26
#: The most dims longer than 1 of a chunk that SZ3 takes, and of the array: with more, the
#: filter ends the process, or decodes garbage.
_SZ3_DIMS = 4
_SZ3_ARRAY_DIMS = 5
#: Values sampled for the fit of the recurrence.
_FIT_SAMPLES = 50_000


def split_species(variable: xr.DataArray) -> list[xr.DataArray]:
    """Return the parts of a variable that are compressed on their own.

    Parameters
    ----------
    variable : xarray.DataArray
        The variable.

    Returns
    -------
    list of xarray.DataArray
        One per species, without the dim, or the variable itself when it has no such dim.
    """
    if "species" not in variable.dims:
        return [variable]
    count = variable.sizes["species"]
    return [variable.isel(species=i, drop=True) for i in range(count)]


def value_range(part: xr.DataArray) -> tuple[float, float]:
    """Return the smallest and largest value; NaN for no values."""
    values = np.asarray(part.values, dtype=float)
    known = values[~np.isnan(values)]
    return (float(known.min()), float(known.max())) if known.size else (np.nan, np.nan)


@dataclass(frozen=True)
class Tolerance:
    """The largest error of a compressed variable, and the method.

    Parameters
    ----------
    relative : float, optional
        The error as a share of the range (largest minus smallest value), with a
        ``species`` dim of each species' own. A constant one is stored exactly.
    absolute : float, optional
        The error in the units of the variable. Give one of the two.
    method : str
        One of :data:`METHODS`, or ``"auto"`` for the smallest result.
    """

    relative: float | None = None
    absolute: float | None = None
    method: str = "auto"

    def __post_init__(self) -> None:
        """Check the settings."""
        if (self.relative is None) == (self.absolute is None):
            raise ValueError("give one of relative and absolute")
        value = self.absolute if self.relative is None else self.relative
        if value is None or not (value > 0.0 and math.isfinite(value)):
            raise ValueError(f"the error must be positive and finite, got {value}")
        if self.method not in ("auto", *METHODS):
            raise ValueError(f"unknown method {self.method!r}, not in {METHODS}")

    def error(self, smallest: float, largest: float) -> float:
        """Return the largest error for a range; 0 when a relative one has no range."""
        if self.absolute is not None:
            return float(self.absolute)
        with np.errstate(over="ignore", invalid="ignore"):
            span = np.float64(largest) - np.float64(smallest)
        if not 0.0 < span < math.inf:
            return 0.0
        assert self.relative is not None
        return self.relative * float(span)


_NEEDED = 'compressed variables need {}: uv pip install "plasma-data[compression]"'


def _pcodec() -> Any:
    try:
        return import_module("pcodec")
    except ImportError as error:
        raise ImportError(_NEEDED.format("pcodec")) from error


def load_filters() -> Any:
    """Register the HDF5 filters of ``hdf5plugin`` and return it."""
    try:
        import h5netcdf  # noqa: F401  (the engine that shares its HDF5 with the filter)
        import hdf5plugin
    except ImportError as error:
        raise ImportError(_NEEDED.format("hdf5plugin and h5netcdf")) from error
    return hdf5plugin


def check_installed() -> None:
    """Raise an ``ImportError`` that names the extra unless it is installed."""
    _pcodec()
    load_filters()


def _pack(integers: np.ndarray) -> bytes:
    """Pack integers losslessly."""
    pcodec = _pcodec()
    return pcodec.standalone.simple_compress(
        np.ascontiguousarray(integers).ravel(), pcodec.ChunkConfig()
    )


def _unpack(data: np.ndarray) -> np.ndarray:
    return np.asarray(_pcodec().standalone.simple_decompress(data.tobytes()))


# --- knots -----------------------------------------------------------------------------


def _find_knots(
    values: np.ndarray, error: float, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the times' indices and the integer values of the knots, series by series.

    ``values`` is ``(times, series)``. A swing filter: from the last knot, the slopes that
    keep every value since then within ``error`` form an interval that only shrinks; when
    no multiple of ``step`` is left in it, the time before becomes the next knot.
    """
    times, series = values.shape
    start = np.zeros(series, dtype=np.int64)
    level = np.rint(values[0] / step).astype(np.int64)
    low = np.full(series, -np.inf)
    high = np.full(series, np.inf)
    end = level.copy()
    index = [start.copy()]
    owner = [np.arange(series)]
    level_of = [level.copy()]
    for t in range(1, times):
        now = values[t]
        length = t - start
        base = level * step
        new_low = np.maximum(low, (now - error - base) / length)
        new_high = np.minimum(high, (now + error - base) / length)
        first = np.ceil((base + new_low * length) / step)
        last = np.floor((base + new_high * length) / step)
        broken = np.flatnonzero(first > last)
        if broken.size:
            index.append(np.full(broken.size, t - 1))
            owner.append(broken)
            level_of.append(end[broken])
            start[broken] = t - 1
            level[broken] = end[broken]
            base = level[broken] * step
            new_low[broken] = now[broken] - error - base
            new_high[broken] = now[broken] + error - base
            first[broken] = np.ceil((now[broken] - error) / step)
            last[broken] = np.floor((now[broken] + error) / step)
        low, high = new_low, new_high
        end = np.clip(np.rint(now / step), first, last).astype(np.int64)
    if times > 1:
        index.append(np.full(series, times - 1))
        owner.append(np.arange(series))
        level_of.append(end)
    order = np.lexsort((np.concatenate(index), np.concatenate(owner)))
    return np.concatenate(index)[order], np.concatenate(level_of)[order]


def _slope_guess(gaps: np.ndarray, rises: np.ndarray, first: np.ndarray, k: Any) -> Any:
    """Return the rise to knots ``k`` if the slope of the segment before went on (integers)."""
    known = ~first[k] & ~first[k - 1]
    return np.where(known, rises[k - 1] * gaps[k] // np.maximum(gaps[k - 1], 1), 0)


def _encode_knots(values: np.ndarray, error: float) -> tuple[list[bytes], dict] | None:
    if np.abs(values).max() / (error * _KNOT_STEPS[0]) > _LARGEST:
        return None
    best: tuple[list[bytes], dict] | None = None
    for share in _KNOT_STEPS:
        step = share * error
        index, level = _find_knots(values, error, step)
        first = index == 0
        gaps = np.diff(index, prepend=0)
        gaps[first] = 0
        rises = np.diff(level, prepend=0)
        rises[first] = np.diff(level[first], prepend=0)  # from the series before
        bends = rises - _slope_guess(gaps, rises, first, np.arange(len(gaps)))
        plain, bent = _pack(rises), _pack(bends)
        guess = len(bent) < len(plain)
        parts = [_pack(gaps.astype(np.uint32)), bent if guess else plain]
        if best is None or sum(map(len, parts)) < sum(map(len, best[0])):
            best = parts, {"step": step, "guess": guess}
    return best


def _decode_knots(
    parts: list[np.ndarray], how: Mapping[str, Any], times: int, series: int
) -> np.ndarray:
    gaps = _unpack(parts[0]).astype(np.int64)
    rises = _unpack(parts[1]).astype(np.int64)
    first = gaps == 0
    if how["guess"]:
        # the k-th knot of every series at once, since each needs the one before
        starts = np.flatnonzero(first)
        counts = np.diff(starts, append=len(gaps))
        for k in range(2, int(counts.max(initial=0))):
            at = starts[counts > k] + k
            rises[at] += _slope_guess(gaps, rises, first, at)
    level = np.empty_like(rises)
    level[first] = np.cumsum(rises[first])
    total = np.cumsum(np.where(first, 0, rises))
    group = np.cumsum(first) - 1
    level = level[first][group] + total - total[first][group]
    # the values of the segment that ends at a knot; a series' first knot is one value
    count = np.where(first, 1, gaps)
    knot = np.repeat(np.arange(len(gaps)), count)
    place = np.arange(len(knot)) - np.repeat(np.cumsum(count) - count, count) + 1
    left = np.where(first[knot], level[knot], level[knot - 1])
    values = left + (level[knot] - left) * (place / count[knot])
    return (values * how["step"]).reshape(series, times).T


# --- prediction ------------------------------------------------------------------------


def _predicted(recent: list[np.ndarray], coefficients: list[int]) -> np.ndarray:
    """Return the next integers from the ``recent`` ones, latest first (fixed point, exact)."""
    total = np.full(recent[0].shape, 1 << (_FIXED_BITS - 1), dtype=np.int64)
    for value, coefficient in zip(recent, coefficients, strict=True):
        total += coefficient * value
    return total >> _FIXED_BITS


def _encode_prediction(
    values: np.ndarray, error: float
) -> tuple[list[bytes], dict] | None:
    step = 2.0 * error
    if np.abs(values).max() / step > _LARGEST:
        return None
    levels = np.rint(values / step).astype(np.int64)
    first = levels[0]
    levels = levels - first
    times = len(levels)
    best: tuple[list[bytes], dict] | None = None
    for order in _ORDERS:
        if times <= 2 * order:
            break
        lags = [levels[order - 1 - k : times - 1 - k] for k in range(order)]
        target = levels[order:]
        every = max(1, target.size // _FIT_SAMPLES)
        table = np.stack([lag.ravel()[::every] for lag in lags], axis=-1).astype(float)
        fit = np.linalg.lstsq(table, target.ravel()[::every].astype(float), rcond=None)
        coefficients = [int(c) for c in np.rint(fit[0] * 2**_FIXED_BITS)]
        if sum(map(abs, coefficients)) * float(np.abs(levels).max()) > 2.0**62:
            continue
        misses = target - _predicted(lags, coefficients)
        parts = [_pack(first), _pack(levels[:order].T), _pack(misses.T)]
        if best is None or sum(map(len, parts)) < sum(map(len, best[0])):
            best = parts, {"step": step, "coefficients": coefficients}
    return best


def _decode_prediction(
    parts: list[np.ndarray], how: Mapping[str, Any], times: int, series: int
) -> np.ndarray:
    coefficients = how["coefficients"]
    order = len(coefficients)
    levels = np.empty((times, series), dtype=np.int64)
    levels[:order] = _unpack(parts[1]).reshape(series, order).T
    misses = _unpack(parts[2]).reshape(series, times - order).T
    for t in range(order, times):
        recent = [levels[t - 1 - k] for k in range(order)]
        levels[t] = misses[t - order] + _predicted(recent, coefficients)
    return (levels + _unpack(parts[0])) * how["step"]


_CODECS = {
    "knots": (_encode_knots, _decode_knots),
    "prediction": (_encode_prediction, _decode_prediction),
}


# --- variables -------------------------------------------------------------------------


def _close(result: np.ndarray, values: np.ndarray, error: float) -> bool:
    """Whether ``result`` is within ``error`` of ``values``, and NaN where they are."""
    missing = np.isnan(values)
    if not np.array_equal(np.isnan(result), missing):
        return False
    difference = np.abs(result.astype(np.float64) - values.astype(np.float64))
    return bool(np.max(difference, where=~missing, initial=0.0) <= error)


def _filled(values: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """``values`` with every NaN replaced by the last value before it (or the next)."""
    times = np.arange(len(values))[:, None]
    before = np.maximum.accumulate(np.where(missing, -1, times), axis=0)
    after = np.minimum.accumulate(np.where(missing, len(values), times)[::-1], axis=0)[
        ::-1
    ]
    source = np.where(before >= 0, before, after)
    none = source[0] >= len(values)  # a series of NaN only
    filled = np.take_along_axis(values, np.where(none, 0, source), axis=0)
    filled[:, none] = 0.0
    return filled


def _series(
    variable: xr.DataArray,
    method: str,
    error: float,
) -> xr.DataArray | None:
    """Encode the variable in time, as bytes with the recipe in its attributes."""
    if "t" not in variable.dims or variable.sizes["t"] < 3:
        return None
    ordered = variable.transpose("t", ...)
    values = ordered.values.reshape(ordered.sizes["t"], -1).astype(np.float64)
    # leave room for the rounding of the decoded values to the variable's type
    room = error - float(np.spacing(variable.dtype.type(np.nanmax(np.abs(values)))))
    if not room > 0.5 * error:
        return None
    missing = np.isnan(values)
    if missing.any():
        values = _filled(values, missing)
    encoded = _CODECS[method][0](values, room)
    if encoded is None:
        return None
    parts, how = encoded
    if missing.any():
        # where each series starts and ends to be NaN: few changes, so few bytes
        flat = np.flatnonzero(np.diff(missing.T.ravel(), prepend=False))
        parts.append(_pack(np.diff(flat, prepend=0)))
    recipe = {
        "version": _VERSION,
        "method": method,
        "error": error,
        "dims": [str(dim) for dim in ordered.dims],
        "shape": list(ordered.shape),
        "original_dims": [str(dim) for dim in variable.dims],
        "dtype": variable.dtype.str,
        "missing": bool(missing.any()),
        "bytes": [len(part) for part in parts],
        **how,
    }
    return xr.DataArray(
        np.frombuffer(b"".join(parts), dtype=np.uint8),
        dims=(f"{variable.name}_bytes",),
        attrs={**variable.attrs, ATTRIBUTE: json.dumps(recipe)},
    )


def _from_series(variable: xr.DataArray, recipe: Mapping[str, Any]) -> xr.DataArray:
    """Decode a variable that :func:`_series` encoded."""
    ends = np.cumsum(recipe["bytes"])
    parts = np.split(variable.values.astype(np.uint8), ends[:-1])
    times, series = recipe["shape"][0], math.prod(recipe["shape"][1:])
    decode = _CODECS[recipe["method"]][1]
    values = decode(parts, recipe, times, series)
    if recipe["missing"]:
        changes = np.zeros(times * series, dtype=np.int64)
        changes[np.cumsum(_unpack(parts[-1]))] = 1
        values[(np.cumsum(changes) % 2 == 1).reshape(series, times).T] = np.nan
    values = values.astype(np.dtype(recipe["dtype"])).reshape(recipe["shape"])
    return xr.DataArray(values, dims=recipe["dims"], attrs=variable.attrs).transpose(
        *recipe["original_dims"]
    )


def _sz3(variable: xr.DataArray, error: float) -> tuple[int, dict[str, Any]] | None:
    """Return the size with SZ3 and the encoding, or None if it misses the error."""
    values = variable.values
    # SZ3 does not keep the bound next to NaN, and reads any other type as garbage
    if values.dtype not in (np.float32, np.float64) or np.isnan(values).any():
        return None
    if values.ndim > _SZ3_ARRAY_DIMS:
        return None
    plugin = load_filters()
    import h5py

    chunks = list(values.shape)
    # SZ3 ends the process for more dims than this: split the first ones after the time
    # into chunks of their own
    for axis in range(1, len(chunks)):
        if sum(size > 1 for size in chunks) > _SZ3_DIMS:
            chunks[axis] = 1
    frame = math.prod(chunks[1:]) * values.itemsize
    chunks[0] = max(1, min(chunks[0], _CHUNK_BYTES // frame))
    encoding = {**plugin.SZ3(absolute=error), "chunksizes": tuple(chunks)}
    stored = io.BytesIO()
    with h5py.File(stored, "w") as file:
        file.create_dataset(
            "values", data=values, chunks=tuple(chunks), **plugin.SZ3(absolute=error)
        )
    # a file opened again: before that, HDF5 returns the values it was given
    with h5py.File(stored, "r") as file:
        data: Any = file["values"]
        size, result = data.id.get_storage_size(), data[...]
    return (size, encoding) if _close(result, values, error) else None


def _compressed(
    part: xr.DataArray, tolerance: Tolerance | None
) -> tuple[xr.DataArray, dict[str, Any]]:
    """Return one species as it goes to the file, with its recipe, and its encoding."""
    values = part.values
    recipe = {"version": _VERSION, "method": "exact", "error": 0.0}
    encoding = dict(_EXACT) if values.ndim else {}
    best = part.assign_attrs({ATTRIBUTE: json.dumps(recipe)}), encoding
    if tolerance is None or not (values.ndim and values.size):
        return best
    smallest, largest = value_range(part)
    error = tolerance.error(smallest, largest)
    if not (
        error > 0.0 and smallest < largest and np.isfinite([smallest, largest]).all()
    ):
        return best  # constant, no values, or an infinity
    size = values.nbytes
    methods = METHODS if tolerance.method == "auto" else (tolerance.method,)
    for method in methods:
        if method == "sz3":
            result = _sz3(part, error)
            if result is not None and result[0] < size:
                size = result[0]
                recipe = {"version": _VERSION, "method": "sz3", "error": error}
                best = part.assign_attrs({ATTRIBUTE: json.dumps(recipe)}), result[1]
            continue
        encoded = _series(part, method, error)
        if encoded is None or encoded.size >= size:
            continue
        decoded = _from_series(encoded, json.loads(encoded.attrs[ATTRIBUTE]))
        if _close(decoded.values, values, error):
            size, best = encoded.size, (encoded, {})
    return best


def _per_species(variable: xr.DataArray, error: _Error) -> list[Tolerance | None]:
    """Return the tolerance of each part of a variable; None for an exact one."""

    def tolerance(value: float | Tolerance) -> Tolerance:
        return value if isinstance(value, Tolerance) else Tolerance(relative=value)

    count = len(split_species(variable))
    if not isinstance(error, Mapping):
        return [tolerance(error)] * count
    if "species" not in variable.dims:
        raise ValueError(f"{variable.name} has no species, but an error for each")
    labels = variable["species"].values.tolist()  # the index without a coordinate
    unknown = [label for label in error if label not in labels]
    if unknown:
        raise ValueError(f"{variable.name}: no species {unknown} in {labels}")
    return [tolerance(error[x]) if x in error else None for x in labels]


def chosen_tolerances(
    ds: xr.Dataset, tolerances: float | Tolerance | Mapping[str, _Error]
) -> dict[str, list[Tolerance | None]]:
    """Return the tolerances of the variables to compress, as :func:`compress` reads them.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset.
    tolerances : float, Tolerance or mapping
        As for :func:`compress`.

    Returns
    -------
    dict of str to list
        For each variable to compress a tolerance per part (:func:`split_species`), None for
        one that is kept exactly. A wrong name or type raises a ``ValueError``.
    """
    chosen: dict[str, _Error]
    if isinstance(tolerances, Mapping):
        chosen = dict(tolerances)
        unknown = sorted(set(chosen) - {str(name) for name in ds.data_vars})
        if unknown:
            raise ValueError(f"no variables {unknown} to compress")
        exact = [name for name in chosen if ds[name].dtype.kind != "f"]
        if exact:
            raise ValueError(f"{exact} are not floating-point variables")
    else:
        chosen = {
            str(name): tolerances
            for name, variable in ds.data_vars.items()
            if variable.dtype.kind == "f" and "t" in variable.dims and variable.ndim > 1
        }
    return {name: _per_species(ds[name], error) for name, error in chosen.items()}


def _recipe(variable: xr.DataArray) -> dict[str, Any] | None:
    """How a variable of a file is compressed, or None."""
    text = variable.attrs.get(ATTRIBUTE)
    return None if text is None else json.loads(text)


def _method(variable: xr.DataArray) -> str:
    """Return the method of a stored variable, ``"exact"`` for one without a recipe."""
    recipe = _recipe(variable)
    return "exact" if recipe is None else recipe["method"]


def compress_parts(
    ds: xr.Dataset, chosen: Mapping[str, list[Tolerance | None]]
) -> tuple[xr.Dataset, dict[str, dict[str, Any]]]:
    """Compress with the tolerances of :func:`chosen_tolerances`; see :func:`compress`."""
    stored: dict[str, xr.DataArray] = {}
    encoding: dict[str, dict[str, Any]] = {}
    for name in map(str, ds.data_vars):
        variable = ds[name]
        species = "species" in variable.dims
        names = [name]
        if name in chosen and species:
            names = [f"{name}_species_{i}" for i in range(variable.sizes["species"])]
        parts = [
            _compressed(part.rename(key), tolerance)
            for part, key, tolerance in zip(
                split_species(variable), names, chosen.get(name, []), strict=False
            )
        ]
        if all(_method(part) == "exact" for part, _ in parts):
            stored[name] = variable
            if variable.ndim and variable.dtype.kind in "fiu":
                encoding[name] = dict(_EXACT)
            continue
        for index, (key, (part, how)) in enumerate(zip(names, parts, strict=True)):
            if species:
                if key in ds.variables:
                    raise ValueError(
                        f"{key} is the name of a species of {name}: rename it"
                    )
                recipe = json.loads(part.attrs[ATTRIBUTE])
                recipe["species_of"] = [name, index, variable.dims.index("species")]
                part = part.assign_attrs({ATTRIBUTE: json.dumps(recipe)})
            stored[key], encoding[key] = part, how
    return xr.Dataset(stored, coords=ds.coords, attrs=ds.attrs), encoding


def compress(
    ds: xr.Dataset, tolerances: float | Tolerance | Mapping[str, _Error]
) -> tuple[xr.Dataset, dict[str, dict[str, Any]]]:
    """Return the dataset to store and its netCDF encoding.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset; its coordinates are always kept exactly.
    tolerances : float, Tolerance or mapping
        The largest error: a number is a share of the range (:class:`Tolerance`). One
        value for every floating-point variable over ``t`` and at least one other dim, or
        a mapping from the names of the variables; the others are stored without loss. In
        the mapping, a variable can have a mapping from its species to their errors.

    Returns
    -------
    tuple of xarray.Dataset and dict
        The dataset with the compressed variables, and the ``encoding`` for
        ``Dataset.to_netcdf(engine="h5netcdf")``.
    """
    return compress_parts(ds, chosen_tolerances(ds, tolerances))


def methods_of(ds: xr.Dataset) -> dict[tuple[str, int], str]:
    """Return the methods of a dataset from :func:`compress`, by variable and part."""
    methods = {}
    for key in map(str, ds.data_vars):
        recipe = _recipe(ds[key])
        if recipe and recipe["method"] != "exact":
            name, index, _ = recipe.get("species_of", (key, 0, None))
            methods[name, index] = recipe["method"]
    return methods


def needs_filter(ds: xr.Dataset) -> bool:
    """Whether reading the values of an opened file needs the SZ3 filter."""
    recipes = [_recipe(variable) for variable in ds.data_vars.values()]
    return any(recipe and recipe["method"] == "sz3" for recipe in recipes)


def _labels(ds: xr.Dataset) -> list[str] | None:
    """Return the names of the species, or of the one that was selected."""
    if "species" not in ds.coords:
        return None
    return [str(label) for label in np.atleast_1d(ds["species"].values).tolist()]


def _error_before(
    variable: xr.DataArray, count: int, labels: list[str] | None
) -> np.ndarray:
    """Return the errors of an earlier compression; 0 for attributes that are not ours.

    They are looked up by the names of the species, which may have been selected or
    reordered since. Where that is not possible, the largest one holds for all.
    """
    method = variable.attrs.get("compression_method")
    errors = np.atleast_1d(np.asarray(variable.attrs.get("compression_error")))
    ours = isinstance(method, str) and all(m in METHODS for m in method.split(", "))
    if not ours or errors.dtype.kind != "f" or not errors.size:
        return np.zeros(count)
    try:
        before = np.array(json.loads(variable.attrs["compression_species"]), ndmin=1)
    except (KeyError, TypeError, ValueError):  # not there, or not ours
        before = np.array([])
    if labels is None or len(labels) != count or before.size != errors.size:
        return np.full(count, errors.max())
    return np.array(
        [
            errors[before == label].max() if label in before else errors.max()
            for label in labels
        ]
    )


def _decoded(
    parts: list[xr.DataArray], recipes: list[dict[str, Any]], labels: list[str] | None
) -> xr.Variable:
    """Return a variable from its species, or from itself, with what was lost."""
    decoded = [
        part if recipe["method"] in ("sz3", "exact") else _from_series(part, recipe)
        for part, recipe in zip(parts, recipes, strict=True)
    ]
    errors = _error_before(parts[0], len(parts), labels) + [r["error"] for r in recipes]
    if "species_of" in recipes[0]:
        axis = recipes[0]["species_of"][2]
        dims = list(decoded[0].dims)
        dims.insert(axis, "species")
        values = np.stack([part.values for part in decoded], axis=axis)
        values = values.astype(decoded[0].dtype, copy=False)  # its byte order
        variable, error = xr.Variable(dims, values), errors
    else:
        variable, error = decoded[0].variable.copy(deep=False), float(errors[0])
    ours = (ATTRIBUTE, "compression_species")
    attrs = {k: v for k, v in parts[0].attrs.items() if k not in ours}
    used = {recipe["method"] for recipe in recipes}
    attrs["compression_method"] = ", ".join(m for m in METHODS if m in used)
    attrs["compression_error"] = error
    if "species_of" in recipes[0] and labels is not None:
        attrs["compression_species"] = json.dumps(labels, ensure_ascii=False)
    variable.attrs, variable.encoding = attrs, {}
    return variable


def _decompressed(ds: xr.Dataset, labels: list[str] | None) -> xr.Dataset:
    """Decompress a dataset whose species have these names."""
    parts: dict[str, list[tuple[int, xr.DataArray, dict[str, Any]]]] = {}
    variables: dict[str, Any] = {}
    for key in map(str, ds.data_vars):
        recipe = _recipe(ds[key])
        if recipe is None:
            variables[key] = ds[key].variable
            continue
        if recipe["version"] != _VERSION:
            raise ValueError(
                f"{key}: compressed with version {recipe['version']} of the encoding, this "
                f"plasma-data reads version {_VERSION}"
            )
        name, index, _ = recipe.get("species_of", (key, 0, None))
        variables[name] = None  # in the place of its first species
        parts.setdefault(name, []).append((index, ds[key], recipe))
    if not parts:
        return ds
    for name, found in parts.items():
        found.sort(key=lambda part: part[0])
        variables[name] = _decoded([p[1] for p in found], [p[2] for p in found], labels)
    return xr.Dataset(variables, coords=ds.coords, attrs=ds.attrs)


def decompress(ds: xr.Dataset) -> xr.Dataset:
    """Return a dataset read from a file with its compressed variables decoded.

    Their attributes ``compression_method`` and ``compression_error`` (the largest error,
    in the units of the variable; with a ``species`` dim an array, 0 for a species stored
    exactly) say what was lost, and ``compression_species`` names the species of the
    errors (a JSON list: netCDF3 has no lists of strings), also after some were selected. The error adds to that of an earlier
    compression, and attributes of these names that a user set are replaced. A dataset
    without compressed variables comes back as it is.
    """
    return _decompressed(ds, _labels(ds))


def block_name(index: int) -> str:
    """Return the name of the group of a block of :class:`plasma_data.OutputWriter`."""
    return f"block_{index:06d}"


def write_block(group: Any, block: xr.Dataset, encoding: Mapping[str, Any]) -> None:
    """Store a block of :func:`compress` in an HDF5 group.

    Not as netCDF: that library looks at every object of the file each time it is opened,
    which takes longer with every block.

    Parameters
    ----------
    group : h5py.Group
        The empty group.
    block : xarray.Dataset
        The dataset to store.
    encoding : mapping
        Its encoding, both from :func:`compress`.
    """
    for name, variable in block.variables.items():
        how = dict(encoding.get(str(name), {}))
        if how.pop("zlib", False):
            how = {
                "compression": "gzip",
                "compression_opts": how["complevel"],
                "shuffle": how["shuffle"],
            }
        if "chunksizes" in how:
            how["chunks"] = how.pop("chunksizes")
        data = group.create_dataset(str(name), data=variable.values, **how)
        data.attrs.update(variable.attrs)
        data.attrs[_LAYOUT] = json.dumps([list(variable.dims), name in block.coords])


def _read_block(group: Any) -> xr.Dataset:
    """Return what :func:`write_block` stored."""
    variables, coordinates = {}, []
    for name, data in group.items():
        attrs = {}
        for key, value in data.attrs.items():
            if isinstance(value, np.ndarray):  # in the form that netCDF returns them
                if value.size == 1:
                    value = value.reshape(-1)[0]
                elif value.dtype.kind == "O":
                    value = value.tolist()
            attrs[key] = value
        dims, is_coordinate = json.loads(attrs.pop(_LAYOUT))
        variables[name] = (dims, data[...], attrs)
        if is_coordinate:
            coordinates.append(name)
    return xr.Dataset(variables).set_coords(coordinates)


def _joined(path: str | Path, count: int, **kwargs: Any) -> xr.Dataset:
    """Return a file written in blocks as one dataset, in memory."""
    load_filters()
    import h5py

    with xr.open_dataset(path, **{**kwargs, "engine": "h5netcdf"}) as opened:
        joined = opened.load()
    del joined.attrs[BLOCKS]
    labels = _labels(joined)
    with h5py.File(path, "r") as file:
        blocks = [
            _decompressed(_read_block(file[block_name(k)]), labels)
            for k in range(count)
        ]
    for name in blocks[0].variables if blocks else ():
        parts = [block[name] for block in blocks]
        attrs = {
            key: value for key, value in parts[0].attrs.items() if key not in _LOSS
        }
        lossy = [part for part in parts if "compression_method" in part.attrs]
        if lossy:
            methods = {
                m for p in lossy for m in p.attrs["compression_method"].split(", ")
            }
            attrs["compression_method"] = ", ".join(m for m in METHODS if m in methods)
            # a block stored exactly has the attributes of an earlier compression
            species = "species" in parts[0].dims
            size = parts[0].sizes["species"] if species else 1
            errors = np.max([_error_before(p, size, labels) for p in lossy], axis=0)
            attrs["compression_error"] = errors if species else float(errors[0])
            if species and labels is not None:
                attrs["compression_species"] = json.dumps(labels, ensure_ascii=False)
        values = np.concatenate(
            [part.values for part in parts], axis=parts[0].dims.index("t")
        )
        joined[name] = (parts[0].dims, values, attrs)
    return joined.set_coords(list(blocks[0].coords)) if blocks else joined


def open_dataset(path: str | Path, **kwargs: Any) -> xr.Dataset:
    """Open a netCDF file as ``xarray.open_dataset`` does, with its variables decoded.

    Parameters
    ----------
    path : str or Path
        The file, compressed or not.
    **kwargs
        Passed to ``xarray.open_dataset``.

    Returns
    -------
    xarray.Dataset
        The dataset. The variables stored exactly, and those without species stored with
        SZ3, are read when they are used, the others, and a file written in blocks
        (:mod:`plasma_data.stream`), at once.
    """
    opened = xr.open_dataset(path, **kwargs)
    try:
        if BLOCKS in opened.attrs:
            count = int(opened.attrs[BLOCKS])
            opened.close()
            return _joined(path, count, **kwargs)
        if needs_filter(opened):
            # the filter is known to the HDF5 library of h5py, not to that of netCDF4
            opened.close()
            load_filters()
            opened = xr.open_dataset(path, **{**kwargs, "engine": "h5netcdf"})
        ds = decompress(opened)
    except BaseException:
        opened.close()
        raise
    if ds is not opened:
        ds.set_close(opened.close)
    return ds
