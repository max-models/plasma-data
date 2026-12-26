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

Three methods, of which ``"auto"`` keeps the smallest result per variable:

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
kept: one that misses the error is not used. A variable that no method makes smaller, or
that has infinities, is stored without loss.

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
from typing import TYPE_CHECKING, Any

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
_VERSION = 1
#: The root attribute of a file written in blocks: the number of complete ones.
BLOCKS = "plasma_data_blocks"
#: The attribute of a variable in a block: its dims, and whether it is a coordinate.
_LAYOUT = "plasma_data_layout"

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


def ranges(variable: xr.DataArray) -> np.ndarray:
    """Return the smallest and largest value of a variable, per species.

    Parameters
    ----------
    variable : xarray.DataArray
        The variable, with a ``species`` dim or without.

    Returns
    -------
    numpy.ndarray
        ``(species, 2)``, or ``(1, 2)`` without the dim; NaN for no values.
    """
    axis = variable.dims.index("species") if "species" in variable.dims else None
    values = np.asarray(variable.values, dtype=float)
    parts = [values] if axis is None else list(np.moveaxis(values, axis, 0))
    limits = np.full((len(parts), 2), np.nan)
    for row, part in zip(limits, parts, strict=True):
        known = part[~np.isnan(part)]
        if known.size:
            row[:] = known.min(), known.max()
    return limits


@dataclass(frozen=True)
class Tolerance:
    """The largest error of a compressed variable, and the method.

    Parameters
    ----------
    relative : float, optional
        The error as a share of the variable's range (largest minus smallest value). With a
        ``species`` dim, of the smallest range of a species, so that the ions' flux is not
        lost next to the electrons'. A species that is constant does not count, and is
        stored exactly.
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

    def error(self, variable: xr.DataArray) -> float:
        """Return the largest error in the variable's units; 0 for a constant one."""
        if self.absolute is not None:
            return float(self.absolute)
        return self.error_of(ranges(variable))

    def error_of(self, limits: np.ndarray) -> float:
        """Return the largest error for the :func:`ranges` of a variable."""
        if self.absolute is not None:
            return float(self.absolute)
        assert self.relative is not None
        with np.errstate(over="ignore", invalid="ignore"):
            spans = limits[:, 1] - limits[:, 0]  # an infinite one is stored exactly
        spans = spans[spans > 0.0]
        return self.relative * float(spans.min()) if spans.size else 0.0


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


def _constant_species(variable: xr.DataArray) -> dict[str, float]:
    """Return the value of each species that has only one, by its index."""
    constant = {}
    if "species" in variable.dims:
        for i in range(variable.sizes["species"]):
            part = variable.isel(species=i).values
            known = part[~np.isnan(part)]
            if known.size and np.all(known == known[0]):
                constant[str(i)] = float(known[0])
    return constant


def _restored(
    values: np.ndarray, dims: tuple[Any, ...], recipe: Mapping[str, Any]
) -> np.ndarray:
    """Return the values with the constant species of the recipe put back exactly."""
    constant = recipe.get("constant_species")
    if not constant:
        return values
    values = values.copy()
    by_species = np.moveaxis(values, dims.index("species"), 0)  # a view
    for index, value in constant.items():
        part = by_species[int(index)]
        part[~np.isnan(part)] = value
    return values


def _series(
    variable: xr.DataArray,
    method: str,
    error: float,
    constant: Mapping[str, float],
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
        "constant_species": dict(constant),
        **how,
    }
    return xr.DataArray(
        np.frombuffer(b"".join(parts), dtype=np.uint8),
        dims=(f"{variable.name}_bytes",),
        attrs={**variable.attrs, ATTRIBUTE: json.dumps(recipe)},
    )


def _from_series(variable: xr.DataArray, recipe: Mapping[str, Any]) -> xr.DataArray:
    """Decode a variable that :func:`_series` encoded."""
    if recipe["version"] > _VERSION:
        raise ValueError(
            f"{variable.name}: compression version {recipe['version']} is newer than this "
            "plasma-data; update it"
        )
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
    values = _restored(values, tuple(recipe["dims"]), recipe)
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
    # (the species) into chunks of their own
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
    variable: xr.DataArray, tolerance: Tolerance
) -> tuple[xr.DataArray, dict[str, Any]]:
    """Return the variable as it goes to the file, and its netCDF encoding."""
    values = variable.values
    exact = dict(_EXACT) if values.ndim else {}
    error = (
        0.0
        if not (values.ndim and values.size) or np.isinf(values).any()
        else tolerance.error(variable)
    )
    if not 0.0 < error < math.inf or np.isnan(values).all():
        return variable, exact
    methods = METHODS if tolerance.method == "auto" else (tolerance.method,)
    constant = _constant_species(variable)
    smallest, best = values.nbytes, (variable, exact)
    for method in methods:
        if method == "sz3":
            result = _sz3(variable, error)
            if result is not None and result[0] < smallest:
                recipe = {
                    "version": _VERSION,
                    "method": "sz3",
                    "error": error,
                    "constant_species": constant,
                }
                smallest = result[0]
                best = (
                    variable.assign_attrs({ATTRIBUTE: json.dumps(recipe)}),
                    result[1],
                )
            continue
        encoded = _series(variable, method, error, constant)
        if encoded is None or encoded.size >= smallest:
            continue
        decoded = _from_series(encoded, json.loads(encoded.attrs[ATTRIBUTE]))
        if _close(decoded.values, values, error):
            smallest, best = encoded.size, (encoded, {})
    return best


def chosen_tolerances(
    ds: xr.Dataset, tolerances: float | Tolerance | Mapping[str, float | Tolerance]
) -> dict[str, Tolerance]:
    """Return the tolerance of each variable to compress, as :func:`compress` reads them.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset.
    tolerances : float, Tolerance or mapping
        As for :func:`compress`.

    Returns
    -------
    dict of str to Tolerance
        The variables to compress; a wrong name or type raises a ``ValueError``.
    """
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
    return {
        str(name): tolerance
        if isinstance(tolerance, Tolerance)
        else Tolerance(relative=float(tolerance))
        for name, tolerance in chosen.items()
    }


def compress(
    ds: xr.Dataset, tolerances: float | Tolerance | Mapping[str, float | Tolerance]
) -> tuple[xr.Dataset, dict[str, dict[str, Any]]]:
    """Return the dataset to store and its netCDF encoding.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset; its coordinates are always kept exactly.
    tolerances : float, Tolerance or mapping
        The largest error: a number is a share of the range (:class:`Tolerance`). One
        value for every floating-point variable over ``t`` and at least one other dim, or
        a mapping from the names of the variables; the others are stored without loss.

    Returns
    -------
    tuple of xarray.Dataset and dict
        The dataset with the compressed variables, and the ``encoding`` for
        ``Dataset.to_netcdf(engine="h5netcdf")``.
    """
    chosen = chosen_tolerances(ds, tolerances)
    out, encoding = ds.copy(), {}
    for name in map(str, ds.data_vars):
        if name in chosen:
            out[name], encoding[name] = _compressed(ds[name], chosen[name])
        elif ds[name].ndim and ds[name].dtype.kind in "fiu":
            encoding[name] = dict(_EXACT)
    return out, encoding


def _recipe(variable: xr.DataArray) -> dict[str, Any] | None:
    """How a variable of a file is compressed, or None."""
    text = variable.attrs.get(ATTRIBUTE)
    return None if text is None else json.loads(text)


def methods_of(ds: xr.Dataset) -> dict[str, str]:
    """Return the method of each compressed variable of a dataset from :func:`compress`."""
    recipes = {str(name): _recipe(ds[name]) for name in ds.data_vars}
    return {name: recipe["method"] for name, recipe in recipes.items() if recipe}


def needs_filter(ds: xr.Dataset) -> bool:
    """Whether reading the values of an opened file needs the SZ3 filter."""
    recipes = [_recipe(variable) for variable in ds.data_vars.values()]
    return any(recipe and recipe["method"] == "sz3" for recipe in recipes)


def _error_before(variable: xr.DataArray) -> float:
    """Return the error of an earlier compression; 0 for attributes that are not ours."""
    method = variable.attrs.get("compression_method")
    error = variable.attrs.get("compression_error")
    ours = isinstance(method, str) and all(m in METHODS for m in method.split(", "))
    return float(error) if ours and isinstance(error, (float, np.floating)) else 0.0


def decompress(ds: xr.Dataset) -> xr.Dataset:
    """Return a dataset read from a file with its compressed variables decoded.

    Their attributes ``compression_method`` and ``compression_error`` (the largest error,
    in the units of the variable) say what was lost; the error adds to that of an earlier
    compression, and attributes of these names that a user set are replaced. A dataset
    without compressed variables comes back as it is.
    """
    decoded: dict[Any, Any] = {}
    for name, variable in ds.data_vars.items():
        recipe = _recipe(variable)
        if recipe is None:
            continue
        data: Any = variable.variable  # not read before it is used
        if recipe["method"] != "sz3":
            variable = _from_series(variable, recipe)
            data = variable.variable
        elif recipe["constant_species"]:
            values = _restored(variable.values, variable.dims, recipe)
            data = variable.variable.copy(data=values)
        attrs = {k: v for k, v in variable.attrs.items() if k != ATTRIBUTE}
        attrs["compression_method"] = recipe["method"]
        attrs["compression_error"] = _error_before(variable) + recipe["error"]
        decoded[name] = data.copy(deep=False)
        decoded[name].attrs = attrs
        decoded[name].encoding = {}
    return ds.assign(decoded) if decoded else ds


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
    with h5py.File(path, "r") as file:
        blocks = [decompress(_read_block(file[block_name(k)])) for k in range(count)]
    for name in blocks[0].variables if blocks else ():
        parts = [block[name] for block in blocks]
        attrs = {
            key: value
            for key, value in parts[0].attrs.items()
            if key not in ("compression_method", "compression_error")
        }
        lossy = [part.attrs for part in parts if "compression_method" in part.attrs]
        if lossy:
            methods = {m for a in lossy for m in a["compression_method"].split(", ")}
            attrs["compression_method"] = ", ".join(m for m in METHODS if m in methods)
            attrs["compression_error"] = max(a["compression_error"] for a in lossy)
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
        The dataset. The variables stored exactly or with SZ3 are read when they are used,
        the others, and a file written in blocks (:mod:`plasma_data.stream`), at once.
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
