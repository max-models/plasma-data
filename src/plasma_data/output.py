"""The output format: one ``xarray.Dataset`` layout for the output of any model.

The plotting, the diagnostics and code-to-code comparisons read a run without caring
which code produced it: picnic writes this layout, and so do the readers of other codes
(SAPIC's). :func:`validate` lists what a dataset gets wrong, :func:`check` raises on it,
:func:`write` and :func:`read` store it as netCDF.

**Dimensions and coordinates**

=============  ====================================================================
``t``          time of the record, s, increasing; optional, absent for a steady run
``species``    species names (strings)
``x, y, z``    node coordinates of the grid, m, increasing; the spatial dims of every
               variable are a prefix of ``(x, y, z)`` and the same for all variables
``rho``        radial flux label in ``[0, 1]``, dimensionless, increasing; the spatial
               dim of flux-surface profiles and distributions (instead of ``x, y, z``)
``energy``     energy bins of a distribution or spectrum, eV, increasing
``pitch``      pitch bins ``v_parallel / v`` in ``[-1, 1]``, dimensionless, increasing
``source, component, reaction, beamlet``
               extra string labels of a profile or distribution
``sample``     index of a marker sample (no coordinate values)
=============  ====================================================================

A dataset whose spatial variables are flux-surface functions has ``rho`` alone as its
spatial coordinate instead of ``x, y, z``; a fast-ion distribution ``f(rho, E, xi)``
lives on ``(rho, energy, pitch)``. The flux-surface profiles carry their shell volumes
in ``volume`` [m^3] (or the derivative ``volume_derivative`` = dV/drho), so that the
total ``sum(variable * volume)`` checks the balance. Bin edges, when given, are
coordinates on dimensions named ``rho_edge``, ``energy_edge`` and ``pitch_edge`` with
the units of their centres.

The event tables of a marker tracker have one dim each, ``birth``, ``absorption`` and ``crossing`` (one entry per event),
with the variables ``birth_*``, ``absorbed_*`` and ``crossing_*``, each with units.

**Variables** (each with a ``units`` attribute; ``t`` and ``species`` lead when present)

====================================  ====================  ===========================
name                                  dims                  units
====================================  ====================  ===========================
``density``                           (t, species, space)   ``1/m^3``
``flux_<i>``                          (t, species, space)   ``1/(m^2 s)`` (``n u_i``)
``moment_<ij...>`` (order k >= 2)     (t, species, space)   :func:`moment_units`
``charge_density``                    (t, species, space)   ``C/m^3``
``potential``                         (t, space)            ``V``
``e_field_<i>``                       (t, space)            ``V/m``
``b_field_<i>``                       (space) or (t, space) ``T``
``power_density``                     (..., rho)            ``W/m^3``
``fast_ion_density``                  (..., rho)            ``1/m^3``
``fast_ion_pressure``                 (..., rho)            ``Pa``
``fast_ion_current_density``          (..., rho)            ``A/m^2``
``current_density``                   (..., rho)            ``A/m^2``
``f``                                 (rho, energy, pitch)  ``1/(m^3 eV)``
``sample_id``                         (t, species, sample)  ``1``, marker id, -1 = none
``sample_<x|y|z>``                    (t, species, sample)  ``m``
``sample_v<x|y|z>``                   (t, species, sample)  ``m/s``
``sample_weight``                     (t, species, sample)  ``1`` (particles per marker)
====================================  ====================  ===========================

Components ``<i>`` are ``x``, ``y`` or ``z``; the moment indices are sorted
(``moment_xy``, never ``moment_yx``). Other variables are allowed if they carry
``units``. Missing samples are padded with ``sample_id = -1`` and NaN.

**Global attributes**

- ``Conventions``: :data:`FORMAT` (the version of this layout);
- ``frame``: ``"cartesian"`` (``x, y, z``) or ``"cylindrical"`` (an axisymmetric
  ``(x, r)`` grid: ``x`` axial, ``y`` the radius; the vector components ``_x, _y, _z``
  are then axial, radial and azimuthal, the right-handed set ``(x, r, theta)`` of the
  r-z push, and there is no ``z`` dim); ``frame_axes`` (optional) maps the
  dims to the frame of a magnetron device (``z`` normal to the target into the plasma, ``theta`` or ``s`` along the racetrack, ``r`` across it), with
  a sign where an axis points the other way, e.g. ``"x=z y=-s z=r"`` for Boeuf's
  axial-azimuthal plane with ``+y`` the ``E x B`` direction over ``B_r > 0``; three
  mapped axes must form a right-handed set; a flux-surface profile (spatial dim
  ``rho``) needs no frame;
- ``mass``, ``charge``: one value per species (kg, C) when there is a ``species`` dim;
- provenance (:func:`provenance`): ``code``, ``code_version``, ``git_hash``,
  ``parameters`` (the run's configuration as YAML) and ``created`` (ISO 8601, UTC).

Signs follow the coordinates (a positive ``flux_y`` points along ``+y``); SI units
throughout.

**Field maps** (gridded external fields: magnet maps, coil fields, fields computed
offline on fitted meshes) use the same coordinates, names, units and frame attributes,
with ``Conventions`` :data:`plasma_data.field_map.FIELD_MAP_FORMAT`: dims an ordered subset of ``(x, y,
z)`` (a map may have fewer dims than the model that reads it; it is then uniform along
the others), the variables ``b_field_<i>`` (T) and/or ``e_field_<i>`` (V/m) on all of
the map's dims, and optionally a ``source`` attribute saying what produced it.
:mod:`plasma_data.field_map` checks, reads, writes and interpolates them.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib import metadata, util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scope_profiler as sp

from plasma_data import compression
from plasma_data._common import (
    AXES,
    FRAMES,
    FormatError,
    check_coordinates,
    check_frame,
    parse_frame_axes,
)
from plasma_data._lazy import lazy_module
from plasma_data._profiling import PROFILE_TAGS
from plasma_data.compression import Tolerance

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "AXES",
    "FORMAT",
    "FRAMES",
    "PROVENANCE",
    "FormatError",
    "check",
    "git_hash",
    "marker_samples",
    "moment_units",
    "parse_frame_axes",
    "provenance",
    "read",
    "validate",
    "write",
]

#: The name and version of the layout, stored in the ``Conventions`` attribute.
FORMAT = "max-models-output-1.0"

#: The provenance attributes every dataset written to a file carries.
PROVENANCE = ("code", "code_version", "git_hash", "parameters", "created")

#: The dims of the event tables of a marker tracker.
EVENT_DIMS = ("birth", "absorption", "crossing")

_COORDINATE_UNITS = {
    "t": "s",
    "x": "m",
    "y": "m",
    "z": "m",
    "rho": "1",
    "energy": "eV",
    "pitch": "1",
}
#: Units of the optional bin-edge coordinates, keyed by their dimension names.
_EDGE_UNITS = {"rho_edge": "1", "energy_edge": "eV", "pitch_edge": "1"}
#: Categorical dimensions of a profile or distribution (string labels, no units).
_CATEGORICAL_DIMS = ("source", "component", "reaction", "beamlet")
_FIXED_UNITS = {
    "area": "m^2",
    "birth_density": "1/(m^3 s)",
    "birth_rate": "1/s",
    "current_density": "A/m^2",
    "charge_density": "C/m^3",
    "density": "1/m^3",
    "electron_heating": "W/m^3",
    "f": "1/(m^3 eV)",
    "fast_ion_current_density": "A/m^2",
    "fast_ion_density": "1/m^3",
    "fast_ion_pressure": "Pa",
    "heating": "W",
    "heating_density": "W/m^3",
    "ion_heating": "W/m^3",
    "potential": "V",
    "power": "W",
    "power_density": "W/m^3",
    "sample_id": "1",
    "sample_weight": "1",
    "volume": "m^3",
}
_PATTERNS = (
    (re.compile(r"flux_([xyz])"), "moment"),
    (re.compile(r"moment_([xyz]{2,})"), "moment"),
    (re.compile(r"e_field_([xyz])"), "field"),
    (re.compile(r"b_field_([xyz])"), "static"),
    (re.compile(r"sample_(v?)([xyz])"), "sample"),
)
_KINDS = {
    "density": "moment",
    "charge_density": "charge",
    "potential": "field",
    "sample_id": "sample",
    "sample_weight": "sample",
}
#: The non-spatial dims each kind of variable must lead with (optional ones in []).
_LEADING = {
    "moment": ("[t]", "[species]"),
    "charge": ("[t]", "[species]"),
    "field": ("[t]",),
    "static": ("[t]",),
    "sample": ("[t]", "[species]", "sample"),
}


def moment_units(order: int) -> str:
    """Return the units of the moment ``n <v^order>`` (``m^(order - 3) s^-order``).

    Parameters
    ----------
    order : int
        The order of the moment: 0 the density, 1 the flux, 2 ``n <v v>``, ...

    Returns
    -------
    str
        ``1/m^3``, ``1/(m^2 s)``, ``1/(m s^2)``, ``1/s^3``, then ``m^k/s^n``.
    """
    named = {0: "1/m^3", 1: "1/(m^2 s)", 2: "1/(m s^2)", 3: "1/s^3"}
    if order in named:
        return named[order]
    return f"m^{order - 3}/s^{order}"


def marker_samples(
    ids: Any,
    positions: Any,
    velocities: Any,
    weights: Any,
    num_samples: int | None = None,
) -> xr.Dataset:
    """Return markers as the sample variables of the format, over a ``sample`` dim.

    Parameters
    ----------
    ids : array_like or None
        The marker ids, ``(n,)``; ``None`` when they are not known (no ``sample_id``).
    positions : array_like
        ``(ndim, n)`` positions, m: ``sample_x``, ``sample_y``, ...
    velocities : array_like
        ``(nvel, n)`` velocities, m/s: ``sample_vx``, ...
    weights : array_like
        ``(n,)`` physical particles per marker: ``sample_weight``.
    num_samples : int, optional
        The length of the ``sample`` dim (default ``n``); the markers past ``n`` are
        padded with ``sample_id = -1`` and NaN, those past ``num_samples`` dropped.

    Returns
    -------
    xarray.Dataset
        The sample variables with their units, no attributes.
    """
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    velocities = np.atleast_2d(np.asarray(velocities, dtype=float))
    weights = np.asarray(weights, dtype=float).reshape(1, -1)
    count = weights.shape[1]
    size = count if num_samples is None else int(num_samples)
    kept = min(count, size)
    table = np.full((positions.shape[0] + velocities.shape[0] + 1, size), np.nan)
    table[:, :kept] = np.vstack([positions, velocities, weights])[:, :kept]
    variables: dict[str, Any] = {}
    if ids is not None:
        padded = np.full(size, -1, dtype=np.int64)
        padded[:kept] = np.asarray(ids, dtype=np.int64).reshape(-1)[:kept]
        variables["sample_id"] = ("sample", padded, {"units": "1"})
    for k in range(positions.shape[0]):
        variables[f"sample_{AXES[k]}"] = ("sample", table[k], {"units": "m"})
    for k in range(velocities.shape[0]):
        row = table[positions.shape[0] + k]
        variables[f"sample_v{AXES[k]}"] = ("sample", row, {"units": "m/s"})
    variables["sample_weight"] = ("sample", table[-1], {"units": "1"})
    return xr.Dataset(variables)


def git_hash(path: str | Path) -> str:
    """Return the git commit of the checkout holding ``path``.

    Parameters
    ----------
    path : str or Path
        A file or directory inside the checkout.

    Returns
    -------
    str
        The commit hash, with ``-dirty`` appended when tracked files are modified, or
        ``"unknown"`` outside a git checkout (an installed wheel, also one in a
        virtual environment the checkout ignores, such as its ``.venv``).
    """
    directory = Path(path).resolve()
    if directory.is_file():
        directory = directory.parent
    try:
        ignored = subprocess.run(
            ["git", "-C", str(directory), "check-ignore", "-q", str(directory)],
            capture_output=True,
            timeout=10,
        )
        if ignored.returncode == 0:
            return "unknown"
        commit = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(directory), "status", "--porcelain", "--untracked=no"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{commit}-dirty" if status else commit


def _code_version(code: str) -> str:
    """Return the installed version of the distribution ``code``, or ``"unknown"``."""
    try:
        return metadata.version(code)
    except (metadata.PackageNotFoundError, ValueError):
        return "unknown"


def _source(code: str) -> Path | None:
    """Return the directory of the package ``code`` imports as, or None."""
    try:
        spec = util.find_spec(code.replace("-", "_"))
    except (ImportError, ValueError):
        return None
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent


def provenance(
    code: str, parameters: Any = None, source: str | Path | None = None
) -> dict[str, str]:
    """Return the provenance attributes of a dataset.

    Parameters
    ----------
    code : str
        The code that wrote the data, as its distribution name; its version is looked
        up.
    parameters : Any, optional
        The run's configuration: a string (YAML), an object whose ``str`` is its
        configuration file, or ``None`` (stored as ``""``).
    source : str or Path, optional
        A path inside the code's checkout, for :func:`git_hash`; by default the
        directory of the package ``code`` imports as (dashes read as underscores).

    Returns
    -------
    dict of str to str
        ``code``, ``code_version``, ``git_hash``, ``parameters`` and ``created``.
    """
    if source is None:
        source = _source(code)
    return {
        "code": code,
        "code_version": _code_version(code),
        "git_hash": "unknown" if source is None else git_hash(source),
        "parameters": "" if parameters is None else str(parameters),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _kind(name: str) -> tuple[str, int] | None:
    """Return the kind and (for moments) the order of a known variable name."""
    if name in _KINDS:
        return _KINDS[name], 0
    for pattern, kind in _PATTERNS:
        match = pattern.fullmatch(name)
        if match is None:
            continue
        if name.startswith("moment_"):
            indices = match.group(1)
            if "".join(sorted(indices)) != indices:
                return None
            return kind, len(indices)
        return kind, 1
    return None


def _expected_units(name: str, kind: str, order: int) -> str:
    """Return the units the format prescribes for the known variable ``name``."""
    if name in _FIXED_UNITS:
        return _FIXED_UNITS[name]
    if kind == "moment":
        return moment_units(order)
    if kind == "field":
        return "V/m"
    if kind == "static":
        return "T"
    return "m/s" if name.startswith("sample_v") else "m"


def _spatial_dims(ds: xr.Dataset) -> tuple[str, ...]:
    """Return the spatial dimensions of the dataset in the format's order."""
    used = {dim for variable in ds.data_vars.values() for dim in variable.dims}
    if not used:
        used = set(ds.dims)
    return tuple(dim for dim in (*AXES, "rho") if dim in used)


def _check_leading(
    name: str, kind: str, dims: tuple[str, ...], spatial: tuple[str, ...]
) -> list[str]:
    """Check that ``dims`` start with the non-spatial dims of ``kind``, in order."""
    problems = []
    position = 0
    for entry in _LEADING[kind]:
        optional = entry.startswith("[")
        dim = entry.strip("[]")
        if position < len(dims) and dims[position] == dim:
            position += 1
        elif not optional:
            problems.append(f"{name}: dims {dims} miss {dim!r}")
    rest = dims[position:]
    if kind == "sample":
        if rest:
            problems.append(f"{name}: dims {dims} end with {rest}, expected 'sample'")
        return problems
    if spatial == ("rho",):
        if rest != ("rho",):
            problems.append(f"{name}: dims {dims} are not (t, species, rho)-ordered")
    elif rest != AXES[: len(rest)]:
        problems.append(f"{name}: dims {dims} are not (t, species, x, y, z)-ordered")
    return problems


def _check_coordinates(ds: xr.Dataset) -> list[str]:
    """Check the units and the order of the coordinates, and the dims."""
    problems = check_coordinates(ds, {**_COORDINATE_UNITS, **_EDGE_UNITS})
    if "species" in ds.dims and "species" not in ds.coords:
        problems.append("dimension 'species' has no coordinate")
    for dim in _CATEGORICAL_DIMS:
        if dim in ds.dims and dim not in ds.coords:
            problems.append(f"dimension {dim!r} has no coordinate")
    for name in ("rho", "rho_edge"):
        if name in ds.coords and name in ds.dims:
            values = np.asarray(ds[name].values, dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size and (finite.min() < -1e-12 or finite.max() > 1.0 + 1e-12):
                problems.append(f"coordinate {name!r} is outside [0, 1]")
    for name in ("pitch", "pitch_edge"):
        if name in ds.coords and name in ds.dims:
            values = np.asarray(ds[name].values, dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size and (
                finite.min() < -1.0 - 1e-12 or finite.max() > 1.0 + 1e-12
            ):
                problems.append(f"coordinate {name!r} is outside [-1, 1]")
    known = {
        *_COORDINATE_UNITS,
        "species",
        "sample",
        *EVENT_DIMS,
        *_CATEGORICAL_DIMS,
        *_EDGE_UNITS,
    }
    unknown = {str(dim) for dim in ds.dims} - known
    if unknown:
        problems.append(f"unknown dimensions {sorted(unknown)}")
    return problems


def _check_attributes(
    ds: xr.Dataset, require_provenance: bool, spatial: tuple[str, ...]
) -> list[str]:
    """Check the global attributes: format, frame, species and provenance."""
    problems = []
    attrs = ds.attrs
    if attrs.get("Conventions") != FORMAT:
        problems.append(
            f"attribute Conventions is {attrs.get('Conventions')!r}, expected {FORMAT!r}"
        )
    if spatial != ("rho",) or "frame" in attrs or "frame_axes" in attrs:
        problems.extend(check_frame(attrs))
    if "species" in ds.dims:
        for key in ("mass", "charge"):
            value = np.atleast_1d(np.asarray(attrs.get(key, []), dtype=float))
            if value.size != ds.sizes["species"]:
                problems.append(
                    f"attribute {key} has {value.size} values for "
                    f"{ds.sizes['species']} species"
                )
    if require_provenance:
        for key in PROVENANCE:
            if not isinstance(attrs.get(key), str):
                problems.append(f"provenance attribute {key!r} is missing")
    return problems


def validate(ds: xr.Dataset, require_provenance: bool = True) -> list[str]:
    """Return what ``ds`` gets wrong against the output format.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to check.
    require_provenance : bool
        Whether the provenance attributes (:data:`PROVENANCE`) must be there; a
        snapshot in memory has none, a file always has them.

    Returns
    -------
    list of str
        One message per problem; empty when the dataset follows the format.
    """
    spatial = _spatial_dims(ds)
    problems = _check_attributes(ds, require_provenance, spatial) + _check_coordinates(
        ds
    )
    if "rho" in spatial and len(spatial) > 1:
        problems.append("spatial dims mix 'rho' with 'x', 'y' or 'z'")
    spaces = set()
    for name, variable in ds.data_vars.items():
        name = str(name)
        dims = tuple(str(dim) for dim in variable.dims)
        units = variable.attrs.get("units")
        if name == "f":
            expected = _FIXED_UNITS["f"]
            if units != expected:
                problems.append(f"{name}: units {units!r}, expected {expected!r}")
            if dims != ("rho", "energy", "pitch"):
                problems.append(
                    f"{name}: dims {dims} are not (rho, energy, pitch)-ordered"
                )
            var_spaces = tuple(dim for dim in dims if dim in spatial)
            if var_spaces:
                spaces.add(var_spaces)
            continue
        known = _kind(name)
        if known is None:
            if name.startswith(("flux_", "moment_", "e_field_", "b_field_")):
                problems.append(f"{name}: not a valid component name")
            elif units is None:
                problems.append(f"{name}: no units")
            elif name in _FIXED_UNITS and units != _FIXED_UNITS[name]:
                problems.append(
                    f"{name}: units {units!r}, expected {_FIXED_UNITS[name]!r}"
                )
            var_spaces = tuple(dim for dim in dims if dim in spatial)
            if var_spaces:
                spaces.add(var_spaces)
            continue
        kind, order = known
        expected = _expected_units(name, kind, order)
        if units != expected:
            problems.append(f"{name}: units {units!r}, expected {expected!r}")
        problems.extend(_check_leading(name, kind, dims, spatial))
        if kind != "sample":
            var_spaces = tuple(dim for dim in dims if dim in spatial)
            if var_spaces:
                spaces.add(var_spaces)
    if len(spaces) > 1:
        problems.append(f"the variables live on different grids: {sorted(spaces)}")
    return problems


def check(ds: xr.Dataset, require_provenance: bool = True) -> xr.Dataset:
    """Raise if ``ds`` does not follow the format, else return it.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to check.
    require_provenance : bool
        See :func:`validate`.

    Returns
    -------
    xarray.Dataset
        ``ds`` itself.

    Raises
    ------
    FormatError
        Listing every problem :func:`validate` found.
    """
    problems = validate(ds, require_provenance)
    if problems:
        raise FormatError(
            "the dataset does not follow the output format:\n- " + "\n- ".join(problems)
        )
    return ds


def _encodable(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``attrs`` with lists as arrays, the forms netCDF stores."""
    return {
        key: np.asarray(value) if isinstance(value, list | tuple) else value
        for key, value in attrs.items()
    }


@sp.profile("plasma_data.write", tags=PROFILE_TAGS)
def write(
    ds: xr.Dataset,
    path: str | Path,
    *,
    compress: float | Tolerance | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Check ``ds`` and write it to the netCDF file ``path``.

    Parameters
    ----------
    ds : xarray.Dataset
        A dataset in the format, with provenance.
    path : str or Path
        The file to write.
    compress : float, Tolerance or mapping, optional
        The largest error of the variables over ``t``, as a share of their range (of each
        species' own), or a mapping from variable names to errors
        (:mod:`plasma_data.compression`). By default everything is stored exactly.
    **kwargs
        Passed to ``xarray.Dataset.to_netcdf`` (``engine``, ``encoding``, ...). A variable
        with an error in ``compress`` cannot have an ``encoding``.

    Returns
    -------
    Path
        The path written.
    """
    check(ds)
    path = Path(path)
    out = ds.copy()
    out.attrs = _encodable(ds.attrs)
    if compress is not None:
        if kwargs.setdefault("engine", "h5netcdf") != "h5netcdf":
            raise ValueError("compressed files are written with engine='h5netcdf'")
        given = kwargs.get("encoding") or {}
        chosen = compression.chosen_tolerances(out, compress)
        both = sorted(set(given) & set(chosen))
        if both:
            raise ValueError(f"{both} are compressed, so they cannot have an encoding")
        out, encoding = compression.compress_parts(out, chosen)
        kwargs["encoding"] = {**encoding, **given}
    out.to_netcdf(path, **kwargs)
    return path


@sp.profile("plasma_data.read", tags=PROFILE_TAGS)
def read(path: str | Path, **kwargs: Any) -> xr.Dataset:
    """Read a dataset written by :func:`write`, decompress it and check it.

    Parameters
    ----------
    path : str or Path
        The netCDF file.
    **kwargs
        Passed to ``xarray.open_dataset``.

    Returns
    -------
    xarray.Dataset
        The dataset, loaded into memory; ``mass`` and ``charge`` as lists.
    """
    with compression.open_dataset(path, **kwargs) as opened:
        ds = opened.load()
    for key in ("mass", "charge"):
        if key in ds.attrs:
            ds.attrs[key] = np.atleast_1d(ds.attrs[key]).tolist()
    return check(ds)
