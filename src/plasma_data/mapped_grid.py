"""Fields and markers on structured mapped grids, as xarray/netCDF.

This is the output layout ``max-models-mapped-grid-1.0`` for models whose grid is a
logical product mapped to physical space, such as PolarFEEC's flux coordinates
``(rho, theta, zeta)`` on a torus or stellarator and Struphy's logical unit cube
``(eta1, eta2, eta3)``. It complements the Cartesian and cylindrical
:mod:`plasma_data.output` layout; :mod:`plasma_data.struphy` converts Struphy's
products to and from it.

**Dimensions and coordinates**

=============  ====================================================================
``t``          time of the record, s, increasing (optional)
``species``    species names (strings, optional)
``component``  vector components ``x``, ``y``, ``z`` or logical indices ``0``, ``1``, ``2`` (optional)
``rho``        radial flux label in ``[0, 1]``, dimensionless
``theta``      poloidal angle in rad, with ``period = 2*pi``
``theta_P``    PEST poloidal angle in rad, instead of ``theta``
``zeta``       toroidal angle in rad, with ``period = 2*pi/nfp`` (or ``2*pi``)
``eta1``       first logical coordinate of a mapped unit cube in ``[0, 1]``, dimensionless
``eta2``       second logical coordinate of a mapped unit cube in ``[0, 1]``, dimensionless
``eta3``       third logical coordinate of a mapped unit cube in ``[0, 1]``, dimensionless
``sample``     index of a marker sample (no coordinate values)
=============  ====================================================================

A dataset uses one of two logical coordinate families: an ordered subset of flux
coordinates ``(rho, theta, zeta)`` (or ``theta_P`` in place of ``theta``), or an ordered
subset of the logical unit-cube
coordinates ``(eta1, eta2, eta3)`` used by Struphy (each in ``[0, 1]``, no periods).
A 2-D polar disk has ``rho`` and ``theta``, a profile has ``rho`` alone. The two
families are never mixed. Every grid variable's dimensions follow the order
``(t, species, component, rho, theta, zeta)`` (``theta_P`` in place of ``theta`` on a
PEST grid) or ``(t, species, component, eta1, eta2, eta3)`` with the absent ones left
out. The mapped physical position is the
coordinates ``X``, ``Y`` and ``Z`` in metres over the dataset's spatial dimensions.
The number of field periods is the global attribute ``nfp``; the flux angle
coordinates carry their ``period`` in radians.

**Variables**

Grid variables carry ``units`` (use ``"1"`` for a dimensionless quantity), and may
carry ``label`` (mathtext) and ``long_name``. Vectors use the ``component`` dimension
with Cartesian components ``x``, ``y``, ``z``; integer components ``0``, ``1``, ``2``
are accepted for Struphy's basis components. Optional quadrature weights
``rho_weight``, ``theta_weight`` and ``zeta_weight`` have the units of their
coordinate's cell measure.

Marker samples are ``sample_<name>`` variables on ``(t, species, sample)`` (with the
leading dims optional): ``sample_id`` (padded with -1), ``sample_weight`` (particles
per marker), ``sample_vx``, ``sample_vy``, ``sample_vz`` (m/s) and positions in
Cartesian coordinates (``sample_x``, ``sample_y``, ``sample_z`` in m), flux
coordinates (``sample_rho`` dimensionless, ``sample_theta`` and ``sample_zeta`` in
rad) or logical unit-cube coordinates (``sample_eta1``, ``sample_eta2``,
``sample_eta3``, dimensionless).

The global ``Conventions`` attribute is :data:`MAPPED_GRID_FORMAT`; provenance uses
:func:`plasma_data.output.provenance`.

Examples
--------
>>> import numpy as np
>>> import plasma_data
>>> rho = np.linspace(0.0, 1.0, 3)
>>> theta = np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
>>> zeta = np.linspace(0.0, 2 * np.pi, 2, endpoint=False)
>>> r, t, z = np.meshgrid(rho, theta, zeta, indexing="ij")
>>> position = (5.0 * np.ones_like(r), r * np.cos(t), r * np.sin(t))
>>> ds = plasma_data.mapped_grid(
...     {
...         "mod_B": (
...             ("rho", "theta", "zeta"),
...             1.0 + 0.2 * r * np.cos(t),
...             {"label": r"$|B|$", "long_name": "magnetic field strength", "units": "T"},
...         )
...     },
...     rho=rho,
...     theta=theta,
...     zeta=zeta,
...     position=position,
...     nfp=1,
...     attrs=plasma_data.provenance("plasma-data"),
... )
>>> plasma_data.validate_mapped_grid(ds)
[]
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from plasma_data._common import FormatError
from plasma_data._lazy import lazy_module
from plasma_data.output import PROVENANCE

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "MAPPED_GRID_FORMAT",
    "MAPPED_LOGICAL",
    "MAPPED_SPATIAL",
    "POLOIDAL_DIMENSIONS",
    "check_mapped_grid",
    "mapped_grid",
    "mapped_marker_samples",
    "read_mapped_grid",
    "validate_mapped_grid",
    "write_mapped_grid",
]

#: The name and version of the layout, stored in the ``Conventions`` attribute.
MAPPED_GRID_FORMAT = "max-models-mapped-grid-1.0"

#: The flux-coordinate spatial dimensions of the layout, in their order.
MAPPED_SPATIAL = ("rho", "theta", "zeta")

#: The logical unit-cube spatial dimensions of Struphy, in their order.
MAPPED_LOGICAL = ("eta1", "eta2", "eta3")

#: The possible poloidal dimensions of a flux-coordinate grid: DESC's angle, or the PEST angle.
POLOIDAL_DIMENSIONS = ("theta", "theta_P")

#: The logical coordinate families, each in canonical spatial order.
_FAMILIES = (MAPPED_SPATIAL, MAPPED_LOGICAL)
_SPATIAL_NAMES = frozenset((*MAPPED_SPATIAL, *POLOIDAL_DIMENSIONS, *MAPPED_LOGICAL))

#: The canonical order of every grid variable's dimensions.
_CANONICAL = (
    "t",
    "species",
    "component",
    "rho",
    "theta",
    "theta_P",
    "zeta",
    *MAPPED_LOGICAL,
)

_COORDINATE_UNITS = {
    "t": "s",
    "rho": "1",
    "theta": "rad",
    "theta_P": "rad",
    "zeta": "rad",
    "eta1": "1",
    "eta2": "1",
    "eta3": "1",
}

_LABELS = {
    "t": ("time", r"$t$"),
    "rho": ("normalized toroidal flux radius", r"$\rho$"),
    "theta": ("poloidal angle", r"$\theta$"),
    "theta_P": ("PEST poloidal angle", r"$\theta_P$"),
    "zeta": ("toroidal angle", r"$\zeta$"),
    "eta1": ("logical coordinate 1", r"$\eta_1$"),
    "eta2": ("logical coordinate 2", r"$\eta_2$"),
    "eta3": ("logical coordinate 3", r"$\eta_3$"),
    "species": ("species", "species"),
    "component": ("component", "component"),
    "sample": ("marker", "marker"),
}

_WEIGHTS = {
    "rho_weight": ("rho", "1", "radial quadrature weight"),
    "theta_weight": ("theta", "rad", "poloidal quadrature weight"),
    "zeta_weight": ("zeta", "rad", "toroidal quadrature weight"),
}

_SAMPLE = re.compile(
    r"^sample_(?:(id|weight)|(v?)([xyz])|(rho|theta|zeta|eta1|eta2|eta3))$"
)
_SAMPLE_UNITS = {
    "sample_id": "1",
    "sample_weight": "1",
    "sample_x": "m",
    "sample_y": "m",
    "sample_z": "m",
    "sample_vx": "m/s",
    "sample_vy": "m/s",
    "sample_vz": "m/s",
    "sample_rho": "1",
    "sample_theta": "rad",
    "sample_zeta": "rad",
    "sample_eta1": "1",
    "sample_eta2": "1",
    "sample_eta3": "1",
}
_CARTESIAN = ("sample_x", "sample_y", "sample_z")
_LOGICAL = ("sample_rho", "sample_theta", "sample_zeta")
_LOGICAL_ETA = ("sample_eta1", "sample_eta2", "sample_eta3")
_POSITION_GROUPS = (
    (_CARTESIAN, "Cartesian"),
    (_LOGICAL, "logical"),
    (_LOGICAL_ETA, "logical eta"),
)
_VELOCITIES = ("sample_vx", "sample_vy", "sample_vz")
_COMPONENTS = (("x", "y", "z"), ("0", "1", "2"))


def _flux_dimensions(names: set[str]) -> tuple[str, ...]:
    """Return the flux coordinates present in ``names``, in their canonical order."""
    poloidal = [dim for dim in POLOIDAL_DIMENSIONS if dim in names]
    if len(poloidal) > 1:
        raise ValueError(
            "use either the poloidal dimension 'theta' or 'theta_P', not both"
        )
    poloidal_dim = poloidal[0] if poloidal else "theta"
    return tuple(dim for dim in ("rho", poloidal_dim, "zeta") if dim in names)


def _family_from_names(names: set[str]) -> tuple[str, ...]:
    """Return the single logical family present in ``names``, or ``()`` if none."""
    flux = _flux_dimensions(names)
    logical = tuple(dim for dim in MAPPED_LOGICAL if dim in names)
    if flux and logical:
        raise ValueError(
            "a mapped grid uses either flux coordinates "
            f"{MAPPED_SPATIAL} or logical coordinates {MAPPED_LOGICAL}, not both; "
            f"got {(*flux, *logical)}"
        )
    return flux or logical


def _poloidal_dimension(dims) -> str:
    """Return the poloidal dimension of ``dims``: ``theta_P`` if present, else ``theta``."""
    return "theta_P" if "theta_P" in dims else "theta"


def _spatial_dims(ds: xr.Dataset) -> tuple[str, ...]:
    """Return the dataset's spatial dimensions in their family's canonical order."""
    return _family_from_names({str(dim) for dim in ds.dims})


def _as_variable(spec: Any) -> tuple[tuple[str, ...], np.ndarray, dict[str, Any]]:
    """Return ``(dims, values, attrs)`` from a builder variable specification."""
    if isinstance(spec, xr.DataArray):
        return (
            tuple(str(dim) for dim in spec.dims),
            np.asarray(spec.values),
            dict(spec.attrs),
        )
    if not isinstance(spec, tuple) or len(spec) not in (2, 3):
        raise TypeError(
            "a variable is a DataArray, a (dims, values) pair or a "
            "(dims, values, attrs) triple"
        )
    dims = (spec[0],) if isinstance(spec[0], str) else tuple(spec[0])
    attrs = dict(spec[2]) if len(spec) == 3 else {}
    return tuple(str(dim) for dim in dims), np.asarray(spec[1]), attrs


def _spatial_shape(
    variables: Mapping[str, Any], coordinates: Mapping[str, Any]
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return the spatial dims used by the variables and their shape."""
    dims = {dim for spec in variables.values() for dim in _as_variable(spec)[0]}
    spatial = _family_from_names(dims | set(coordinates))
    missing = [dim for dim in spatial if dim not in coordinates]
    if missing:
        raise ValueError(f"no coordinate for spatial dimension(s) {missing}")
    shape = tuple(np.asarray(coordinates[dim]).size for dim in spatial)
    return spatial, shape


def _angle_period(angle: str, nfp: int | None) -> float:
    """Return the period of ``theta``, ``theta_P`` or ``zeta`` in radians."""
    if angle == "zeta" and nfp is not None:
        return 2 * np.pi / nfp
    return 2 * np.pi


def _sample_dims(ds: xr.Dataset, name: str, variable: Any) -> list[str]:
    """Check the dims of a marker sample variable and return the problems."""
    dims = tuple(str(dim) for dim in variable.dims)
    expected = tuple(dim for dim in ("t", "species") if dim in dims)
    if dims != (*expected, "sample"):
        return [f"{name}: dims {dims} are not (t, species, sample)-ordered"]
    if "species" in dims and "species" not in ds.coords:
        return [f"{name}: dimension 'species' has no coordinate"]
    return []


def _validate_markers(ds: xr.Dataset) -> list[str]:
    """Check the marker sample variables."""
    problems: list[str] = []
    samples = {
        str(name): variable
        for name, variable in ds.data_vars.items()
        if str(name).startswith("sample_")
    }
    if not samples:
        return problems
    for name, variable in samples.items():
        match = _SAMPLE.fullmatch(name)
        if match is None:
            problems.append(f"{name}: not a valid marker sample variable")
            continue
        expected_units = _SAMPLE_UNITS.get(name)
        units = variable.attrs.get("units")
        if expected_units is None:
            problems.append(f"{name}: not a valid marker sample variable")
        elif name.startswith("sample_v") and name[8:] in ("x", "y", "z"):
            if units not in ("m/s", "1"):
                problems.append(
                    f"{name}: units {units!r}, expected 'm/s' or '1' for code units"
                )
        elif units != expected_units:
            problems.append(f"{name}: units {units!r}, expected {expected_units!r}")
        if "sample" not in variable.dims:
            problems.append(f"{name}: dims {variable.dims} miss 'sample'")
        problems.extend(_sample_dims(ds, name, variable))
    present = set(samples)
    for group, label in _POSITION_GROUPS:
        chosen = [name for name in group if name in present]
        if chosen and len(chosen) != 3:
            missing = [name for name in group if name not in present]
            problems.append(f"marker {label} positions need {group}; missing {missing}")
    if not any(name in present for group, _ in _POSITION_GROUPS for name in group):
        problems.append("marker samples have no positions")
    velocities = [name for name in _VELOCITIES if name in present]
    if velocities and len(velocities) != 3:
        missing = [name for name in _VELOCITIES if name not in present]
        problems.append(f"marker velocities need {_VELOCITIES}; missing {missing}")
    return problems


def _check_coordinates(ds: xr.Dataset) -> list[str]:
    """Check the coordinate units and, for finite coordinates, their order."""
    problems: list[str] = []
    for dim, expected in _COORDINATE_UNITS.items():
        if dim not in ds.dims:
            continue
        if dim not in ds.coords:
            problems.append(f"dimension {dim!r} has no coordinate")
            continue
        if ds[dim].attrs.get("units") != expected:
            problems.append(
                f"coordinate {dim!r} has units {ds[dim].attrs.get('units')!r}, "
                f"expected {expected!r}"
            )
        values = np.asarray(ds[dim].values, dtype=float)
        if (
            np.all(np.isfinite(values))
            and values.size > 1
            and not np.all(np.diff(values) > 0)
        ):
            problems.append(f"coordinate {dim!r} is not increasing")
    return problems


def _validate_provenance(attrs: Mapping[str, Any]) -> list[str]:
    """Check the global provenance attributes."""
    return [
        f"provenance attribute {key!r} is missing"
        for key in PROVENANCE
        if not isinstance(attrs.get(key), str)
    ]


def _validate_angles(ds: xr.Dataset) -> list[str]:
    """Check the angle periods and the number of field periods."""
    problems: list[str] = []
    raw_nfp = ds.attrs.get("nfp")
    nfp: int | None = None
    if raw_nfp is not None:
        if isinstance(raw_nfp, bool) or not isinstance(raw_nfp, (int, np.integer)):
            problems.append(
                f"attribute nfp is {raw_nfp!r}, expected a positive integer"
            )
        elif int(raw_nfp) < 1:
            problems.append(
                f"attribute nfp is {raw_nfp!r}, expected a positive integer"
            )
        else:
            nfp = int(raw_nfp)
    for angle in ("theta", "theta_P", "zeta"):
        if angle not in ds.coords:
            continue
        if angle not in ds.dims and "period" not in ds[angle].attrs:
            continue
        expected = _angle_period(angle, nfp)
        period = ds[angle].attrs.get("period")
        if period is None:
            problems.append(f"coordinate {angle!r} has no numeric period")
            continue
        try:
            value = float(period)
        except (TypeError, ValueError):
            problems.append(f"coordinate {angle!r} has no numeric period")
            continue
        if not np.isclose(value, expected, rtol=0, atol=1e-12):
            problems.append(
                f"coordinate {angle!r} has period {value!r}, expected {expected!r}"
            )
    return problems


def validate_mapped_grid(ds: xr.Dataset, require_provenance: bool = True) -> list[str]:
    """Return what ``ds`` gets wrong against the mapped-grid layout.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to check.
    require_provenance : bool
        Whether the provenance attributes (:data:`~plasma_data.output.PROVENANCE`)
        must be there; a snapshot in memory has none, a file always has them.

    Returns
    -------
    list of str
        One message per problem; empty when the dataset follows the layout.
    """
    if not isinstance(ds, xr.Dataset):
        return ["not an xarray.Dataset"]
    problems: list[str] = []
    attrs = ds.attrs
    if attrs.get("Conventions") != MAPPED_GRID_FORMAT:
        problems.append(
            f"attribute Conventions is {attrs.get('Conventions')!r}, "
            f"expected {MAPPED_GRID_FORMAT!r}"
        )
    if require_provenance:
        problems.extend(_validate_provenance(attrs))

    if "theta" in ds.dims and "theta_P" in ds.dims:
        problems.append(
            "dimensions use both 'theta' and 'theta_P'; keep one poloidal angle"
        )
    allowed_dims = set(_CANONICAL) | {"sample"}
    unknown = {str(dim) for dim in ds.dims} - allowed_dims
    if unknown:
        problems.append(f"unknown dimensions {sorted(unknown)}")
    dim_names = {str(dim) for dim in ds.dims}
    flux_dims = [dim for dim in ("rho", "theta", "theta_P", "zeta") if dim in dim_names]
    logical_dims = [dim for dim in MAPPED_LOGICAL if dim in dim_names]
    if flux_dims and logical_dims:
        problems.append(
            "a mapped grid uses either flux coordinates "
            f"{MAPPED_SPATIAL} or logical coordinates {MAPPED_LOGICAL}, not both; "
            f"got {(*flux_dims, *logical_dims)}"
        )
    spatial = tuple(flux_dims or logical_dims)
    problems.extend(_check_coordinates(ds))
    for name in (*("rho", "theta", "zeta"), *MAPPED_LOGICAL):
        if name in ds.dims and name in ds.coords:
            values = np.asarray(ds[name].values, dtype=float)
            if name in ("rho", *MAPPED_LOGICAL) and (
                values.size == 0
                or np.nanmin(values) < -1e-12
                or np.nanmax(values) > 1 + 1e-12
            ):
                problems.append(f"coordinate {name!r} is outside [0, 1]")
    if "species" in ds.dims and "species" not in ds.coords:
        problems.append("dimension 'species' has no coordinate")
    if "component" in ds.dims:
        if "component" not in ds.coords:
            problems.append("dimension 'component' has no coordinate")
        else:
            values = tuple(str(value) for value in ds["component"].values)
            if values not in _COMPONENTS:
                problems.append(
                    f"coordinate 'component' is {values}, expected x, y, z or 0, 1, 2"
                )

    if spatial:
        for axis in "XYZ":
            if axis not in ds.coords:
                problems.append(f"mapped coordinate {axis!r} is missing")
                continue
            coordinate = ds[axis]
            if tuple(str(dim) for dim in coordinate.dims) != spatial:
                problems.append(
                    f"mapped coordinate {axis!r} has dims {coordinate.dims}, "
                    f"expected {spatial}"
                )
            if coordinate.attrs.get("units") != "m":
                problems.append(
                    f"mapped coordinate {axis!r} has units "
                    f"{coordinate.attrs.get('units')!r}, expected 'm'"
                )
    problems.extend(_validate_angles(ds))

    for name, variable in ds.coords.items():
        weight_name = str(name)
        if weight_name not in _WEIGHTS:
            continue
        dim, expected_units, _ = _WEIGHTS[weight_name]
        if variable.attrs.get("units") != expected_units:
            problems.append(
                f"{weight_name}: units {variable.attrs.get('units')!r}, "
                f"expected {expected_units!r}"
            )
        if tuple(str(dim_) for dim_ in variable.dims) != (dim,):
            problems.append(f"{weight_name}: dims {variable.dims}, expected ({dim!r},)")

    for name, variable in ds.data_vars.items():
        variable_name = str(name)
        if variable_name.startswith("sample_"):
            continue
        units = variable.attrs.get("units")
        if not isinstance(units, str) or not units:
            problems.append(f"{variable_name}: no units")
        dims = tuple(str(dim) for dim in variable.dims)
        if "sample" in dims:
            problems.append(f"{variable_name}: unexpected 'sample' dimension")
        unknown_dims = [dim for dim in dims if dim not in _CANONICAL]
        if unknown_dims:
            problems.append(f"{variable_name}: unknown dimensions {unknown_dims}")
            continue
        if set(dims) & _SPATIAL_NAMES and not set(dims) <= set(
            (*_CANONICAL[:3], *spatial)
        ):
            problems.append(
                f"{variable_name}: spatial dims {dims} are not a subset of {spatial}"
            )
        if dims != tuple(dim for dim in _CANONICAL if dim in dims):
            poloidal = _poloidal_dimension(ds.dims)
            problems.append(
                f"{variable_name}: dims {dims} are not in the order "
                f"(t, species, component, rho, {poloidal}, zeta) or "
                "(t, species, component, eta1, eta2, eta3)"
            )
    problems.extend(_validate_markers(ds))
    return problems


def check_mapped_grid(ds: xr.Dataset, require_provenance: bool = True) -> xr.Dataset:
    """Raise if ``ds`` does not follow the mapped-grid layout, else return it.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to check.
    require_provenance : bool
        See :func:`validate_mapped_grid`.

    Returns
    -------
    xarray.Dataset
        ``ds`` itself.

    Raises
    ------
    FormatError
        Listing every problem :func:`validate_mapped_grid` found.
    """
    problems = validate_mapped_grid(ds, require_provenance)
    if problems:
        raise FormatError(
            "the dataset does not follow the mapped-grid layout:\n- "
            + "\n- ".join(problems)
        )
    return ds


def mapped_grid(
    variables: Mapping[str, Any],
    *,
    t: Any = None,
    species: Sequence[str] | None = None,
    rho: Any = None,
    theta: Any = None,
    zeta: Any = None,
    eta1: Any = None,
    eta2: Any = None,
    eta3: Any = None,
    position: Any = None,
    nfp: int | None = None,
    weights: Mapping[str, Any] | None = None,
    samples: xr.Dataset | None = None,
    component: Sequence[str | int] = ("x", "y", "z"),
    attrs: Mapping[str, Any] | None = None,
    theta_P: Any = None,
) -> xr.Dataset:
    """Build a Dataset in the mapped-grid layout and check it.

    Parameters
    ----------
    variables : mapping of str to DataArray or tuple
        The grid variables: a DataArray, or ``(dims, values)``, or
        ``(dims, values, attrs)``. Dims follow ``(t, species, component, rho,
        theta, zeta)`` or ``(t, species, component, eta1, eta2, eta3)`` with
        absent ones left out; on a PEST grid ``theta_P`` takes the place of ``theta``.
    t : array_like, optional
        The time coordinate in s, when a variable has the ``t`` dimension.
    species : sequence of str, optional
        The species labels, when a variable has the ``species`` dimension.
    rho, theta, zeta : array_like, optional
        Flux coordinates in use: ``rho`` in ``[0, 1]``, the angles in rad. Each
        spatial dim used by a variable needs its coordinate. Do not mix with
        ``eta1``, ``eta2``, ``eta3``.
    theta_P : array_like, optional
        The PEST poloidal angles in rad, for a grid whose poloidal dimension is
        ``theta_P``; use it instead of ``theta``.
    eta1, eta2, eta3 : array_like, optional
        Logical unit-cube coordinates (Struphy's convention), each in ``[0, 1]``
        and dimensionless. Each spatial dim used by a variable needs its
        coordinate. Do not mix with ``rho``, ``theta``, ``zeta``.
    position : sequence of three array_like, optional
        The Cartesian position ``(X, Y, Z)`` in m over all spatial dims, in the
        order of the spatial dims in use (``rho, theta`` or ``rho, theta_P``,
        ``zeta`` or ``eta1, eta2, eta3``).
    nfp : int, optional
        The number of field periods, stored as the attribute ``nfp``; it sets the
        period of ``zeta`` to ``2*pi/nfp``.
    weights : mapping of str to array_like, optional
        Quadrature weights ``rho_weight``, ``theta_weight``, ``zeta_weight`` (1-D
        over their coordinate).
    samples : xarray.Dataset, optional
        Marker sample variables such as those from :func:`mapped_marker_samples`.
    component : sequence of str or int, optional
        The three component coordinate values: default ``("x", "y", "z")`` or
        Struphy's ``(0, 1, 2)``.
    attrs : mapping, optional
        Global attributes; ``Conventions``, ``nfp`` and the defaults are set here.

    Returns
    -------
    xarray.Dataset
        The dataset, checked with :func:`validate_mapped_grid` with provenance
        required when the global attributes carry :data:`PROVENANCE`.

    Raises
    ------
    ValueError
        If a coordinate is missing or the dataset does not follow the layout.
    """
    if theta is not None and theta_P is not None:
        raise ValueError("pass either theta or theta_P, not both")
    supplied = [("rho", rho)]
    if theta_P is not None:
        supplied.append(("theta_P", theta_P))
    else:
        supplied.append(("theta", theta))
    supplied.append(("zeta", zeta))
    supplied.extend((("eta1", eta1), ("eta2", eta2), ("eta3", eta3)))
    coords_supplied = {
        name: np.asarray(value, dtype=float)
        for name, value in supplied
        if value is not None
    }
    spatial, shape = _spatial_shape(variables, coords_supplied)
    if spatial and position is None:
        raise ValueError("position (X, Y, Z) is required when spatial dims are used")
    if not spatial and position is not None:
        raise ValueError("position is not used without spatial dims")
    used_dims = {dim for spec in variables.values() for dim in _as_variable(spec)[0]}

    coords: dict[str, Any] = {}
    data: dict[str, Any] = {}
    if "t" in used_dims:
        if t is None:
            raise ValueError("t is required when a variable has the 't' dimension")
        coords["t"] = (
            "t",
            np.asarray(t, dtype=float),
            {
                "units": "s",
                "long_name": _LABELS["t"][0],
                "label": _LABELS["t"][1],
            },
        )
    if "species" in used_dims:
        if species is None:
            raise ValueError(
                "species is required when a variable has the 'species' dimension"
            )
        coords["species"] = ("species", [str(value) for value in species])
    if "component" in used_dims:
        raw = list(component)
        component_values: list[Any]
        if all(
            isinstance(value, (int, np.integer)) and not isinstance(value, bool)
            for value in raw
        ):
            component_values = [int(value) for value in raw]
        else:
            component_values = [str(value) for value in raw]
        coords["component"] = ("component", component_values)

    for dim, values in coords_supplied.items():
        defaults: dict[str, Any] = {
            "units": _COORDINATE_UNITS[dim],
            "long_name": _LABELS[dim][0],
            "label": _LABELS[dim][1],
        }
        if dim in ("theta", "theta_P", "zeta"):
            defaults["period"] = _angle_period(dim, nfp)
        coords[dim] = (dim, values, defaults)

    if spatial:
        if position is None:
            raise ValueError(
                "position (X, Y, Z) is required when spatial dims are used"
            )
        if isinstance(position, Mapping):
            if set(position) != set("XYZ"):
                raise ValueError(
                    "position must be (X, Y, Z) or a mapping of X, Y and Z"
                )
            xyz = [np.asarray(position[axis], dtype=float) for axis in "XYZ"]
        else:
            try:
                values = list(position)
            except TypeError:
                values = []
            if len(values) != 3:
                raise ValueError(
                    "position must be (X, Y, Z) or a mapping of X, Y and Z"
                )
            xyz = [np.asarray(value, dtype=float) for value in values]
        for axis, values in zip("XYZ", xyz, strict=True):
            if values.shape != shape:
                raise ValueError(
                    f"position {axis} has shape {values.shape}, expected {shape}"
                )
            coords[axis] = (
                spatial,
                values,
                {"units": "m", "label": f"${axis}$", "long_name": axis},
            )

    for name, spec in variables.items():
        dims, values, var_attrs = _as_variable(spec)
        data[str(name)] = (dims, values, var_attrs)

    for name, values in (weights or {}).items():
        if name not in _WEIGHTS:
            raise ValueError(
                f"unknown weight {name!r}; expected one of {list(_WEIGHTS)}"
            )
        dim, units, long_name = _WEIGHTS[name]
        if dim not in spatial:
            raise ValueError(f"weight {name!r} needs the dimension {dim!r}")
        values = np.asarray(values, dtype=float)
        if values.shape != (np.asarray(coords_supplied[dim]).size,):
            raise ValueError(
                f"weight {name!r} has shape {values.shape}, "
                f"expected ({np.asarray(coords_supplied[dim]).size},)"
            )
        coords[name] = (dim, values, {"units": units, "long_name": long_name})

    ds = xr.Dataset(data, coords=coords)
    if samples is not None:
        ds = ds.merge(samples, join="outer")
    global_attrs = dict(attrs or {})
    global_attrs.setdefault("Conventions", MAPPED_GRID_FORMAT)
    if nfp is not None:
        global_attrs["nfp"] = int(nfp)
    ds.attrs = global_attrs
    require_provenance = all(key in global_attrs for key in PROVENANCE)
    return check_mapped_grid(ds, require_provenance=require_provenance)


def mapped_marker_samples(
    ids: Any,
    positions: Any,
    velocities: Any,
    weights: Any,
    *,
    coordinates: Sequence[str] = ("x", "y", "z"),
    num_samples: int | None = None,
) -> xr.Dataset:
    """Return markers as the layout's ``sample_*`` variables over ``sample``.

    Parameters
    ----------
    ids : array_like or None
        Marker ids, ``(n,)``; ``None`` omits ``sample_id``.
    positions : array_like
        ``(ndim, n)`` positions: Cartesian ``(x, y, z)`` in m, flux
        ``(rho, theta, zeta)`` with angles in rad, or logical unit-cube
        ``(eta1, eta2, eta3)`` dimensionless.
    velocities : array_like
        ``(nvel, n)`` Cartesian velocities in m/s: ``sample_vx``, ...
    weights : array_like
        ``(n,)`` physical particles per marker.
    coordinates : sequence of str, optional
        ``("x", "y", "z")`` for Cartesian positions (default),
        ``("rho", "theta", "zeta")`` for flux coordinates or
        ``("eta1", "eta2", "eta3")`` for logical unit-cube coordinates.
    num_samples : int, optional
        The length of the ``sample`` dim (default ``n``); markers past ``num_samples``
        are dropped, missing ones padded with ``sample_id = -1`` and NaN.

    Returns
    -------
    xarray.Dataset
        The sample variables with their units and no attributes.
    """
    names = tuple(coordinates)
    if names not in (
        ("x", "y", "z"),
        ("rho", "theta", "zeta"),
        ("eta1", "eta2", "eta3"),
    ):
        raise ValueError(
            "coordinates must be ('x', 'y', 'z'), ('rho', 'theta', 'zeta') or "
            f"('eta1', 'eta2', 'eta3'), got {names}"
        )
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    velocities = np.atleast_2d(np.asarray(velocities, dtype=float))
    weights = np.asarray(weights, dtype=float).reshape(1, -1)
    if positions.shape[0] != len(names):
        raise ValueError(
            f"positions need {len(names)} rows for {names}, got {positions.shape[0]}"
        )
    if velocities.shape[0] > 3:
        raise ValueError(f"velocities have {velocities.shape[0]} rows, at most 3")
    count = weights.shape[1]
    if positions.shape[1] != count or velocities.shape[1] != count:
        raise ValueError("positions, velocities and weights need the same length")
    size = count if num_samples is None else int(num_samples)
    if size < 0:
        raise ValueError(f"num_samples is {size}, expected non-negative")
    kept = min(count, size)
    table = np.full((positions.shape[0] + velocities.shape[0] + 1, size), np.nan)
    table[:, :kept] = np.vstack([positions, velocities, weights])[:, :kept]
    variables: dict[str, Any] = {}
    if ids is not None:
        padded = np.full(size, -1, dtype=np.int64)
        padded[:kept] = np.asarray(ids, dtype=np.int64).reshape(-1)[:kept]
        variables["sample_id"] = ("sample", padded, {"units": "1"})
    for row, name in enumerate(names):
        variable = f"sample_{name}"
        variables[variable] = (
            "sample",
            table[row],
            {"units": _SAMPLE_UNITS[variable]},
        )
    for row in range(velocities.shape[0]):
        variable = f"sample_v{'xyz'[row]}"
        variables[variable] = (
            "sample",
            table[positions.shape[0] + row],
            {"units": "m/s"},
        )
    variables["sample_weight"] = (
        "sample",
        table[-1],
        {"units": "1"},
    )
    return xr.Dataset(variables)


def _encodable(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``attrs`` with lists as arrays, the forms netCDF stores."""
    return {
        key: np.asarray(value) if isinstance(value, list | tuple) else value
        for key, value in attrs.items()
    }


#: Characters netCDF allows in a variable name without escaping (letters, digits and these).
_NETCDF_SAFE = re.compile(r"[^A-Za-z0-9_.+-]")


def _netcdf_names(ds: xr.Dataset) -> tuple[dict[str, str], dict[str, str]]:
    """Return the ``(old, new)`` and ``(new, old)`` maps for netCDF-safe variable names.

    Names netCDF rejects, such as DESC's ``"|B|"``, are replaced in order; the mapping is
    stored in the file's global attributes and undone by :func:`read_mapped_grid`.
    """
    taken = {str(name) for name in (*ds.coords, *ds.data_vars, *ds.dims)}
    rename: dict[str, str] = {}
    restore: dict[str, str] = {}
    for name in ds.data_vars:
        text = str(name)
        if _NETCDF_SAFE.search(text) is None:
            continue
        safe = _NETCDF_SAFE.sub("_", text)
        candidate = safe
        index = 1
        while candidate in taken:
            candidate = f"{safe}_{index}"
            index += 1
        taken.add(candidate)
        rename[text] = candidate
        restore[candidate] = text
    return rename, restore


def write_mapped_grid(ds: xr.Dataset, path: str | Path, **kwargs: Any) -> Path:
    """Check ``ds`` and write it to the netCDF file ``path``.

    Parameters
    ----------
    ds : xarray.Dataset
        A dataset in the mapped-grid layout, with provenance.
    path : str or Path
        The file to write.
    **kwargs
        Passed to ``xarray.Dataset.to_netcdf``.

    Returns
    -------
    Path
        The path written.
    """
    check_mapped_grid(ds)
    path = Path(path)
    out = ds.copy()
    out.attrs = _encodable(ds.attrs)
    rename, restore = _netcdf_names(out)
    if rename:
        out = out.rename(rename)
        out.attrs["_mapped_grid_names"] = json.dumps(restore, sort_keys=True)
    out.to_netcdf(path, **kwargs)
    return path


def read_mapped_grid(path: str | Path, **kwargs: Any) -> xr.Dataset:
    """Read a dataset written by :func:`write_mapped_grid` and check it.

    Parameters
    ----------
    path : str or Path
        The netCDF file.
    **kwargs
        Passed to ``xarray.open_dataset``.

    Returns
    -------
    xarray.Dataset
        The dataset, loaded into memory.
    """
    with xr.open_dataset(path, **kwargs) as opened:
        ds = opened.load()
    names = ds.attrs.pop("_mapped_grid_names", None)
    if isinstance(names, str):
        restore = json.loads(names)
        ds = ds.rename({safe: original for safe, original in restore.items()})
    return check_mapped_grid(ds)
