r"""Read PolarFEEC's evaluation Datasets into the mapped-grid layout.

`PolarFEEC.jl <https://gitlab.mpcdf.mpg.de/polarplasma/polarfeec.jl>`_ and its Python
wrapper ``polarfeec`` evaluate an equilibrium (``Equilibrium.evaluate(...)``) or a FEEC
form element (``polarfeec.evaluate(...)``) on a logical flux-coordinate grid into an
``xarray.Dataset`` with the dimensions ``rho``, ``theta`` and ``zeta`` (or a subset),
Cartesian vectors along ``component``, the mapped coordinates ``X``, ``Y`` and ``Z``,
the angle periods and the number of field periods ``nfp``.
:func:`from_polarfeec` returns the same data in plasma-data's mapped-grid layout
(:data:`~plasma_data.mapped_grid.MAPPED_GRID_FORMAT`):

* the dimensions, values, labels and long names stay as they are; variables are put in
  the layout's dimension order;
* the coordinates ``rho`` (dimensionless), ``theta`` and ``zeta`` (rad) get their
  ``units`` and periods, and ``X``, ``Y`` and ``Z`` their units in metres;
* every variable carries ``units``, keeping the units PolarFEEC gave it and filling the
  known quantities that lack them (``B`` and ``mod_B`` in T, ``iota`` dimensionless, ``p``
  in Pa, ``Phi`` and ``chi`` in Wb); unknown quantities are dimensionless unless given in
  ``units``;
* the global attributes carry the layout's ``Conventions`` attribute, ``nfp`` and the
  provenance of ``polarfeec``.

PolarFEEC itself is not needed. Datasets already in the mapped-grid layout come back
unchanged.

Examples
--------
>>> import plasma_data
>>> ds = plasma_data.from_polarfeec(eq.evaluate(rho=11, theta=32, zeta=24))
>>> ds.mod_B.plasma.plot.slice(coords="physical", plane="RZ", zeta=0.0)
>>> plasma_data.validate_mapped_grid(ds)
[]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from plasma_data._lazy import lazy_module
from plasma_data.mapped_grid import MAPPED_GRID_FORMAT, check_mapped_grid
from plasma_data.output import provenance

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["from_polarfeec", "is_polarfeec"]

#: The logical dimensions of PolarFEEC's evaluation grid, in the layout's order.
POLARFEEC_DIMS = ("rho", "theta", "zeta")

_CANONICAL = ("t", "species", "component", *POLARFEEC_DIMS)

_LABELS = {
    "rho": ("normalized toroidal flux radius", r"$\rho$"),
    "theta": ("poloidal angle", r"$\theta$"),
    "zeta": ("toroidal angle", r"$\zeta$"),
    "X": ("X", r"$X$"),
    "Y": ("Y", r"$Y$"),
    "Z": ("Z", r"$Z$"),
}

#: Units of PolarFEEC's quantities in SI; unknown quantities are dimensionless unless
#: given.
_UNITS = {
    "B": "T",
    "mod_B": "T",
    "iota": "1",
    "p": "Pa",
    "Phi": "Wb",
    "chi": "Wb",
}


def is_polarfeec(data: xr.DataArray | xr.Dataset) -> bool:
    """Whether ``data`` is in PolarFEEC's evaluation layout.

    That is a PolarFEEC evaluation Dataset (or one of its variables): the flux
    coordinates ``rho``, ``theta`` or ``zeta``, the mapped coordinates ``X``, ``Y``
    and ``Z``, and the number of field periods ``nfp`` (on the Dataset or its
    variables), or a mapped-grid Dataset whose provenance names ``polarfeec``.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The data.

    Returns
    -------
    bool
        ``True`` for PolarFEEC's evaluation data, ``False`` otherwise.
    """
    if not isinstance(data, xr.Dataset | xr.DataArray):
        return False
    conventions = data.attrs.get("Conventions")
    if conventions is not None:
        return (
            conventions == MAPPED_GRID_FORMAT and data.attrs.get("code") == "polarfeec"
        )
    dims = {str(dim) for dim in data.dims}
    if not any(dim in dims for dim in POLARFEEC_DIMS):
        return False
    if not all(axis in data.coords for axis in "XYZ"):
        return False
    if "nfp" in data.attrs:
        return True
    if isinstance(data, xr.Dataset):
        return any("nfp" in variable.attrs for variable in data.data_vars.values())
    return False


def _nfp(ds: xr.Dataset, nfp: int | None) -> int | None:
    """Return the number of field periods: given, or PolarFEEC's attribute or period."""
    if nfp is not None:
        return int(nfp)
    raw = ds.attrs.get("nfp")
    if raw is None:
        for variable in ds.variables.values():
            raw = variable.attrs.get("nfp")
            if raw is not None:
                break
    if raw is not None:
        return int(raw)
    if "zeta" in ds.coords and ds["zeta"].ndim == 1:
        period = ds["zeta"].attrs.get("period")
        if period is not None:
            try:
                periods = 2 * np.pi / float(period)
            except (TypeError, ValueError):
                periods = 0.0
            if periods >= 1.0 - 1e-9 and np.isclose(periods, round(periods), atol=1e-9):
                return int(round(periods))
    return None


def _angle_period(angle: str, nfp: int | None) -> float:
    """Return the period of ``theta`` or ``zeta`` in radians."""
    if angle == "zeta" and nfp is not None:
        return 2 * np.pi / nfp
    return 2 * np.pi


def _units_of(name: str, attrs: Mapping[str, Any], given: Mapping[str, str]) -> str:
    """Return the units of a mapped-grid variable from PolarFEEC's output."""
    if name in given:
        return str(given[name])
    units = attrs.get("units")
    if isinstance(units, str) and units:
        return units
    return _UNITS.get(name, "1")


def _convert(
    ds: xr.Dataset,
    *,
    nfp: int | None,
    attrs: Mapping[str, Any] | None,
    units: Mapping[str, str] | None,
) -> xr.Dataset:
    """Convert a PolarFEEC evaluation Dataset to the mapped-grid layout."""
    original_attrs = dict(ds.attrs)
    given_units = dict(units or {})
    nfp = _nfp(ds, nfp)
    dims = tuple(str(dim) for dim in ds.dims)
    spatial = tuple(dim for dim in POLARFEEC_DIMS if dim in dims)
    if not spatial:
        raise ValueError(
            "PolarFEEC evaluation data needs at least one of the flux-coordinate "
            f"dimensions rho, theta and zeta; got dims {dims}"
        )

    # The mapped position may be coordinates (as polarfeec writes them) or variables.
    position = {}
    for axis in "XYZ":
        if axis in ds.coords:
            position[axis] = ds.coords[axis]
        elif axis in ds.data_vars and tuple(str(d) for d in ds[axis].dims) == spatial:
            position[axis] = ds[axis]
    missing = [axis for axis in "XYZ" if axis not in position]
    if missing:
        raise ValueError(
            "PolarFEEC data with flux-coordinate dimensions needs its mapped "
            f"coordinates X, Y and Z; missing {missing}"
        )
    for axis, coordinate in position.items():
        coordinate_dims = tuple(str(dim) for dim in coordinate.dims)
        if coordinate_dims != spatial:
            raise ValueError(
                f"mapped coordinate {axis!r} has dims {coordinate.dims}, "
                f"expected {spatial}"
            )

    coords: dict[str, Any] = {}
    for name, coordinate in ds.coords.items():
        coordinate_name = str(name)
        if coordinate_name in position:
            continue
        coordinate_attrs = dict(coordinate.attrs)
        coordinate_dims = tuple(str(dim) for dim in coordinate.dims)
        values = np.asarray(coordinate.values)
        if coordinate_name == "component":
            values = np.asarray([str(value).lower() for value in values])
        elif coordinate_name in POLARFEEC_DIMS:
            long_name, label = _LABELS[coordinate_name]
            coordinate_attrs.setdefault(
                "units", "1" if coordinate_name == "rho" else "rad"
            )
            coordinate_attrs.setdefault("long_name", long_name)
            coordinate_attrs.setdefault("label", label)
            if coordinate_name in ("theta", "zeta"):
                coordinate_attrs["period"] = _angle_period(coordinate_name, nfp)
        elif coordinate_name == "t":
            coordinate_attrs.setdefault("units", "s")
        coords[coordinate_name] = (coordinate_dims, values, coordinate_attrs)

    for axis, coordinate in position.items():
        coordinate_attrs = dict(coordinate.attrs)
        long_name, label = _LABELS[axis]
        coordinate_attrs.setdefault("units", "m")
        coordinate_attrs.setdefault("long_name", long_name)
        coordinate_attrs.setdefault("label", label)
        coords[axis] = (spatial, np.asarray(coordinate.values), coordinate_attrs)

    if "component" in dims and "component" not in coords:
        coords["component"] = ("component", ["x", "y", "z"], {})

    variables: dict[str, Any] = {}
    for name, variable in ds.data_vars.items():
        variable_name = str(name)
        if variable_name in position:
            continue
        variable_attrs = dict(variable.attrs)
        variable_attrs["units"] = _units_of(variable_name, variable_attrs, given_units)
        if nfp is not None:
            variable_attrs.setdefault("nfp", int(nfp))
        variable_dims = tuple(str(dim) for dim in variable.dims)
        known = tuple(dim for dim in _CANONICAL if dim in variable_dims)
        rest = tuple(dim for dim in variable_dims if dim not in known)
        values = np.asarray(variable.values)
        if rest or variable_dims != known:
            order = (*known, *rest)
            values = values.transpose([variable_dims.index(dim) for dim in order])
            variable_dims = order
        variables[variable_name] = (variable_dims, values, variable_attrs)

    converted = xr.Dataset(variables, coords=coords)
    global_attrs = original_attrs
    for key, value in provenance("polarfeec").items():
        global_attrs.setdefault(key, value)
    if attrs is not None:
        global_attrs.update(attrs)
    global_attrs["Conventions"] = MAPPED_GRID_FORMAT
    if nfp is not None:
        global_attrs["nfp"] = int(nfp)
    converted.attrs = global_attrs
    return converted


def from_polarfeec(
    data: xr.DataArray | xr.Dataset,
    *,
    nfp: int | None = None,
    attrs: Mapping[str, Any] | None = None,
    units: Mapping[str, str] | None = None,
) -> xr.DataArray | xr.Dataset:
    """Return PolarFEEC's evaluation data in the mapped-grid layout.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        A Dataset from ``polarfeec``'s ``Equilibrium.evaluate(...)`` or
        ``polarfeec.evaluate(...)`` (also after ``to_netcdf`` and ``open_dataset``), or
        one of its variables. Data already in the mapped-grid layout comes back
        unchanged.
    nfp : int, optional
        The number of field periods. Default: the ``nfp`` attribute of the Dataset or
        its variables, else the period of ``zeta``.
    attrs : mapping, optional
        Global attributes to override the defaults (the provenance attributes are
        filled for the ``polarfeec`` distribution).
    units : mapping of str to str, optional
        Units of variables whose PolarFEEC output has none, overriding the built-in
        table and the dimensionless default ``"1"``.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The same data in the mapped-grid layout
        (:data:`~plasma_data.mapped_grid.MAPPED_GRID_FORMAT`): dims ``rho``,
        ``theta``, ``zeta`` and ``component``, the mapped coordinates ``X``, ``Y`` and
        ``Z``, the angle periods and ``nfp``, labels and units on every variable. A
        Dataset is checked with
        :func:`~plasma_data.mapped_grid.check_mapped_grid`.

    Raises
    ------
    FormatError
        If the converted Dataset does not follow the mapped-grid layout.
    ValueError
        If the data has none of the flux-coordinate dimensions, or has flux-coordinate
        dimensions without the mapped coordinates ``X``, ``Y`` and ``Z``.

    Examples
    --------
    >>> import plasma_data
    >>> ds = plasma_data.from_polarfeec(eq.evaluate("mod_B", rho=11, theta=32, zeta=24))
    >>> plasma_data.validate_mapped_grid(ds)
    []
    """
    if isinstance(data, xr.DataArray):
        name = data.name if data.name is not None else "__polarfeec_value__"
        ds = data.to_dataset(name=name)
        if ds.attrs.get("Conventions") == MAPPED_GRID_FORMAT:
            return ds[name].rename(data.name)
        converted = check_mapped_grid(_convert(ds, nfp=nfp, attrs=attrs, units=units))
        return converted[name].rename(data.name)
    if not isinstance(data, xr.Dataset):
        raise TypeError("from_polarfeec takes an xarray.Dataset or xarray.DataArray")
    if data.attrs.get("Conventions") == MAPPED_GRID_FORMAT:
        return data.copy()
    return check_mapped_grid(_convert(data, nfp=nfp, attrs=attrs, units=units))
