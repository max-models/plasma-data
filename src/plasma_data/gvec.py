r"""Read GVEC's evaluation Datasets into the mapped-grid layout.

`GVEC <https://gvec.readthedocs.io>`_ evaluates an equilibrium into ``xarray`` Datasets
(``state.evaluate(...)``, ``state.evaluate_sfl(...)`` and ``gvec.Evaluations``) with the
dimensions ``rad``, ``pol``, ``tor``, the flux coordinates ``rho``, ``theta`` (or
``theta_B``, ``theta_P``) and ``zeta`` (or ``zeta_B``) over them, vectors along ``xyz``,
the position as the variable ``pos`` and LaTeX ``symbol`` attributes.
:func:`from_gvec` returns the same data in the mapped-grid layout
(:data:`~plasma_data.mapped_grid.MAPPED_GRID_FORMAT`):

* the dimensions are ``rho``, ``theta``, ``zeta`` (an ordered subset) and, for vectors,
  ``component``; the chosen poloidal and toroidal coordinates become ``theta`` and
  ``zeta``, with their original names recorded in the ``gvec_angle`` attributes;
* ``pos`` becomes the mapped coordinates ``X``, ``Y``, ``Z`` in metres;
* the angles carry ``period`` attributes, ``nfp`` goes into the global attributes, and
  ``xyz`` becomes ``component``;
* each ``symbol`` becomes a ``label`` (mathtext, without ``\\left``/``\\right``);
* GVEC's quadrature weights become ``rho_weight``, ``theta_weight`` and ``zeta_weight``
  (the toroidal one divided by ``nfp``, so it covers the sampled grid, one field period);
* variables carry the ``units`` the layout requires: units already on a variable are
  kept, known GVEC quantities get theirs (T for ``mod_B``/``B``, m for ``X1``/``X2``,
  Pa for ``p``, 1 for ``iota`` and ``N_FP``, ...), and the rest are dimensionless
  unless given in ``units``;
* the provenance attributes are filled from the ``gvec`` distribution (overridden by
  ``attrs``).

GVEC itself is not needed. Geometry from a GVEC hmap other than the cylindrical one is
already in ``pos``, so the conversion does not depend on the map choice.

Examples
--------
>>> import plasma_data
>>> ev = plasma_data.from_gvec(
...     state.evaluate("mod_B", "pos", "iota", "N_FP", rho=11, theta=32, zeta=24)
... )
>>> plasma_data.validate_mapped_grid(ev)
[]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from plasma_data._lazy import lazy_module
from plasma_data.mapped_grid import (
    MAPPED_GRID_FORMAT,
    MAPPED_SPATIAL,
    check_mapped_grid,
)
from plasma_data.output import provenance

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["GVEC_DIMS", "from_gvec", "is_gvec"]

#: GVEC's evaluation dimensions.
GVEC_DIMS = ("rad", "pol", "tor")

#: For each GVEC dimension, the 1-D coordinates that can name it, in order of preference.
GVEC_AXES = {
    "rad": ("rho",),
    "pol": ("theta_B", "theta_P", "theta"),
    "tor": ("zeta_B", "zeta"),
}

#: GVEC's grid variables; they become coordinates of the mapped grid.
_GRID_VARIABLES = ("X1", "X2", "theta_P", "theta", "zeta", "theta_B", "zeta_B")

#: GVEC's quadrature weights and the mapped-grid weights they become.
_WEIGHTS = (
    ("rad_weight", "rho_weight", "rho"),
    ("pol_weight", "theta_weight", "theta"),
    ("tor_weight", "zeta_weight", "zeta"),
)
_WEIGHT_UNITS = {"rho_weight": "1", "theta_weight": "rad", "zeta_weight": "rad"}
_WEIGHT_LONG_NAMES = {
    "rho_weight": "radial quadrature weight",
    "theta_weight": "poloidal quadrature weight",
    "zeta_weight": "toroidal quadrature weight",
}

#: Units of GVEC quantities in SI; unknown quantities are dimensionless unless given.
_UNITS = {
    "B": "T",
    "b": "T",
    "mod_B": "T",
    "E": "V/m",
    "X1": "m",
    "X2": "m",
    "Jac": "m^3",
    "iota": "1",
    "N_FP": "1",
    "p": "Pa",
    "pressure": "Pa",
    "Phi": "Wb",
    "Phi_edge": "Wb",
    "chi": "Wb",
    "I_tor": "A",
    "theta": "rad",
    "theta_B": "rad",
    "theta_P": "rad",
    "gvec_theta": "rad",
    "zeta": "rad",
    "zeta_B": "rad",
    "gvec_zeta": "rad",
}

_CANONICAL = ("t", "species", "component", "rho", "theta", "zeta")


def _label(symbol: str) -> str:
    """Return a GVEC ``symbol`` as a mathtext label that Matplotlib and VTK render."""
    for sizing in (r"\left", r"\right"):
        symbol = symbol.replace(sizing, "")
    return "$" + symbol.replace(r"\text{", r"\mathrm{") + "$"


def is_gvec(data: xr.DataArray | xr.Dataset) -> bool:
    """Whether ``data`` is in GVEC's evaluation layout.

    That is a ``rad``, ``pol`` or ``tor`` dimension with one of GVEC's flux coordinates
    on it.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The data.

    Returns
    -------
    bool
        ``True`` for GVEC's evaluations, ``False`` otherwise.
    """
    gvec_dims = [dim for dim in GVEC_DIMS if dim in data.dims]
    return any(
        name in data.coords and data.coords[name].dims == (dim,)
        for dim in gvec_dims
        for name in GVEC_AXES[dim]
    )


def _nfp(ds: xr.Dataset, nfp: int | None) -> int | None:
    """Return the number of field periods: given, GVEC's ``N_FP`` or from the grid."""
    if nfp is not None:
        return int(nfp)
    if "N_FP" in ds.variables and ds["N_FP"].ndim == 0:
        return int(np.asarray(ds["N_FP"].values))
    if "nfp" in ds.attrs:
        return int(ds.attrs["nfp"])
    for name in ("zeta_B", "zeta"):
        if name in ds.coords and ds.coords[name].ndim == 1 and ds.coords[name].size > 2:
            zeta = np.asarray(ds.coords[name], dtype=float)
            step = np.diff(zeta)
            if np.allclose(step, step[0]) and np.isclose(zeta[0], 0.0):
                periods = 2 * np.pi / (zeta.size * step[0])
                if periods > 0.5 and np.isclose(periods, round(periods), rtol=1e-6):
                    return int(round(periods))
    return None


def _choose_axes(ds: xr.Dataset) -> dict[str, str]:
    """Return the coordinate that names each GVEC dimension in use."""
    chosen: dict[str, str] = {}
    for dim in GVEC_DIMS:
        if dim not in ds.dims:
            continue
        for name in GVEC_AXES[dim]:
            if name in ds.coords and ds.coords[name].dims == (dim,):
                chosen[dim] = name
                break
        else:
            names = ", ".join(GVEC_AXES[dim])
            raise ValueError(f"GVEC dimension {dim!r} has no coordinate among {names}")
    return chosen


def _position(pos: xr.DataArray, spatial: tuple[str, ...]) -> dict[str, xr.DataArray]:
    """Return the ``X``, ``Y``, ``Z`` coordinates from GVEC's ``pos`` variable."""
    dims = tuple(str(dim) for dim in pos.dims)
    if "xyz" not in dims:
        raise ValueError("GVEC's pos has no 'xyz' dimension")
    if "xyz" in pos.coords:
        names = [str(value).lower() for value in pos.coords["xyz"].values]
    else:
        names = ["x", "y", "z"]
    pos = xr.DataArray(np.asarray(pos.values), dims=dims, name="pos")
    rename = {
        old: new
        for old, new in (
            ("xyz", "component"),
            ("rad", "rho"),
            ("pol", "theta"),
            ("tor", "zeta"),
        )
        if old in dims
    }
    pos = pos.rename(rename)
    result = {}
    for index, axis in enumerate("xyz"):
        if axis in names:
            component = names.index(axis)
        elif names == ["x", "y", "z"] and index < pos.sizes["component"]:
            component = index
        else:
            raise ValueError(f"GVEC's pos has no {axis!r} component: {names}")
        values = pos.isel(component=component, drop=True)
        if set(values.dims) != set(spatial):
            raise ValueError(
                f"GVEC's pos has dims {values.dims}, expected the spatial dims {spatial}"
            )
        values = values.transpose(*spatial)
        result[axis.upper()] = xr.DataArray(
            np.asarray(values.values),
            dims=spatial,
            attrs={
                "units": "m",
                "long_name": axis.upper(),
                "label": f"${axis.upper()}$",
            },
        )
    return result


def _weight(
    weight: xr.DataArray,
    target: str,
    dim: str,
    size: int,
    nfp: int | None,
) -> xr.DataArray:
    """Return a GVEC quadrature weight on its mapped-grid coordinate."""
    attrs = dict(weight.attrs)
    dims = tuple(
        {"rad": "rho", "pol": "theta", "tor": "zeta"}.get(str(old), str(old))
        for old in weight.dims
    )
    values = np.asarray(weight.values, dtype=float)
    if not dims:
        values = np.full(size, float(values))
    elif dims != (dim,):
        raise ValueError(
            f"a GVEC quadrature weight for {dim!r} has dims {weight.dims}, "
            f"expected none or ({dim!r},)"
        )
    if target == "zeta_weight" and nfp is not None:
        values = values / nfp
    return xr.DataArray(
        values,
        dims=(dim,),
        attrs={
            **attrs,
            "units": _WEIGHT_UNITS[target],
            "long_name": _WEIGHT_LONG_NAMES[target],
        },
    )


def _angle_period(angle: str, nfp: int | None) -> float:
    """Return the period of ``theta`` or ``zeta`` in radians."""
    if angle == "zeta" and nfp is not None:
        return 2 * np.pi / nfp
    return 2 * np.pi


def _units_of(name: str, attrs: Mapping[str, Any], given: Mapping[str, str]) -> str:
    """Return the units of a mapped-grid variable from GVEC's output."""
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
    require_position: bool = True,
) -> xr.Dataset:
    """Convert a GVEC Dataset to the mapped-grid layout."""
    original_attrs = dict(ds.attrs)
    nfp = _nfp(ds, nfp)
    given_units = dict(units or {})

    grid = [
        name
        for name in _GRID_VARIABLES
        if name in ds.data_vars and set(ds[name].dims) & set(GVEC_DIMS)
    ]
    ds = ds.set_coords(grid)

    weights = {}
    for old, target, _ in _WEIGHTS:
        if old in ds.variables:
            weights[target] = ds[old].copy()
            ds = ds.drop_vars(old)

    pos = None
    if "pos" in ds.variables:
        pos = ds["pos"].copy()
        ds = ds.drop_vars("pos")

    chosen = _choose_axes(ds)
    renames: dict[str, str] = {}
    if chosen.get("pol") != "theta" and "theta" in ds.variables:
        renames["theta"] = "gvec_theta"
    if chosen.get("tor") != "zeta" and "zeta" in ds.variables:
        renames["zeta"] = "gvec_zeta"
    if renames:
        ds = ds.rename_vars(renames)

    swaps = {dim: name for dim, name in chosen.items()}
    indexed = [name for name in swaps.values() if name in ds.xindexes]
    if indexed:
        ds = ds.drop_indexes(indexed)
    ds = ds.swap_dims(swaps)
    rename_axes = {
        name: target
        for name, target in ((chosen.get("pol"), "theta"), (chosen.get("tor"), "zeta"))
        if name is not None and name != target
    }
    if rename_axes:
        ds = ds.rename(rename_axes)

    if "xyz" in ds.dims:
        ds = ds.rename({"xyz": "component"})
    if "component" in ds.coords:
        component_attrs = dict(ds["component"].attrs)
        values = [str(value).lower() for value in ds["component"].values]
        ds = ds.assign_coords(component=("component", values, component_attrs))
    elif "component" in ds.dims:
        ds = ds.assign_coords(component=("component", ["x", "y", "z"]))

    spatial = tuple(dim for dim in MAPPED_SPATIAL if dim in ds.dims)

    # The flux coordinates: units, periods and labels.
    for dim in spatial:
        coordinate = ds[dim]
        coordinate_attrs = dict(coordinate.attrs)
        symbol = coordinate_attrs.get("symbol")
        defaults = {
            "rho": ("normalized toroidal flux radius", r"$\rho$"),
            "theta": ("poloidal angle", r"$\theta$"),
            "zeta": ("toroidal angle", r"$\zeta$"),
        }[dim]
        coordinate_attrs.setdefault("units", "1" if dim == "rho" else "rad")
        coordinate_attrs.setdefault("long_name", defaults[0])
        if "label" not in coordinate_attrs:
            coordinate_attrs["label"] = (
                _label(str(symbol)) if isinstance(symbol, str) else defaults[1]
            )
        if dim in ("theta", "zeta"):
            coordinate_attrs["period"] = _angle_period(dim, nfp)
            source = "pol" if dim == "theta" else "tor"
            if source in chosen:
                coordinate_attrs.setdefault("gvec_angle", chosen[source])
        ds = ds.assign_coords({dim: (dim, coordinate.values, coordinate_attrs)})

    # The remaining GVEC grid coordinates get their units too.
    for name in (*grid, "gvec_theta", "gvec_zeta"):
        if name in ds.coords and name not in spatial:
            coordinate_attrs = dict(ds[name].attrs)
            coordinate_attrs.setdefault("units", "m" if name in ("X1", "X2") else "rad")
            if "label" not in coordinate_attrs:
                symbol = coordinate_attrs.get("symbol")
                if isinstance(symbol, str):
                    coordinate_attrs["label"] = _label(symbol)
            ds = ds.assign_coords(
                {name: (ds[name].dims, ds[name].values, coordinate_attrs)}
            )

    if spatial:
        if pos is not None:
            for axis, values in _position(pos, spatial).items():
                ds = ds.assign_coords({axis: values})
        elif not all(axis in ds.coords for axis in "XYZ") and require_position:
            raise ValueError(
                "GVEC data with flux-coordinate dimensions needs its 'pos' variable "
                "to become a mapped grid; evaluate 'pos' with the fields"
            )

    for target, weight in weights.items():
        dim = next(dim for _, name, dim in _WEIGHTS if name == target)
        coordinate = _weight(weight, target, dim, ds.sizes[dim], nfp)
        ds = ds.assign_coords({target: (dim, coordinate.values, coordinate.attrs)})

    # Variables: labels, units and the layout's dimension order.
    converted: dict[str, Any] = {}
    for name, variable in ds.data_vars.items():
        variable_attrs = dict(variable.attrs)
        if "label" not in variable_attrs:
            symbol = variable_attrs.get("symbol")
            if isinstance(symbol, str):
                variable_attrs["label"] = _label(symbol)
        variable_attrs["units"] = _units_of(str(name), variable_attrs, given_units)
        if nfp is not None:
            variable_attrs.setdefault("nfp", nfp)
        dims = tuple(str(dim) for dim in variable.dims)
        known = tuple(dim for dim in _CANONICAL if dim in dims)
        rest = tuple(dim for dim in dims if dim not in known)
        values = (
            variable.transpose(*known, *rest) if rest or dims != known else variable
        )
        converted[str(name)] = (
            tuple(str(dim) for dim in values.dims),
            values.values,
            variable_attrs,
        )
    ds = xr.Dataset(converted, coords=ds.coords)

    global_attrs = original_attrs
    for key, value in provenance("gvec").items():
        global_attrs.setdefault(key, value)
    if attrs is not None:
        global_attrs.update(attrs)
    global_attrs["Conventions"] = MAPPED_GRID_FORMAT
    if nfp is not None:
        global_attrs["nfp"] = int(nfp)
    ds.attrs = global_attrs
    return ds


def from_gvec(
    data: xr.DataArray | xr.Dataset,
    *,
    nfp: int | None = None,
    attrs: Mapping[str, Any] | None = None,
    units: Mapping[str, str] | None = None,
) -> xr.DataArray | xr.Dataset:
    """Return GVEC's evaluation data in the mapped-grid layout.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        A Dataset from ``state.evaluate(...)``, ``state.evaluate_sfl(...)`` or
        ``gvec.Evaluations`` (also after ``to_netcdf`` and ``open_dataset``), or one of
        its variables. Data already in the mapped-grid layout comes back unchanged.
    nfp : int, optional
        The number of field periods. Default: the ``N_FP`` variable (evaluate
        ``"N_FP"`` with the rest), else an ``nfp`` attribute, else from a toroidal grid
        that spans one field period uniformly (GVEC's default grid); without one,
        ``zeta`` gets the period ``2*pi``.
    attrs : mapping, optional
        Global attributes to override the defaults (the provenance attributes are
        filled for the ``gvec`` distribution).
    units : mapping of str to str, optional
        Units of variables whose GVEC output has none, overriding the built-in table
        and the dimensionless default ``"1"``.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The same data in the mapped-grid layout (:data:`~plasma_data.mapped_grid.MAPPED_GRID_FORMAT`):
        dims ``rho``, ``theta``, ``zeta`` and ``component``, the mapped coordinates
        ``X``, ``Y``, ``Z``, the angle periods and ``nfp``, labels from the ``symbol``
        attributes and units on every variable. A Dataset is checked with
        :func:`~plasma_data.mapped_grid.check_mapped_grid`.

    Raises
    ------
    FormatError
        If the converted Dataset does not follow the mapped-grid layout.
    ValueError
        If GVEC data with flux-coordinate dimensions has no ``pos``, or a GVEC
        dimension has no flux coordinate to name it.

    Examples
    --------
    >>> import plasma_data
    >>> ev = plasma_data.from_gvec(
    ...     state.evaluate("mod_B", "pos", "N_FP", rho=11, theta=32, zeta=24)
    ... )
    >>> ev.mod_B.plasma.plot.slice(coords="physical", plane="RZ", zeta=0.0)
    """
    if isinstance(data, xr.DataArray):
        name = data.name if data.name is not None else "__gvec_value__"
        ds = data.to_dataset(name=name)
        if ds.attrs.get("Conventions") == MAPPED_GRID_FORMAT:
            return ds[name].rename(data.name)
        converted = _convert(
            ds,
            nfp=nfp,
            attrs=attrs,
            units=units,
            require_position=False,
        )
        return converted[name].rename(data.name)
    if not isinstance(data, xr.Dataset):
        raise TypeError("from_gvec takes an xarray.Dataset or xarray.DataArray")
    if data.attrs.get("Conventions") == MAPPED_GRID_FORMAT:
        return data.copy()
    return check_mapped_grid(_convert(data, nfp=nfp, attrs=attrs, units=units))
