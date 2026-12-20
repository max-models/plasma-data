r"""Read DESC evaluation Datasets into the mapped-grid layout.

`DESC <https://desc-docs.readthedocs.io>`_ equilibrium evaluations are represented in
plasma-plots as ``xarray`` Datasets (:func:`plasma_plots.from_desc`): the dimensions are
the flux coordinates ``rho``, ``theta`` (DESC's poloidal angle, or the PEST angle
``theta_P``) and ``zeta``, the mapped coordinates are ``X``, ``Y``, ``Z``, vectors lie
along ``component`` (``x``, ``y``, ``z``), profiles are over ``rho`` alone, scalars have
no dimensions, the quantities keep DESC's names with LaTeX ``label`` and ``units``
attributes, the angles carry their ``period`` and the Dataset and its variables the
``nfp`` attribute.

:func:`from_desc` returns the same data in the mapped-grid layout
(:data:`~plasma_data.mapped_grid.MAPPED_GRID_FORMAT`):

* the dimensions are ``rho``, ``theta`` (or ``theta_P``), ``zeta`` and, for vectors,
  ``component``, in the layout's order;
* the coordinates ``X``, ``Y``, ``Z`` have units of metres and their labels, the angle
  coordinates carry ``period`` attributes (``2*pi`` and ``2*pi/nfp``) and units of
  radians, and every grid coordinate has its units and label;
* variables keep DESC's names (``"|B|"``, ``"sqrt(g)"``, ...), labels and
  descriptions, and get plain SI ``units`` (LaTeX units such as ``$\\mathrm{T}$`` become
  ``"T"``; dimensionless quantities are ``"1"``);
* the global attributes carry ``Conventions`` and the provenance attributes (filled for
  the ``plasma-plots`` distribution unless given in ``attrs``), and every variable has
  ``nfp`` when it is known.

DESC itself and plasma-plots are not needed: only the Dataset is read.

Examples
--------
>>> import plasma_data
>>> ev = plasma_data.from_desc(
...     plasma_plots.from_desc(eq, ["|B|", "iota", "sqrt(g)"], rho=11, theta=32, zeta=24)
... )
>>> plasma_data.validate_mapped_grid(ev)
[]
"""

from __future__ import annotations

import re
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

__all__ = ["DESC_DIMS", "DESC_POLOIDAL", "from_desc", "is_desc"]

#: The dimensions of a DESC evaluation Dataset in plasma-plots.
DESC_DIMS = ("rho", "theta", "zeta")

#: The possible poloidal dimensions: DESC's angle and the PEST angle.
DESC_POLOIDAL = ("theta", "theta_P")

#: Units of DESC quantities in SI, used when the Dataset has no units attribute.
_UNITS = {
    "|B|": "T",
    "B": "T",
    "J": "A/m^2",
    "sqrt(g)": "m^3",
    "V": "m^3",
    "p": "Pa",
    "iota": "1",
    "Phi": "Wb",
    "chi": "Wb",
    "rho": "1",
    "theta": "rad",
    "theta_P": "rad",
    "zeta": "rad",
    "X": "m",
    "Y": "m",
    "Z": "m",
}

#: ``(label, long_name)`` fallbacks for the usual DESC quantities.
_LABELS = {
    "|B|": (r"$|\mathbf{B}|$", "modulus of the magnetic field"),
    "B": (r"$\mathbf{B}$", "magnetic field"),
    "J": (r"$\mathbf{J}$", "current density"),
    "sqrt(g)": (r"$\sqrt{g}$", "Jacobian determinant"),
    "V": (r"$V$", "volume"),
    "p": (r"$p$", "pressure"),
    "iota": (r"$\iota$", "rotational transform"),
    "Phi": (r"$\Phi$", "toroidal flux / 2 pi"),
    "chi": (r"$\chi$", "poloidal flux / 2 pi"),
}

_COORDINATES = {
    "rho": ("1", "normalized toroidal flux radius", r"$\rho$"),
    "theta": ("rad", "poloidal angle", r"$\theta$"),
    "theta_P": ("rad", "PEST poloidal angle", r"$\theta_P$"),
    "zeta": ("rad", "toroidal angle", r"$\zeta$"),
}

_COMMAND = re.compile(r"\\([A-Za-z]+)")


def _braced(text: str, start: int) -> tuple[str, int] | None:
    """Return the content of the brace group beginning at ``start - 1`` and its end."""
    if start <= 0 or start > len(text) or text[start - 1] != "{":
        return None
    depth = 1
    index = start
    while index < len(text):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index], index + 1
        index += 1
    return None


def _plain_latex(text: str) -> str:
    r"""Unwrap a DESC LaTeX unit (``\mathrm{m}^{3}``) into a plain string."""
    result: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "\\":
            result.append(text[index])
            index += 1
            continue
        match = _COMMAND.match(text, index)
        if match is None:
            result.append(text[index])
            index += 1
            continue
        command = match.group(1)
        end = match.end()
        if command in ("mathrm", "text", "operatorname", "mathbf", "mathit"):
            braced = _braced(text, end)
            if braced is not None:
                result.append(_plain_latex(braced[0]))
                index = braced[1]
                continue
            index = end
            continue
        if command in ("cdot", "times"):
            result.append(" ")
            index = end
            continue
        if command in (",", ";", ":", "!", " "):
            index = end
            continue
        if command in ("left", "right"):
            index = end
            continue
        result.append("\\" + command)
        index = end
    return "".join(result)


def _plain_units(units: str) -> str:
    """Convert a DESC units attribute to the layout's plain SI string."""
    text = str(units).strip()
    if not text or text in ("~", "1", "dimensionless"):
        return "1"
    if text.startswith("$") and text.endswith("$"):
        text = _plain_latex(text[1:-1])
    text = re.sub(r"\^\{([^{}]*)\}", r"^\1", text)
    text = text.replace("{", "").replace("}", "")
    text = " ".join(text.split())
    return text or "1"


def _units_of(name: str, attrs: Mapping[str, Any], given: Mapping[str, str]) -> str:
    """Return the SI units of a mapped-grid variable from DESC's output."""
    if name in given:
        return str(given[name])
    units = attrs.get("units")
    if isinstance(units, str) and units.strip():
        return _plain_units(units)
    return _UNITS.get(name, "1")


def _nfp(ds: xr.Dataset, nfp: int | None) -> int | None:
    """Return the number of field periods: given, the ``nfp`` attribute or the grid."""
    if nfp is not None:
        return int(nfp)
    if "nfp" in ds.attrs:
        return int(ds.attrs["nfp"])
    for variable in ds.data_vars.values():
        if "nfp" in variable.attrs:
            return int(variable.attrs["nfp"])
    for name in ("zeta",):
        if name in ds.coords and ds.coords[name].ndim == 1 and ds.coords[name].size > 2:
            zeta = np.asarray(ds.coords[name].values, dtype=float)
            step = np.diff(zeta)
            if np.allclose(step, step[0]) and np.isclose(zeta[0], 0.0):
                periods = 2 * np.pi / (zeta.size * step[0])
                if periods > 0.5 and np.isclose(periods, round(periods), rtol=1e-6):
                    return int(round(periods))
    return None


def is_desc(data: xr.DataArray | xr.Dataset) -> bool:
    """Whether ``data`` is in DESC's evaluation layout (plasma-plots' :func:`from_desc`).

    That is a Dataset or DataArray with the flux-coordinate dimensions ``rho``,
    ``theta``/``theta_P`` and ``zeta``, the mapped coordinates ``X``, ``Y``, ``Z`` and no
    mapped-grid ``Conventions`` attribute yet.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The data.

    Returns
    -------
    bool
        ``True`` for DESC evaluation Datasets, ``False`` otherwise.
    """
    if not isinstance(data, xr.Dataset | xr.DataArray):
        return False
    if data.attrs.get("Conventions") == MAPPED_GRID_FORMAT:
        return False
    dims = {str(dim) for dim in data.dims}
    if not {"rho", "zeta"} & dims:
        return False
    if not dims <= {"rho", "theta", "theta_P", "zeta", "component"}:
        return False
    if isinstance(data, xr.DataArray):
        if not dims:
            return False
        return bool({"rho", "theta", "theta_P", "zeta"} & dims) and (
            "X" in data.coords or "nfp" in data.attrs
        )
    if not ({"rho", "theta", "theta_P", "zeta"} & dims):
        return False
    if not ({"theta", "theta_P"} & dims) or "zeta" not in dims:
        return False
    return {"X", "Y", "Z"} <= {str(name) for name in data.coords}


def _convert(
    ds: xr.Dataset,
    *,
    nfp: int | None,
    attrs: Mapping[str, Any] | None,
    units: Mapping[str, str] | None,
    require_position: bool = True,
) -> xr.Dataset:
    """Convert a DESC Dataset to the mapped-grid layout."""
    original_attrs = dict(ds.attrs)
    ds = ds.copy(deep=True)
    nfp = _nfp(ds, nfp)
    given_units = dict(units or {})
    dims = {str(dim) for dim in ds.dims}
    poloidal_present = [name for name in DESC_POLOIDAL if name in dims]
    if len(poloidal_present) > 1:
        raise ValueError(
            "a DESC grid uses either 'theta' or 'theta_P' as its poloidal dimension"
        )
    poloidal = poloidal_present[0] if poloidal_present else "theta"
    spatial = tuple(dim for dim in ("rho", poloidal, "zeta") if dim in dims)
    for dim in spatial:
        if dim not in ds.coords:
            raise ValueError(f"DESC dimension {dim!r} has no coordinate")
        coordinate = ds[dim]
        coordinate_attrs = dict(coordinate.attrs)
        expected_units, long_name, label = _COORDINATES[dim]
        units_value = coordinate_attrs.get("units")
        if not isinstance(units_value, str) or not units_value:
            coordinate_attrs["units"] = expected_units
        coordinate_attrs.setdefault("long_name", long_name)
        if "label" not in coordinate_attrs:
            coordinate_attrs["label"] = label
        if dim in ("theta", "theta_P"):
            coordinate_attrs["period"] = 2 * np.pi
        elif dim == "zeta":
            if nfp is not None:
                coordinate_attrs["period"] = 2 * np.pi / nfp
            else:
                coordinate_attrs.setdefault("period", 2 * np.pi)
        ds = ds.assign_coords({dim: (dim, coordinate.values, coordinate_attrs)})

    # DESC's other angles: theta on a PEST grid, theta_P when it was requested.
    for name in ("theta", "theta_P"):
        if name in ds.coords and name not in spatial:
            coordinate = ds[name]
            coordinate_attrs = dict(coordinate.attrs)
            units_value = coordinate_attrs.get("units")
            if not isinstance(units_value, str) or not units_value:
                coordinate_attrs["units"] = "rad"
            coordinate_attrs.setdefault("long_name", _COORDINATES[name][1])
            if "label" not in coordinate_attrs:
                coordinate_attrs["label"] = _COORDINATES[name][2]
            coordinate_attrs["period"] = 2 * np.pi
            ds = ds.assign_coords(
                {name: (coordinate.dims, coordinate.values, coordinate_attrs)}
            )

    if spatial:
        for axis in "XYZ":
            if axis not in ds.coords:
                if require_position:
                    raise ValueError(
                        "DESC data needs the mapped coordinates X, Y and Z; "
                        "evaluate the position with the quantities"
                    )
                continue
            coordinate = ds[axis]
            coordinate_attrs = dict(coordinate.attrs)
            coordinate_attrs["units"] = "m"
            coordinate_attrs.setdefault("long_name", axis)
            coordinate_attrs.setdefault("label", f"${axis}$")
            ds = ds.assign_coords(
                {axis: (coordinate.dims, coordinate.values, coordinate_attrs)}
            )

    if "component" in ds.dims:
        if "component" in ds.coords:
            component_attrs = dict(ds["component"].attrs)
            values = [str(value).lower() for value in ds["component"].values]
            ds = ds.assign_coords(component=("component", values, component_attrs))
        else:
            ds = ds.assign_coords(component=("component", ["x", "y", "z"]))

    canonical = ("t", "species", "component", "rho", poloidal, "zeta")
    converted: dict[str, Any] = {}
    for name, variable in ds.data_vars.items():
        variable_attrs = dict(variable.attrs)
        fallback = _LABELS.get(str(name))
        if fallback is not None:
            variable_attrs.setdefault("label", fallback[0])
            variable_attrs.setdefault("long_name", fallback[1])
        variable_attrs["units"] = _units_of(str(name), variable_attrs, given_units)
        if nfp is not None:
            variable_attrs.setdefault("nfp", int(nfp))
        dims_variable = tuple(str(dim) for dim in variable.dims)
        known = tuple(dim for dim in canonical if dim in dims_variable)
        rest = tuple(dim for dim in dims_variable if dim not in known)
        values = (
            variable.transpose(*known, *rest)
            if rest or dims_variable != known
            else variable
        )
        converted[str(name)] = (
            tuple(str(dim) for dim in values.dims),
            np.asarray(values.values),
            variable_attrs,
        )
    result = xr.Dataset(converted, coords=ds.coords)

    global_attrs = original_attrs
    for key, value in provenance("plasma-plots").items():
        global_attrs.setdefault(key, value)
    if attrs is not None:
        global_attrs.update(attrs)
    global_attrs["Conventions"] = MAPPED_GRID_FORMAT
    if nfp is not None:
        global_attrs["nfp"] = int(nfp)
    result.attrs = global_attrs
    return result


def from_desc(
    data: xr.DataArray | xr.Dataset,
    *,
    nfp: int | None = None,
    attrs: Mapping[str, Any] | None = None,
    units: Mapping[str, str] | None = None,
) -> xr.DataArray | xr.Dataset:
    """Return DESC's evaluation data in the mapped-grid layout.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        A Dataset from ``plasma_plots.from_desc(...)`` (also after ``to_netcdf`` and
        ``open_dataset``), or one of its variables. Data already in the mapped-grid
        layout comes back as an equal copy.
    nfp : int, optional
        The number of field periods. Default: the ``nfp`` attribute, else a variable's
        ``nfp`` attribute, else from a toroidal grid that spans one field period
        uniformly; without one, ``zeta`` gets the period ``2*pi``.
    attrs : mapping, optional
        Global attributes to override the defaults (the provenance attributes are
        filled for the ``plasma-plots`` distribution).
    units : mapping of str to str, optional
        Units of variables whose DESC output has none, overriding the built-in table
        and the dimensionless default ``"1"``.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The same data in the mapped-grid layout
        (:data:`~plasma_data.mapped_grid.MAPPED_GRID_FORMAT`): dims ``rho``,
        ``theta`` (or ``theta_P``), ``zeta`` and ``component``, the mapped coordinates
        ``X``, ``Y``, ``Z``, the angle periods and ``nfp``, labels and plain SI units on
        every variable. A Dataset is checked with
        :func:`~plasma_data.mapped_grid.check_mapped_grid`.

    Raises
    ------
    FormatError
        If the converted Dataset does not follow the mapped-grid layout.
    ValueError
        If DESC data with flux-coordinate dimensions has no X, Y and Z coordinates, or
        uses both poloidal dimensions.

    Examples
    --------
    >>> import plasma_data
    >>> ev = plasma_data.from_desc(
    ...     plasma_plots.from_desc(eq, ["|B|", "iota", "sqrt(g)"], rho=11, theta=32, zeta=24)
    ... )
    >>> plasma_data.validate_mapped_grid(ev)
    []
    """
    if isinstance(data, xr.DataArray):
        name = data.name if data.name is not None else "__desc_value__"
        ds = data.to_dataset(name=name)
        converted = _convert(
            ds,
            nfp=nfp,
            attrs=attrs,
            units=units,
            require_position=False,
        )
        return converted[name].rename(data.name)
    if not isinstance(data, xr.Dataset):
        raise TypeError("from_desc takes an xarray.Dataset or xarray.DataArray")
    return check_mapped_grid(_convert(data, nfp=nfp, attrs=attrs, units=units))
