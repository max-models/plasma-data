"""Units when a run is read: times and lengths with a unit in, results in a unit of choice out.

The products of a run are plain arrays in SI with their ``units`` in the attributes. A time or
a length may be given with its unit, as a string or an astropy Quantity::

    out.evaluate("potential", t="20 ns", x="0.5 cm")

and a result has the accessor ``unit``, which converts it and its coordinates::

    phi = out.evaluate("potential").unit.to("kV", x="cm", t="ns")
    markers = out.phase_space("e-").unit.to(x="cm", vx="km/s")
    phi.unit.quantity                   # the values as an astropy Quantity

Numbers mean what they always did (``t=-1`` is the last record, ``x=0.5`` is in metres), and
need no astropy. Units need the ``units`` extra (:mod:`plasma_params.units` reads them).
The accessor is there as soon as a run was read, or after ``import plasma_data.units``.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from types import ModuleType
from typing import Any

import numpy as np
import xarray as xr

from plasma_data.output import AXES

__all__ = [
    "DataArrayUnit",
    "DatasetUnit",
    "convert",
    "convert_point",
    "has_unit",
    "select_records",
]

#: the units of coordinates that carry none
_DEFAULT_UNITS = {
    "t": "s",
    **dict.fromkeys(AXES, "m"),
    **{f"v{axis}": "m/s" for axis in AXES},
}
#: numbers in the attributes of a variable that are in its units
_IN_UNITS = ("compression_error", "period")


def _reader() -> ModuleType:
    """Return :mod:`plasma_params.units`, which reads units, imported on first use."""
    try:
        from plasma_params import units
    except ImportError as error:
        raise ImportError(
            "units need plasma-params: uv pip install 'plasma-data[units]'"
        ) from error
    return units


def has_unit(value: Any) -> bool:
    """Return whether ``value`` is a string or a Quantity, not plain numbers.

    Parameters
    ----------
    value : object
        Any value; a list or tuple is looked into.

    Returns
    -------
    bool
        ``True`` if :func:`convert` has something to convert.
    """
    if isinstance(value, (list, tuple)):
        return any(has_unit(item) for item in value)
    return isinstance(value, str) or hasattr(value, "unit")


def _unit(unit: Any, name: str) -> Any:
    """Return the astropy unit of a spelling such as ``"1/(m^2 s)"``."""
    reader = _reader()
    if not isinstance(unit, str):
        return unit
    try:
        return reader.parse_quantity(f"1 {unit}").unit
    except ValueError as error:
        raise ValueError(f"{name}: cannot convert the unit {unit!r}") from error


def _factor(old: Any, new: Any, name: str) -> float:
    """Return the number of ``new`` in one ``old``; kT converts between K, eV and J."""
    import astropy.units as u

    source, target = _unit(old, name), _unit(new, name)
    try:
        return float(source.to(target, equivalencies=u.temperature_energy()))
    except u.UnitConversionError as error:
        raise ValueError(f"{name} is in {old}, which is no {new}") from error


def convert(value: Any, unit: str, name: str = "value") -> Any:
    """Return ``value``, given with its unit, as plain numbers in ``unit``.

    Parameters
    ----------
    value : str, Quantity or sequence of them
        What to convert, such as ``"20 ns"``.
    unit : str
        The unit of the result.
    name : str
        What the errors call the value.

    Returns
    -------
    float or numpy.ndarray
        The numbers in ``unit``.

    Raises
    ------
    ValueError
        If the value has no unit or one of another dimension, or cannot be read.

    Examples
    --------
    >>> round(convert("20 mm", "m"), 6)
    0.02
    """
    if isinstance(value, (list, tuple)):
        return np.array([convert(item, unit, name) for item in value])
    reader = _reader()
    if isinstance(value, str):
        value = reader.parse_quantity(value)
    elif not hasattr(value, "unit"):
        raise ValueError(f"{name}: give every value its unit, not only some")
    if value.unit.is_equivalent("") and _unit(unit, name) != value.unit:
        raise ValueError(f"{name} needs a unit, such as '{value.value} {unit}'")
    numbers = value.value * _factor(value.unit, unit, name)
    return float(numbers) if np.ndim(numbers) == 0 else np.asarray(numbers)


def _unit_of(variable: xr.DataArray, name: Hashable) -> str:
    """Return the unit that ``variable`` carries, or the one its name implies."""
    unit = variable.attrs.get("units", _DEFAULT_UNITS.get(str(name)))
    if unit is None:
        raise ValueError(f"{name!r} has no units")
    return unit


def select_records(t: Any, times: Any, unit: str = "s") -> Any:
    """Return the record indices of a ``t`` given with a unit, any other ``t`` as it is.

    Parameters
    ----------
    t : object
        A record index, a time [s] as a float, a slice, a list or ``None``, which are all
        returned as they are; or a time with its unit, several, or a slice between two.
    times : array_like
        The times of the records.
    unit : str
        The unit of ``times``.

    Returns
    -------
    object
        For a time with a unit the index of the nearest record, for several a list of indices,
        for a slice the slice of the records from its start to its stop, both included.

    Raises
    ------
    ValueError
        If there are no records, or the unit is none of time.

    Examples
    --------
    >>> select_records("19 ns", [0.0, 1e-8, 2e-8])
    2
    >>> select_records(-1, [0.0, 1e-8, 2e-8])
    -1
    """
    is_slice = isinstance(t, slice)
    if not (has_unit(t.start) or has_unit(t.stop) if is_slice else has_unit(t)):
        return t
    times = np.asarray(times, dtype=float)
    if not times.size:
        raise ValueError("nothing is recorded yet")
    if is_slice:
        if t.step is not None:
            raise ValueError("a slice between two times takes no step")
        first, last = (
            end if end is None else convert(end, unit, "t") for end in (t.start, t.stop)
        )
        return slice(
            None if first is None else int(np.searchsorted(times, first, "left")),
            None if last is None else int(np.searchsorted(times, last, "right")),
        )
    wanted = convert(t, unit, "t")
    nearest = np.abs(times - np.asarray(wanted)[..., None]).argmin(axis=-1)
    return int(nearest) if np.ndim(wanted) == 0 else [int(k) for k in nearest]


def convert_point(value: Any, coordinate: xr.DataArray, name: str) -> Any:
    """Return a place along a numeric coordinate as numbers in its unit.

    Parameters
    ----------
    value : object
        Numbers, which are returned as they are, or a place with its unit; also a slice.
    coordinate : xarray.DataArray
        The coordinate.
    name : str
        Its name.

    Returns
    -------
    object
        The numbers, or the slice between them.
    """
    if isinstance(value, slice):
        return slice(
            convert_point(value.start, coordinate, name),
            convert_point(value.stop, coordinate, name),
            value.step,
        )
    if not has_unit(value):
        return value
    return convert(value, _unit_of(coordinate, name), name)


def _scaled(variable: xr.DataArray, unit: Any, name: Hashable) -> xr.Variable:
    """Return the values of ``variable`` in ``unit``, with the attributes that are in it."""
    factor = _factor(_unit_of(variable, name), unit, str(name))
    attrs = dict(variable.attrs)
    for key in _IN_UNITS:
        if key in attrs:
            attrs[key] = attrs[key] * factor
    attrs["units"] = unit if isinstance(unit, str) else str(unit)
    return xr.Variable(variable.dims, variable.data * factor, attrs)


def _with_coordinates(data: Any, units: Mapping[str, Any]) -> Any:
    """Return an array or dataset with the named coordinates in other units."""
    unknown = [name for name in units if name not in data.coords]
    if unknown:
        raise ValueError(f"no coordinate {unknown}; there are {list(data.coords)}")
    new = {name: _scaled(data[name], unit, name) for name, unit in units.items()}
    # the bounds of a binned region are attributes next to the bins (``region_x``)
    regions = {
        f"region_{name}": np.asarray(data.attrs[f"region_{name}"])
        * _factor(_unit_of(data[name], name), unit, name)
        for name, unit in units.items()
        if f"region_{name}" in data.attrs
    }
    return data.assign_coords(new).assign_attrs(regions)


@xr.register_dataarray_accessor("unit")
class DataArrayUnit:
    """The accessor ``array.unit``: the array in other units, or as a Quantity."""

    def __init__(self, array: xr.DataArray) -> None:
        self._array = array

    def to(self, unit: Any = None, **coordinates: Any) -> xr.DataArray:
        """Return the array with its values and coordinates in other units.

        Parameters
        ----------
        unit : str or astropy unit, optional
            The unit of the values. Default: as they are.
        **coordinates : str or astropy unit
            The units of coordinates, by name.

        Returns
        -------
        xarray.DataArray
            A new array, with the new units in the attributes.

        Raises
        ------
        ValueError
            If a unit is of another dimension, or the array or coordinate has none.
        """
        array = self._array
        if unit is not None:
            name = "the array" if array.name is None else array.name
            new = _scaled(array, unit, name)
            array = array.copy(data=new.data)
            array.attrs = new.attrs
        return _with_coordinates(array, coordinates)

    @property
    def quantity(self) -> Any:
        """Return the values as an astropy Quantity."""
        name = "the array" if self._array.name is None else self._array.name
        return self._array.values * _unit(_unit_of(self._array, name), str(name))


@xr.register_dataset_accessor("unit")
class DatasetUnit:
    """The accessor ``dataset.unit``: the dataset with variables in other units."""

    def __init__(self, dataset: xr.Dataset) -> None:
        self._dataset = dataset

    def to(self, **units: Any) -> xr.Dataset:
        """Return the dataset with the named variables and coordinates in other units.

        Parameters
        ----------
        **units : str or astropy unit
            The new unit of each variable or coordinate, by name.

        Returns
        -------
        xarray.Dataset
            A new dataset; what is not named stays as it is.

        Raises
        ------
        ValueError
            If a name is unknown, or a unit is of another dimension.
        """
        ds = self._dataset
        variables = {name: unit for name, unit in units.items() if name in ds.data_vars}
        rest = {name: unit for name, unit in units.items() if name not in variables}
        unknown = [name for name in rest if name not in ds.coords]
        if unknown:
            raise ValueError(f"no variable {unknown}; there are {list(ds.variables)}")
        ds = ds.assign(
            {name: _scaled(ds[name], unit, name) for name, unit in variables.items()}
        )
        return _with_coordinates(ds, rest)
