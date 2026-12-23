r"""Read Struphy's xarray products into plasma-data's mapped-grid layout and back.

Struphy writes fields on a logical unit cube with dimensions ``eta1``, ``eta2``,
``eta3`` in ``[0, 1]``, mapped Cartesian coordinates ``X``, ``Y``, ``Z`` in metres,
an optional ``t`` and ``component`` (indices ``0``, ``1``, ``2``), and marker orbits
as an ``(t, marker)`` dataset with ``x``, ``y``, ``z``, ``v1``, ``v2``, ``v3`` and
``weight``. The mapped-grid layout accepts these logical dimensions and conventions
directly (:mod:`plasma_data.mapped_grid`); this module converts between Struphy's
native xarray objects and the layout:

- :func:`from_struphy` converts a Struphy field ``DataArray``, a ``Dataset`` of
  fields or scalar series, an orbit ``Dataset``, a mapping of products or an
  ``Output``-like object (an object with ``keys()`` and ``evaluate(name)``) into a
  validated mapped-grid ``Dataset``;
- :func:`to_struphy` converts a mapped-grid ``Dataset`` into Struphy's conventions:
  logical cube coordinates (flux coordinates are renamed and their angles scaled to
  ``[0, 1]``), ``component`` indices ``0, 1, 2`` and orbit datasets with ``x``,
  ``y``, ``z``, ``v1``, ``v2``, ``v3`` and ``weight`` on ``(t, marker)``;
- :func:`is_struphy` recognises a Struphy-like xarray object.

No import of Struphy is needed: the adapter works on xarray objects and an
``Output``-like source is used through its public ``keys`` and ``evaluate`` methods.

Examples
--------
>>> import numpy as np
>>> import xarray as xr
>>> import plasma_data
>>> eta1 = np.linspace(0, 1, 3)
>>> x, y, z = np.meshgrid(eta1, eta1, eta1, indexing="ij")
>>> phi = xr.DataArray(
...     np.ones((3, 3, 3)),
...     dims=("eta1", "eta2", "eta3"),
...     coords={
...         "eta1": eta1,
...         "eta2": eta1,
...         "eta3": eta1,
...         "X": (("eta1", "eta2", "eta3"), x),
...         "Y": (("eta1", "eta2", "eta3"), y),
...         "Z": (("eta1", "eta2", "eta3"), z),
...     },
...     name="phi",
...     attrs={"label": r"$\\phi$", "units": "V"},
... )
>>> ds = plasma_data.from_struphy(phi)
>>> plasma_data.validate_mapped_grid(ds)
[]
>>> plasma_data.to_struphy(ds)["phi"].dims
('eta1', 'eta2', 'eta3')
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from plasma_data._lazy import lazy_module
from plasma_data.mapped_grid import (
    MAPPED_GRID_FORMAT,
    MAPPED_LOGICAL,
    MAPPED_SPATIAL,
    check_mapped_grid,
    mapped_grid,
    mapped_marker_samples,
)
from plasma_data.output import PROVENANCE, provenance

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "STRUPHY_SPATIAL",
    "from_struphy",
    "is_struphy",
    "to_struphy",
]

#: The logical dimensions of Struphy's mapped unit cube, in their order.
STRUPHY_SPATIAL = MAPPED_LOGICAL

_ETA = ("eta1", "eta2", "eta3")
_FLUX_TO_ETA = {"rho": "eta1", "theta": "eta2", "zeta": "eta3"}
_ETA_LABELS = {
    "eta1": ("logical coordinate 1", r"$\eta_1$"),
    "eta2": ("logical coordinate 2", r"$\eta_2$"),
    "eta3": ("logical coordinate 3", r"$\eta_3$"),
}
_COMPONENT_INDEX = {"x": 0, "y": 1, "z": 2}
_POSITION_GROUPS = (
    (("x", "y", "z"), ("x", "y", "z")),
    (("sample_x", "sample_y", "sample_z"), ("x", "y", "z")),
    (
        ("sample_rho", "sample_theta", "sample_zeta"),
        ("rho", "theta", "zeta"),
    ),
    (("sample_eta1", "sample_eta2", "sample_eta3"), ("eta1", "eta2", "eta3")),
)
_VELOCITY_GROUPS = (
    ("v1", "v2", "v3"),
    ("vx", "vy", "vz"),
    ("sample_vx", "sample_vy", "sample_vz"),
)
_WEIGHT_NAMES = ("weight", "weighting", "w", "sample_weight")
_ID_NAMES = ("id", "sample_id")
_ORBIT_LABELS = {
    "x": (r"$x$", "physical position x"),
    "y": (r"$y$", "physical position y"),
    "z": (r"$z$", "physical position z"),
    "v1": (r"$v_x$", "Cartesian velocity x"),
    "v2": (r"$v_y$", "Cartesian velocity y"),
    "v3": (r"$v_z$", "Cartesian velocity z"),
    "weight": (r"$w$", "marker weight"),
}


def _is_dataarray(value: Any) -> bool:
    """Whether ``value`` is an xarray DataArray."""
    return isinstance(value, xr.DataArray)


def _is_dataset(value: Any) -> bool:
    """Whether ``value`` is an xarray Dataset."""
    return isinstance(value, xr.Dataset)


def _normalized_attrs(attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return global attributes with ``Conventions``; provenance by default."""
    base = dict(attrs) if attrs is not None else provenance("struphy")
    base.setdefault("Conventions", MAPPED_GRID_FORMAT)
    return base


def _component_values(values: Sequence[Any], size: int) -> list[Any]:
    """Return component labels, keeping Struphy's integer indices or x/y/z strings."""
    raw = list(values)
    if len(raw) != size:
        raise ValueError(
            f"component has {len(raw)} labels for a dimension of length {size}"
        )
    if all(
        isinstance(value, (int, np.integer)) and not isinstance(value, bool)
        for value in raw
    ):
        return [int(value) for value in raw]
    return [str(value) for value in raw]


def _coord_over_spatial(
    coord: xr.DataArray, spatial: tuple[str, ...], name: str
) -> Any:
    """Return a coordinate's values ordered over ``spatial``."""
    dims = tuple(str(dim) for dim in coord.dims)
    if dims == spatial:
        return np.asarray(coord.values)
    if set(dims) == set(spatial):
        return np.asarray(coord.transpose(*spatial).values)
    raise ValueError(f"mapped coordinate {name!r} has dims {dims}, expected {spatial}")


def _position_from_coords(array: xr.DataArray, spatial: tuple[str, ...]) -> Any:
    """Return ``(X, Y, Z)`` coordinate values over ``spatial`` from ``array``."""
    missing = [axis for axis in "XYZ" if axis not in array.coords]
    if missing:
        raise ValueError(
            "Struphy product has no mapped coordinates "
            f"{missing}; attach them with Output.with_physical_coords or pass position="
        )
    return tuple(
        _coord_over_spatial(array.coords[axis], spatial, axis) for axis in "XYZ"
    )


def _field_to_dataset(
    array: xr.DataArray,
    *,
    name: str | None,
    attrs: Mapping[str, Any] | None,
    position: Any,
    component: Sequence[str | int] | None,
    nfp: int | None,
    species: Sequence[str] | str | None,
) -> xr.Dataset:
    """Convert one Struphy field or scalar DataArray to the mapped-grid layout."""
    if not _is_dataarray(array):
        raise TypeError(f"expected an xarray.DataArray, got {type(array).__name__}")
    variable_name = str(name if name is not None else (array.name or "value"))
    dim_names = tuple(str(dim) for dim in array.dims)
    allowed = {"t", "species", "component", *MAPPED_LOGICAL}
    unknown = set(dim_names) - allowed
    if unknown:
        raise ValueError(
            f"Struphy variable {variable_name!r} has dimensions {dim_names}; "
            "fields on the mapped grid may have t, species, component and "
            f"{MAPPED_LOGICAL} dims"
        )
    spatial = tuple(dim for dim in MAPPED_LOGICAL if dim in dim_names)
    order = tuple(
        dim for dim in ("t", "species", "component", *spatial) if dim in dim_names
    )
    array = array.transpose(*order)
    for dim in (*spatial, *(dim for dim in ("t",) if dim in dim_names)):
        if dim not in array.coords:
            raise ValueError(
                f"Struphy variable {variable_name!r} has no coordinate for {dim!r}"
            )
    variable_attrs = dict(array.attrs)
    units = variable_attrs.get("units")
    if not isinstance(units, str) or not units:
        # Struphy omits units for normalized/code-unit products; the layout stores
        # dimensionless code units explicitly as "1".
        variable_attrs["units"] = "1"
    if "label" in variable_attrs and "long_name" not in variable_attrs:
        variable_attrs["long_name"] = variable_attrs["label"]
    elif "long_name" in variable_attrs and "label" not in variable_attrs:
        variable_attrs["label"] = variable_attrs["long_name"]

    coordinates: dict[str, Any] = {
        dim: np.asarray(array.coords[dim].values) for dim in spatial
    }
    time = (
        np.asarray(array.coords["t"].values, dtype=float) if "t" in dim_names else None
    )
    species_names: list[str] | None = None
    if "species" in dim_names:
        if "species" not in array.coords:
            raise ValueError(
                f"Struphy variable {variable_name!r} has no species coordinate"
            )
        species_names = [str(value) for value in array.coords["species"].values]
        if species is not None and not isinstance(species, str):
            species_names = [str(value) for value in species]
        elif isinstance(species, str):
            species_names = [species]

    component_arg: Sequence[str | int] = ("x", "y", "z")
    if "component" in dim_names:
        size = int(array.sizes["component"])
        if "component" in array.coords:
            raw = list(array.coords["component"].values)
        else:
            raw = list(range(size))
        component_arg = (
            list(component) if component is not None else _component_values(raw, size)
        )

    if spatial and position is None:
        position = _position_from_coords(array, spatial)
    variables = {
        variable_name: (
            tuple(str(dim) for dim in array.dims),
            np.asarray(array.values),
            variable_attrs,
        )
    }
    return mapped_grid(
        variables,
        t=time,
        species=species_names,
        eta1=coordinates.get("eta1"),
        eta2=coordinates.get("eta2"),
        eta3=coordinates.get("eta3"),
        position=position,
        nfp=nfp,
        component=component_arg,
        attrs=_normalized_attrs(attrs),
    )


def _looks_like_orbits(ds: xr.Dataset) -> bool:
    """Whether ``ds`` is a Struphy marker-orbit dataset."""
    if ds.attrs.get("product") == "orbits":
        return True
    dims = {str(dim) for dim in ds.dims}
    return "marker" in dims and not (dims & set(MAPPED_LOGICAL))


def _orbit_array(
    ds: xr.Dataset, candidates: Sequence[str], expected: tuple[str, ...]
) -> xr.DataArray | None:
    """Return the first present variable of ``candidates`` ordered as ``expected``."""
    for candidate in candidates:
        if candidate in ds.variables:
            array = ds[candidate]
            dims = tuple(str(dim) for dim in array.dims)
            if dims == expected:
                return array
            if set(dims) == set(expected):
                return array.transpose(*expected)
            raise ValueError(
                f"orbit variable {candidate!r} has dims {dims}, expected {expected}"
            )
    return None


def _orbit_to_dataset(
    ds: xr.Dataset,
    *,
    species: str | Sequence[str] | None,
    attrs: Mapping[str, Any] | None,
    nfp: int | None,
) -> xr.Dataset:
    """Convert a Struphy ``(t, marker)`` orbit Dataset to marker samples."""
    if not _is_dataset(ds):
        raise TypeError(f"expected an xarray.Dataset, got {type(ds).__name__}")
    dims = {str(dim) for dim in ds.dims}
    marker_dim = (
        "marker" if "marker" in dims else "sample" if "sample" in dims else None
    )
    if marker_dim is None:
        raise ValueError("Struphy orbit dataset has no 'marker' dimension")
    has_time = "t" in dims
    expected = ("t", marker_dim) if has_time else (marker_dim,)
    names_positions = []
    for names, _ in _POSITION_GROUPS:
        if any(name in ds.variables for name in names):
            missing = [name for name in names if name not in ds.variables]
            if missing:
                raise ValueError(f"Struphy orbits positions need {missing}")
            names_positions = list(names)
            break
    if not names_positions:
        raise ValueError(
            "Struphy orbits have no positions; expected x, y, z or sample_x, sample_y, sample_z"
        )
    # Find the coordinate family of the positions.
    coordinates: tuple[str, ...] = ("x", "y", "z")
    for names, coords in _POSITION_GROUPS:
        if tuple(names_positions) == tuple(names):
            coordinates = coords
            break
    position_arrays = []
    for name in names_positions:
        array = _orbit_array(ds, (name,), expected)
        assert array is not None
        position_arrays.append(np.asarray(array.values, dtype=float))
    positions = np.stack(position_arrays, axis=0)

    velocity_names = None
    for names in _VELOCITY_GROUPS:
        if any(name in ds.variables for name in names):
            missing = [name for name in names if name not in ds.variables]
            if missing:
                raise ValueError(f"Struphy orbits velocities need {missing}")
            velocity_names = list(names)
            break
    if velocity_names is None:
        velocities = None
    else:
        velocity_arrays = []
        for name in velocity_names:
            array = _orbit_array(ds, (name,), expected)
            assert array is not None
            velocity_arrays.append(np.asarray(array.values, dtype=float))
        velocities = np.stack(velocity_arrays, axis=0)

    weight_name = next((name for name in _WEIGHT_NAMES if name in ds.variables), None)
    if weight_name is None:
        raise ValueError(
            "Struphy orbits need a weight variable (weight, weighting or sample_weight)"
        )
    weights_array = _orbit_array(ds, (weight_name,), expected)
    assert weights_array is not None
    weights = np.asarray(weights_array.values, dtype=float)

    id_name = next((name for name in _ID_NAMES if name in ds.variables), None)
    ids = None
    if id_name is not None:
        id_array = _orbit_array(ds, (id_name,), expected)
        assert id_array is not None
        ids = np.asarray(id_array.values, dtype=np.int64)

    times = None
    if has_time:
        if "t" in ds.coords:
            times = np.asarray(ds["t"].values, dtype=float)
        else:
            times = np.arange(ds.sizes["t"], dtype=float)
    count = int(positions.shape[-1])
    snapshots = int(times.size) if times is not None else 1
    slices = []
    for index in range(snapshots):
        pos = positions[:, index, :] if has_time else positions
        vel = (
            None
            if velocities is None
            else velocities[:, index, :]
            if has_time
            else velocities
        )
        weight = weights[index, :] if has_time else weights
        sample_ids = ids[index, :] if (ids is not None and has_time) else ids
        velocity_rows = (
            np.empty((0, count), dtype=float)
            if vel is None
            else np.asarray(vel, dtype=float).reshape(-1, count)
        )
        slices.append(
            mapped_marker_samples(
                sample_ids,
                pos,
                velocity_rows,
                weight,
                coordinates=coordinates,
            )
        )
    samples = slices[0]
    if has_time:
        samples = xr.concat(slices, dim="t")
        samples = samples.assign_coords(
            t=(
                "t",
                times,
                {"units": "s", "long_name": "time", "label": r"$t$"},
            )
        )
    species_name: str | None = None
    if species is not None:
        if isinstance(species, str):
            species_name = species
        else:
            values = list(species)
            if len(values) != 1:
                raise ValueError(
                    "a Struphy orbit product holds one species; pass species as a "
                    "single name or select one"
                )
            species_name = str(values[0])
    if species_name is not None:
        samples = samples.expand_dims(species=[species_name])
        order = ("t", "species", "sample") if has_time else ("species", "sample")
        for variable in samples.data_vars:
            samples[variable] = samples[variable].transpose(*order)
    global_attrs = _normalized_attrs(attrs)
    if nfp is not None:
        global_attrs["nfp"] = int(nfp)
    samples.attrs = global_attrs
    require_provenance = all(key in global_attrs for key in PROVENANCE)
    return check_mapped_grid(samples, require_provenance=require_provenance)


def _merge(parts: Sequence[xr.Dataset], attrs: Mapping[str, Any] | None) -> xr.Dataset:
    """Merge converted datasets and validate the result."""
    if not parts:
        raise ValueError("no Struphy products were converted")
    result = parts[0]
    for part in parts[1:]:
        result = xr.merge(
            [result, part],
            join="outer",
            compat="no_conflicts",
            combine_attrs="drop_conflicts",
        )
    global_attrs = _normalized_attrs(attrs)
    result.attrs = global_attrs
    require_provenance = all(key in global_attrs for key in PROVENANCE)
    return check_mapped_grid(result, require_provenance=require_provenance)


def _dataset_to_datasets(
    ds: xr.Dataset,
    *,
    name: str | None,
    species: str | Sequence[str] | None,
    attrs: Mapping[str, Any] | None,
    position: Any,
    component: Sequence[str | int] | None,
    nfp: int | None,
) -> list[xr.Dataset]:
    """Convert a Dataset of fields/scalars (or orbits) to converted datasets."""
    if _looks_like_orbits(ds):
        return [_orbit_to_dataset(ds, species=species, attrs=attrs, nfp=nfp)]
    names = [str(key) for key in ds.data_vars]
    if name is not None:
        if len(names) != 1:
            raise ValueError(
                "name= can only rename a Dataset with one variable; pass a DataArray"
            )
        names = [str(name)]
        parts = [
            _field_to_dataset(
                ds[ds.data_vars[0]],
                name=names[0],
                attrs=attrs,
                position=position,
                component=component,
                nfp=nfp,
                species=species,
            )
        ]
    else:
        parts = [
            _field_to_dataset(
                ds[key],
                name=str(key),
                attrs=attrs,
                position=position,
                component=component,
                nfp=nfp,
                species=species,
            )
            for key in ds.data_vars
        ]
    return parts


def is_struphy(data: Any) -> bool:
    """Whether ``data`` is a native Struphy-like xarray product or orbit dataset.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The object to inspect.

    Returns
    -------
    bool
        ``True`` for a DataArray or Dataset with Struphy's logical ``eta1``,
        ``eta2``, ``eta3`` dimensions or an orbit Dataset (``marker`` dim,
        ``product="orbits"``), unless it already carries a plasma-data
        ``Conventions`` attribute.
    """
    if not (_is_dataarray(data) or _is_dataset(data)):
        return False
    if _is_dataset(data):
        conventions = data.attrs.get("Conventions")
        if isinstance(conventions, str) and conventions.startswith("max-models-"):
            return False
        if data.attrs.get("product") == "orbits":
            return True
    dims = {str(dim) for dim in data.dims}
    return bool(dims & set(MAPPED_LOGICAL))


def from_struphy(
    source: Any,
    *,
    name: str | None = None,
    species: str | Sequence[str] | None = None,
    attrs: Mapping[str, Any] | None = None,
    position: Any = None,
    component: Sequence[str | int] | None = None,
    nfp: int | None = None,
    products: str | Sequence[str] | None = None,
) -> xr.Dataset:
    """Convert a Struphy product to a Dataset in the mapped-grid layout.

    Parameters
    ----------
    source : xarray.DataArray, xarray.Dataset, mapping or Output-like
        A Struphy field or scalar ``DataArray``; a ``Dataset`` of fields, scalar
        time series or marker orbits (``product="orbits"`` on ``(t, marker)``); a
        mapping of names to arrays/datasets; or an object with ``keys()`` and
        ``evaluate(name)`` such as Struphy's ``Output``.
    name : str, optional
        Name of the variable in the converted Dataset; by default the array's
        ``name`` (or the key of a mapping, or the sanitized Struphy product key).
    species : str or sequence of str, optional
        Species name(s) for a product with a ``species`` dimension, or for an
        orbit Dataset (Struphy orbit datasets are per species).
    attrs : mapping, optional
        Global attributes; by default provenance of ``"struphy"`` is written.
    position : array_like or mapping, optional
        Mapped ``(X, Y, Z)`` coordinates over the spatial dims when the source
        does not carry them. By default the source's ``X``, ``Y`` and ``Z``
        coordinates are used.
    component : sequence of str or int, optional
        Component labels when the source has a ``component`` dimension without a
        coordinate, or labels to override its coordinate.
    nfp : int, optional
        Number of field periods stored as the global ``nfp`` attribute.
    products : str or sequence of str, optional
        Product keys to read from an ``Output``-like source; by default
        ``source.keys()``.

    Returns
    -------
    xarray.Dataset
        The converted dataset, checked with
        :func:`~plasma_data.mapped_grid.validate_mapped_grid`. Variables without
        Struphy ``units`` metadata (normalized code units) get ``units="1"``.

    Raises
    ------
    ValueError
        If a product has dimensions, coordinates or variables the layout cannot
        represent, or a required mapped coordinate or coordinate value is missing.
    """
    base_attrs = _normalized_attrs(attrs)
    if _is_dataarray(source):
        return _field_to_dataset(
            source,
            name=name,
            attrs=base_attrs,
            position=position,
            component=component,
            nfp=nfp,
            species=species,
        )
    if _is_dataset(source):
        if _looks_like_orbits(source):
            return _orbit_to_dataset(source, species=species, attrs=base_attrs, nfp=nfp)
        return _merge(
            _dataset_to_datasets(
                source,
                name=name,
                species=species,
                attrs=base_attrs,
                position=position,
                component=component,
                nfp=nfp,
            ),
            base_attrs,
        )
    if isinstance(source, Mapping):
        parts = []
        for key, value in source.items():
            key_name = str(key)
            if _is_dataarray(value):
                parts.append(
                    _field_to_dataset(
                        value,
                        name=key_name,
                        attrs=base_attrs,
                        position=position,
                        component=component,
                        nfp=nfp,
                        species=species,
                    )
                )
            elif _is_dataset(value):
                if _looks_like_orbits(value):
                    parts.append(
                        _orbit_to_dataset(
                            value,
                            species=species if species is not None else key_name,
                            attrs=base_attrs,
                            nfp=nfp,
                        )
                    )
                else:
                    parts.extend(
                        _dataset_to_datasets(
                            value,
                            name=None,
                            species=species,
                            attrs=base_attrs,
                            position=position,
                            component=component,
                            nfp=nfp,
                        )
                    )
            else:
                raise TypeError(
                    f"product {key_name!r} is a {type(value).__name__}, expected an "
                    "xarray.DataArray or xarray.Dataset"
                )
        return _merge(parts, base_attrs)
    if hasattr(source, "evaluate") and hasattr(source, "keys"):
        if products is None:
            keys = [str(key) for key in source.keys()]
        elif isinstance(products, str):
            keys = [products]
        else:
            keys = [str(key) for key in products]
        parts = []
        for key in keys:
            try:
                value = source.evaluate(key)
            except ValueError:
                # Struphy.Output.keys() lists orbit products by their species name,
                # while evaluate() selects them as "<species>/orbits".
                if "/" in key:
                    raise
                value = source.evaluate(f"{key}/orbits")
            if _is_dataset(value):
                if _looks_like_orbits(value):
                    orbit_species = species
                    if orbit_species is None:
                        orbit_species = key.split("/", 1)[0]
                    parts.append(
                        _orbit_to_dataset(
                            value,
                            species=orbit_species,
                            attrs=base_attrs,
                            nfp=nfp,
                        )
                    )
                else:
                    parts.extend(
                        _dataset_to_datasets(
                            value,
                            name=None,
                            species=species,
                            attrs=base_attrs,
                            position=position,
                            component=component,
                            nfp=nfp,
                        )
                    )
            elif _is_dataarray(value):
                variable_name = (
                    str(name)
                    if name is not None
                    else str(value.name)
                    if value.name is not None
                    else key.replace("/", "_")
                )
                parts.append(
                    _field_to_dataset(
                        value,
                        name=variable_name,
                        attrs=base_attrs,
                        position=position,
                        component=component,
                        nfp=nfp,
                        species=species,
                    )
                )
            else:
                raise TypeError(
                    f"evaluate({key!r}) returned {type(value).__name__}, expected an "
                    "xarray.DataArray or xarray.Dataset"
                )
        return _merge(parts, base_attrs)
    raise TypeError(
        "from_struphy takes an xarray.DataArray, an xarray.Dataset, a mapping of "
        "products or an object with keys() and evaluate(name)"
    )


def _struphy_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Return global attributes without plasma-data's layout and provenance keys."""
    drop = {"Conventions", "nfp", *PROVENANCE}
    return {str(key): value for key, value in attrs.items() if key not in drop}


def _to_eta(ds: xr.Dataset, flux_dims: Sequence[str]) -> xr.Dataset:
    """Rename flux coordinates to Struphy's eta unit cube, scaling angles to [0, 1]."""
    rename = {dim: _FLUX_TO_ETA[dim] for dim in flux_dims}
    out = ds.rename(rename)
    periods = {"rho": 1.0, "theta": 2 * np.pi}
    nfp = out.attrs.get("nfp")
    periods["zeta"] = 2 * np.pi / float(nfp) if nfp else 2 * np.pi
    for old, new in rename.items():
        coord = out[new]
        period = coord.attrs.get("period")
        if period is not None:
            periods[old] = float(period)
        values = np.asarray(coord.values, dtype=float)
        if old != "rho":
            values = values / periods[old]
        out = out.assign_coords({new: (new, values)})
    for new in rename.values():
        long_name, label = _ETA_LABELS[new]
        out = out.assign_coords(
            {
                new: (
                    new,
                    np.asarray(out[new].values),
                    {"units": "1", "long_name": long_name, "label": label},
                )
            }
        )
    return out


def _markers_to_struphy(ds: xr.Dataset) -> tuple[xr.Dataset, list[str]]:
    """Convert ``sample_*`` variables to a Struphy orbit Dataset and return used names."""
    sample_names = [
        str(name) for name in ds.data_vars if str(name).startswith("sample_")
    ]
    if not sample_names:
        return xr.Dataset(), []
    positions = ("sample_x", "sample_y", "sample_z")
    if not all(name in ds for name in positions):
        raise ValueError(
            "to_struphy writes Struphy orbit products with Cartesian marker "
            "positions (sample_x, sample_y, sample_z)"
        )
    if "species" in ds.dims:
        if ds.sizes["species"] != 1:
            raise ValueError(
                "to_struphy writes one Struphy orbit dataset per species; select "
                "a single species first"
            )
        ds = ds.isel(species=0, drop=True)
    markers = ds
    has_time = "t" in markers.dims
    expected = ("t", "marker") if has_time else ("marker",)
    if "sample" in markers.dims:
        markers = markers.rename({"sample": "marker"})
    renames = {
        "sample_x": "x",
        "sample_y": "y",
        "sample_z": "z",
        "sample_vx": "v1",
        "sample_vy": "v2",
        "sample_vz": "v3",
        "sample_weight": "weight",
        "sample_id": "id",
    }
    variables: dict[str, xr.DataArray] = {}
    for old in sample_names:
        if old not in renames:
            raise ValueError(
                f"Struphy orbits have no variable for {old!r}; expected Cartesian "
                "positions, sample_vx/vy/vz and sample_weight"
            )
        new = renames[old]
        array = markers[old]
        dims = tuple(str(dim) for dim in array.dims)
        if set(dims) == set(expected) and dims != expected:
            array = array.transpose(*expected)
        variable_attrs = dict(array.attrs)
        if new in _ORBIT_LABELS:
            label, description = _ORBIT_LABELS[new]
            variable_attrs.setdefault("label", label)
            variable_attrs.setdefault("long_name", label)
            variable_attrs.setdefault("description", description)
        variables[new] = array.copy()
        variables[new].attrs = variable_attrs
    orbit = xr.Dataset(variables)
    orbit.attrs = {"product": "orbits", "label": "marker orbits"}
    if has_time and "t" in markers.coords:
        orbit = orbit.assign_coords(t=markers["t"].copy())
    return orbit, sample_names


def to_struphy(ds: xr.Dataset | xr.DataArray) -> xr.Dataset:
    """Convert a mapped-grid dataset to Struphy's xarray conventions.

    Flux coordinates are renamed to ``eta1``, ``eta2``, ``eta3`` and their angles
    are scaled to the unit interval by the coordinate's ``period``; logical
    unit-cube coordinates stay as they are. Vector components ``x, y, z`` become
    Struphy's indices ``0, 1, 2``. Marker samples become a Struphy orbit Dataset
    with ``x``, ``y``, ``z``, ``v1``, ``v2``, ``v3``, ``weight`` (and ``id`` when
    present) on ``(t, marker)``. Global plasma-data layout and provenance
    attributes are dropped.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        A dataset in the mapped-grid layout (with or without provenance).

    Returns
    -------
    xarray.Dataset
        The data with Struphy's logical dimensions, component indices and orbit
        variable names. Orbit-only datasets carry ``product="orbits"`` and
        ``label="marker orbits"``.

    Raises
    ------
    FormatError
        If ``ds`` does not follow the mapped-grid layout.
    ValueError
        If the marker samples are not Cartesian, contain an unsupported variable
        or a dataset with several species is converted to a single orbit product.
    """
    if _is_dataarray(ds):
        ds = ds.to_dataset(name=str(ds.name or "value"))
    if not isinstance(ds, xr.Dataset):
        raise TypeError(f"expected an xarray.Dataset, got {type(ds).__name__}")
    check_mapped_grid(ds, require_provenance=False)
    dim_names = {str(dim) for dim in ds.dims}
    flux_dims = [dim for dim in MAPPED_SPATIAL if dim in dim_names]
    if flux_dims:
        out = _to_eta(ds, flux_dims)
    else:
        out = ds.copy()
    if "component" in out.coords:
        values = tuple(str(value) for value in out["component"].values)
        attrs = dict(out["component"].attrs)
        if values == ("x", "y", "z"):
            out = out.assign_coords(component=("component", [0, 1, 2], attrs))
        elif values == ("0", "1", "2"):
            out = out.assign_coords(component=("component", [0, 1, 2], attrs))

    sample_names = [
        str(name) for name in out.data_vars if str(name).startswith("sample_")
    ]
    grid_names = [
        str(name) for name in out.data_vars if not str(name).startswith("sample_")
    ]
    orbit = xr.Dataset()
    if sample_names:
        orbit, _ = _markers_to_struphy(out)
    if grid_names:
        grid = out[grid_names]
        grid.attrs = _struphy_attrs(out.attrs)
        if sample_names:
            combined = xr.merge(
                [grid, orbit],
                join="outer",
                compat="no_conflicts",
                combine_attrs="drop_conflicts",
            )
            combined.attrs = grid.attrs
            return combined
        return grid
    return orbit
