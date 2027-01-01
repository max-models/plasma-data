"""The output of a run, read the same way from every code: :class:`RunOutput`.

A code's ``run()`` returns a subclass that knows where its products are (files on disk, an
in-memory store, the arrays of a steady model) and reads one as an ``xarray.DataArray``;
this base class gives every code the same reading interface on top::

    out = sim.run()
    out.keys()                          # the products
    phi = out.evaluate("potential", t=-1, x=0.5)
    phi = out.evaluate("potential", t="20 ns").unit.to("kV", x="cm")
    out.scalars                         # every scalar product
    ds = out.dataset()                  # the run in the shared output format
    out.to_netcdf("run.nc")
    out.plot("potential", t=0)          # its figures, with plasma-plots

Products of a time-dependent run have a leading ``t`` dimension; the products of a steady
run (beamtracer's ``BeamOptics``) have none. Both work with :meth:`evaluate`, :meth:`dataset`
and :meth:`to_netcdf`; the grid products of a steady run become variables without ``t``.

Later, :func:`open_run` opens the folder of a run of any code again::

    out = plasma_data.open_run("runs/a")

A subclass implements :meth:`~RunOutput.keys` and :meth:`~RunOutput._read`, and may override
:attr:`~RunOutput.attrs` (frame, species, masses, charges, provenance), the unit spellings
:attr:`~RunOutput.format_units`, and
:meth:`~RunOutput._format_samples` (its marker snapshots) for :meth:`~RunOutput.dataset`.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from plasma_data._lazy import lazy_module
from plasma_data.compression import Tolerance
from plasma_data.output import AXES, FORMAT, write

if TYPE_CHECKING:
    import xarray as xr
    from plasma_plots.run_plots import RunPlots
else:
    xr = lazy_module("xarray")

#: the dims a variable of the format has after ``t``
FORMAT_DIMS = ("species", *AXES, "rho", "energy", "pitch")


#: the entry points with which an installed code says how to open its run folders
RUNS = "plasma_data.runs"
#: the file of a run folder that names the ``code`` which wrote it
RUN_FILE = "run.json"


class RunOutput(ABC):
    """The products of a run, a time series with a leading ``t`` dimension or steady.

    Subclasses implement :meth:`keys` and :meth:`_read`; everything else works on the arrays
    those return, whether time-dependent or not.
    """

    #: unit spellings that the format writes differently (``m^-3`` -> ``1/m^3``)
    format_units: ClassVar[Mapping[str, str]] = {}

    @abstractmethod
    def keys(self) -> tuple[str, ...]:
        """Return the names of the products, sorted."""

    @abstractmethod
    def _read(self, name: str) -> xr.DataArray:
        """Return the whole product ``name``: dims ``("t", ...)`` or steady, ``units`` in attrs.

        Raises ``KeyError`` for an unknown name.
        """

    @property
    def attrs(self) -> dict[str, Any]:
        """Return the run's attributes: frame, species, masses, charges, provenance.

        The species, masses and charges are lists in the same order (``species``,
        ``mass``, ``charge``); :meth:`dataset` keeps the rows of the species it has.
        """
        return {}

    def _format_samples(self) -> xr.Dataset | None:
        """Return the marker snapshots as ``(t, species, sample)`` variables, or ``None``.

        The variables are those of :func:`plasma_data.output.marker_samples` (``sample_x``,
        ``sample_vx``, ``sample_weight``, ``sample_id``, ...).
        """
        return None

    # Products ------------------------------------------------------------#

    def _select(
        self,
        array: xr.DataArray,
        name: str,
        t: Any,
        coordinates: Mapping[str, Any],
    ) -> xr.DataArray:
        """Select records by ``t`` and points along the other dims."""
        # also registers the accessor ``unit`` of the result
        from plasma_data.units import convert_point, select_records

        if t is not None:
            if "t" not in array.dims:
                raise ValueError(f"{name!r} is steady and has no 't' dimension")
            times = array["t"]
            t = select_records(t, times, times.attrs.get("units", "s"))
            if isinstance(t, (bool, np.bool_)):
                raise TypeError("t must be an index, a slice, a list or a time")
            if isinstance(t, (int, np.integer, slice)):
                array = array.isel(t=t)
            elif isinstance(t, (float, np.floating)):
                array = array.sel(t=float(t), method="nearest")
            else:
                indices = list(t)
                if not all(isinstance(i, (int, np.integer)) for i in indices):
                    raise TypeError("a list of t values must contain record indices")
                array = array.isel(t=indices)

        exact, interpolated = {}, {}
        for dim, value in coordinates.items():
            if dim not in array.dims:
                raise ValueError(
                    f"{dim!r} is not a dimension of {name!r}; its dimensions are "
                    f"{array.dims}"
                )
            coordinate = array.coords.get(dim)
            numeric = False
            if coordinate is not None and coordinate.dtype.kind in "fiu":
                numeric = True
                value = convert_point(value, coordinate, dim)
            is_number = (
                not isinstance(value, str) and np.asarray(value).dtype.kind in "fiu"
            )
            if numeric and is_number:
                interpolated[dim] = value
            else:
                exact[dim] = value
        if exact:
            array = array.sel(exact)
        if interpolated:
            array = array.interp(interpolated)
        return array

    def evaluate(
        self,
        name: str,
        t: Any = None,
        **coordinates: Any,
    ) -> xr.DataArray:
        """Return the product ``name`` as an ``xarray.DataArray``.

        ``t`` selects records: an integer, a slice or a list of integers by
        position (``t=-1`` is the last record and drops the ``t`` dim), a float
        by the nearest recorded time; a steady product has no ``t`` and refuses
        it. Other keyword arguments select along the product's other dims: a
        label (``species="electrons"``) is selected exactly, numbers on a
        coordinate axis (``x=0.5``, ``x=np.linspace(...)``) are interpolated
        linearly.

        A time or a place may have its unit, as a string or an astropy Quantity:
        ``t="20 ns"`` is the nearest record, ``t=[5, 10] * u.ns`` the nearest of each,
        ``t=slice("5 ns", "10 ns")`` the records between, and ``x="0.5 cm"`` is
        interpolated like the number. The accessor ``unit`` of the result converts it:
        ``out.evaluate("potential").unit.to("kV", x="cm")`` (:mod:`plasma_data.units`).
        """
        return self._select(self._read(name), name, t, coordinates)

    @property
    def scalars(self) -> xr.Dataset:
        """Return every scalar product (dims ``("t",)`` or none) as one Dataset."""
        import plasma_data.units  # noqa: F401  # the accessor ``unit`` of the result

        arrays = [self._read(name) for name in self.keys()]
        scalars = [array for array in arrays if array.dims in ((), ("t",))]
        return xr.merge(scalars, join="outer", combine_attrs="drop_conflicts")

    @property
    def plot(self) -> RunPlots:
        """Return the figures of the run, drawn by plasma-plots.

        ``out.plot`` lists the products and their figures, ``out.plot("potential", t=0)`` draws
        one and ``out.plot.save_all("figures")`` draws all. What a code adds of its own comes
        from :meth:`plot_overlays` and :meth:`plot_extras`.
        """
        try:
            from plasma_plots.run_plots import RunPlots
        except ImportError as error:
            raise ImportError(
                "the figures of a run need plasma-plots: uv pip install plasma-plots"
            ) from error
        return RunPlots(self)

    def plot_overlays(self, array: xr.DataArray) -> dict[str, Any]:
        """Return what the code draws over a map of ``array``, as the ``overlays`` of plasma-plots.

        ``array`` is the product with the dims that the map or the movie has left. A code with
        electrodes or walls returns them as ``{"geometry": shapes}``.
        """
        return {}

    def plot_extras(self) -> dict[str, Callable[[], Any]]:
        """Return the code's own figures of the run, by name; each function draws one."""
        return {}

    # The shared output format ---------------------------------------------#

    def _format_variable(self, name: str) -> xr.DataArray | None:
        """Return the product ``name`` as a variable of the format, or ``None``.

        Products whose dims are not ``species`` and grid axes, or that have no
        units, have no place in the format.
        """
        array = self._read(name)
        units = array.attrs.get("units")
        if units is None or not set(array.dims) <= {"t", *FORMAT_DIMS}:
            return None
        order = [dim for dim in ("t", *FORMAT_DIMS) if dim in array.dims]
        array = array.transpose(*order).rename(name)
        array.attrs = {**array.attrs, "units": self.format_units.get(units, units)}
        return array

    def dataset(
        self, samples: bool = True, frame_axes: str | None = None
    ) -> xr.Dataset:
        """Return the run's grid products and marker snapshots in the shared format.

        The products on the grid and the scalar
        products with units become variables over ``(t, species, x, y, z)``, without
        ``t`` when the run is steady; the other products (per surface, per column,
        ...) are left out. With ``samples``
        the marker snapshots of :meth:`_format_samples` are added, ``sample_id``
        padded with -1. The attributes are the run's :attr:`attrs`, with
        ``frame_axes`` if given; :func:`~plasma_data.output.validate` reports what a run
        without provenance or species masses and charges lacks.

        Parameters
        ----------
        samples : bool
            Whether to include the marker snapshots.
        frame_axes : str, optional
            The map of the dims to the device frame (see the format).

        Returns
        -------
        xarray.Dataset
            The run in the shared output format.
        """
        import plasma_data.units  # noqa: F401  # the accessor ``unit`` of the result

        variables = [self._format_variable(name) for name in self.keys()]
        ds = xr.merge(
            [variable for variable in variables if variable is not None],
            join="outer",
            combine_attrs="drop_conflicts",
        )
        sampled = self._format_samples() if samples else None
        if sampled is not None:
            ds = xr.merge([ds, sampled], join="outer", combine_attrs="drop_conflicts")
            if "sample_id" in ds:
                # the outer joins pad with NaN; the format pads the ids with -1
                ids = ds.sample_id
                ds["sample_id"] = ids.fillna(-1).astype(np.int64)
                ds["sample_id"].attrs = ids.attrs
        attrs = dict(self.attrs)
        species = attrs.pop("species", [])
        mass, charge = attrs.pop("mass", []), attrs.pop("charge", [])
        attrs.setdefault("Conventions", FORMAT)
        attrs.setdefault("frame", "cartesian")
        if "species" in ds.dims:
            index = {name: k for k, name in enumerate(species)}
            if all(str(name) in index for name in ds.species.values):
                rows = [index[str(name)] for name in ds.species.values]
                attrs["mass"] = [mass[k] for k in rows]
                attrs["charge"] = [charge[k] for k in rows]
        if frame_axes:
            attrs["frame_axes"] = frame_axes
        ds.attrs = attrs
        if "t" in ds.coords:
            ds.t.attrs.update(units="s", long_name="time")
        for axis in AXES:
            if axis in ds.coords:
                ds[axis].attrs["units"] = "m"
        for dim, units in (("rho", "1"), ("energy", "eV"), ("pitch", "1")):
            if dim in ds.coords:
                ds[dim].attrs["units"] = units
        return ds

    def to_netcdf(
        self,
        path: str | Path,
        *,
        compress: float | Tolerance | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Path:
        """Write :meth:`dataset` to the netCDF file ``path`` in the shared format.

        Parameters
        ----------
        path : str or Path
            The file to write.
        compress : float, Tolerance or mapping, optional
            The largest error of the variables, as in :func:`plasma_data.write`.
        **kwargs
            Passed to :meth:`dataset` (``samples``, ``frame_axes``).

        Returns
        -------
        Path
            The path written.
        """
        return write(self.dataset(**kwargs), path, compress=compress)

    def __repr__(self) -> str:
        """Return the class and the available products."""
        return f"{type(self).__name__}(products={list(self.keys())})"


def open_run(path: str | Path) -> RunOutput:
    """Open the folder of a run, whichever code wrote it.

    The folder's ``run.json`` names the code. A code takes part with an entry point of that name
    in the group ``plasma_data.runs``, a callable from the folder to its :class:`RunOutput`::

        [project.entry-points."plasma_data.runs"]
        picnic = "picnic.post_processing.output:Output"

    Parameters
    ----------
    path : str or Path
        The folder.

    Returns
    -------
    RunOutput
        The output of the code, as its own ``run()`` returns it.

    Raises
    ------
    FileNotFoundError
        If the folder has no ``run.json``.
    ValueError
        If that file does not name a code.
    ModuleNotFoundError
        If the code is not installed, or has no such entry point.

    Examples
    --------
    >>> out = plasma_data.open_run("runs/a")  # doctest: +SKIP
    >>> out.evaluate("potential", t=-1)  # doctest: +SKIP
    """
    folder = Path(path)
    try:
        info = json.loads((folder / RUN_FILE).read_text())
    except (FileNotFoundError, NotADirectoryError):
        raise FileNotFoundError(
            f"{folder} is not the folder of a run: it has no {RUN_FILE}"
        ) from None
    code = info.get("code") if isinstance(info, dict) else None
    if not code:
        raise ValueError(f"{folder / RUN_FILE} does not name the code of the run")
    found = {each.name: each for each in entry_points(group=RUNS)}
    if code not in found:
        raise ModuleNotFoundError(
            f"{folder} is a run of {code}, which is not installed here or cannot open "
            f"folders (installed codes that can: {', '.join(sorted(found)) or 'none'})"
        )
    return found[code].load()(folder)
