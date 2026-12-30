"""The amplitude, growth rate and frequency of one Fourier mode, from the output of any code.

Each function returns a function of an output, for the ``measure`` and ``products`` of a scan
(:func:`plasma_data.run_scan`, ``picnic.scan``, ``sapic.scan``)::

    from plasma_data.analysis.waves import amplitude, frequency, growth_rate

    ds = picnic.scan(cases, measure=growth_rate(mode=2), products={"wave": amplitude(mode=2)})
    ds.growth_rate  # [1/s] over the parameters of the scan

    growth_rate(mode=2)(output)  # of one run

They read ``output.dataset()``, which has the same names in every code. A mode is counted over the
length of the periodic box: mode 2 has two wavelengths in it. The other axes are averaged.

**Several numbers.** Give them as products, which can be single numbers, or call the functions in
your own ``measure``::

    products={"growth": growth_rate(mode=2), "omega": frequency(mode=2)}

**The window of the fit.** A growth rate needs a stretch of exponential growth. Without a
``window`` it starts when the mode is above twice its first level, and ends at 10, 20 or 50 % of its
largest amplitude: the first of them that gives two e-foldings, since the growth slows down before
the largest amplitude. For a wave that still grows at the end of the run, the end is the last
choice. One e-folding is enough where there are no two. Where the logarithm is no straight line, or
nothing grows, the rate is NaN. The rate has the window in its attributes ``start`` and ``stop``;
look at the amplitude before you trust one of a short window.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from plasma_plots.analysis import (
    GrowthPhase,
    detect_growth,
    oscillation_frequency,
    project_mode,
)

from plasma_data._lazy import lazy_module

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["amplitude", "frequency", "growth_rate"]

#: the growth starts above this many times the first level of the mode
_START = 2.0
#: where the fit can end, over the largest amplitude
_STOPS = (0.1, 0.2, 0.5)
#: the e-foldings that a fit should have, and those that it needs
_EFOLDS = (2.0, 1.0)
#: an oscillation needs this many zero crossings, 1.5 periods
_CROSSINGS = 4
#: the largest scatter of the zero crossings about equal distances, in half periods
_SCATTER = 0.15


def _length(field: xr.DataArray, axis: str) -> float:
    """Return the period of the box along an axis.

    The points are cell centres or nodes, and nodes can have both ends of the box. The values at
    the two ends are then the same at every time. So are those of a symmetric wave at the first and
    last centre, so points half a cell from the multiples of the spacing are taken as centres.
    """
    x = field[axis].values
    if x.size < 3:
        raise ValueError(f"a mode along {axis!r} needs at least 3 points, got {x.size}")
    step = float(x[-1] - x[0]) / (x.size - 1)
    if abs(x[0] / step % 1 - 0.5) < 1e-3:
        return step * x.size
    values = field.transpose(axis, ...).values
    spread = np.abs(values).max()
    both = spread > 0 and np.abs(values[0] - values[-1]).max() <= 1e-9 * spread
    return step * (x.size - 1 if both else x.size)


def _mode(
    out: Any,
    mode: int,
    product: str,
    axis: str,
    species: str | None,
    length: float | None,
) -> xr.DataArray:
    """Return the complex amplitude of a mode over the time."""
    ds = out.dataset(samples=False)
    if product not in ds:
        raise KeyError(f"no {product!r} in the output; it has {sorted(map(str, ds))}")
    field = ds[product]
    if "species" in field.dims:
        if species is None:
            raise ValueError(
                f"{product!r} is of several species, give one as species=...: "
                f"{field.species.values.tolist()}"
            )
        field = field.sel(species=species)
    for dim in ("t", axis):
        if dim not in field.dims:
            raise ValueError(f"{product!r} has no dimension {dim!r}, only {field.dims}")
    field = field.mean([dim for dim in field.dims if dim not in ("t", axis)])
    period = _length(field, axis) if length is None else float(length)
    if not 1 <= mode < field.sizes[axis] / 2:
        raise ValueError(
            f"mode {mode} is not on the {field.sizes[axis]} points along {axis!r}"
        )
    found = project_mode(field, dim=axis, number=mode, kind="complex", period=period)
    units = field.attrs.get("units")
    return found.reset_coords(drop=True).assign_attrs({"units": units} if units else {})


def _named(name: str, function: Callable[[Any], xr.DataArray]) -> Any:
    """Return a function with the name that its result has in a scan."""
    function.__name__ = function.__qualname__ = name
    return function


def amplitude(
    mode: int,
    *,
    product: str = "potential",
    axis: str = "x",
    species: str | None = None,
    length: float | None = None,
) -> Callable[[Any], xr.DataArray]:
    """Return a function that gives the amplitude of a mode over the time.

    Parameters
    ----------
    mode : int
        The number of wavelengths in the box.
    product : str, optional
        The field, by its name in the shared output format. Default: ``"potential"``.
    axis : str, optional
        The periodic axis along which the mode is counted. Default: ``"x"``.
    species : str, optional
        The species, for a product that has one for each, such as ``"density"``.
    length : float, optional
        The length of the box [m]. Default: that of the grid. Its last point is the end of the
        box if the field has the same values there as at the first one.

    Returns
    -------
    callable
        ``function(output)`` returns ``a`` of ``a cos(k x + phase)`` over ``t``, in the units of the
        product.
    """

    def measure(out: Any) -> xr.DataArray:
        found = _mode(out, mode, product, axis, species, length)
        return (
            abs(found)
            .rename("amplitude")
            .assign_attrs(
                found.attrs, long_name=f"amplitude of mode {mode} of the {product}"
            )
        )

    return _named("amplitude", measure)


def _growth(series: xr.DataArray) -> GrowthPhase | None:
    """Return the fit over the first window that is long enough (see the module)."""
    last = int(np.argmax(series.values))
    grows_on = last >= series.size - 1 - series.size // 50
    stops = (*_STOPS, 1.0) if grows_on else _STOPS
    for efolds in _EFOLDS:
        for stop in stops:
            fit = detect_growth(series, start=_START, stop=stop, min_efolds=efolds)
            if fit is not None:
                return fit
    return None


def growth_rate(
    mode: int,
    *,
    window: tuple[float, float] | None = None,
    product: str = "potential",
    axis: str = "x",
    species: str | None = None,
    length: float | None = None,
) -> Callable[[Any], xr.DataArray]:
    """Return a function that gives the growth rate of a mode [1/s].

    Parameters
    ----------
    mode : int
        The number of wavelengths in the box.
    window : (float, float), optional
        The first and last time of the fit [s]; the rate in it can be negative, for a damped wave.
        Default: a stretch of exponential growth, looked for as the module says.
    product, axis, species, length
        As in :func:`amplitude`.

    Returns
    -------
    callable
        ``function(output)`` returns the rate, NaN where nothing grows, with the window of the fit
        in the attributes ``start`` and ``stop`` [s].

    Examples
    --------
    >>> from plasma_data.analysis.waves import growth_rate
    >>> growth_rate(mode=2).__name__
    'growth_rate'
    """

    def measure(out: Any) -> xr.DataArray:
        found = _mode(out, mode, product, axis, species, length)
        series = abs(found)
        rate, attrs = np.nan, {}
        if window is None:
            fit = _growth(series)
            if fit is not None:
                rate, attrs = fit.rate, {"start": fit.start, "stop": fit.stop}
        else:
            part = series.sel(t=slice(*window))
            part = part[part.values > 0]
            if part.size < 3:
                raise ValueError(
                    f"the window {window} s has {part.size} records of the mode, a fit needs 3"
                )
            rate = np.polyfit(part.t.values - part.t.values[0], np.log(part.values), 1)[
                0
            ]
            attrs = {"start": float(part.t[0]), "stop": float(part.t[-1])}
        name = f"growth rate of mode {mode}"
        return xr.DataArray(rate, attrs={"units": "1/s", "long_name": name, **attrs})

    return _named("growth_rate", measure)


def frequency(
    mode: int,
    *,
    window: tuple[float | None, float | None] = (None, None),
    product: str = "potential",
    axis: str = "x",
    species: str | None = None,
    length: float | None = None,
) -> Callable[[Any], xr.DataArray]:
    """Return a function that gives the angular frequency of a mode [rad/s].

    It comes from the zero crossings of the mode, so growth and damping do not matter, and it works
    for a standing and for a travelling wave.

    Parameters
    ----------
    mode : int
        The number of wavelengths in the box.
    window : (float or None, float or None), optional
        The first and last time that count [s]. Default: the whole run.
    product, axis, species, length
        As in :func:`amplitude`.

    Returns
    -------
    callable
        ``function(output)`` returns the frequency, NaN for fewer than 1.5 periods or where the
        crossings are not at equal distances, as those of noise.
    """

    def measure(out: Any) -> xr.DataArray:
        found = _mode(out, mode, product, axis, species, length).sel(t=slice(*window))
        # a standing wave is zero at all times for the wrong phase in space: turn to the larger part
        phase = np.angle(np.sum(found.values**2)) / 2
        series = (found * np.exp(-1j * phase)).real
        fit = oscillation_frequency(series, detrend=False)
        omega = np.nan
        if fit is not None and fit.times.size >= _CROSSINGS:
            number = np.arange(fit.times.size)
            line = np.polyval(np.polyfit(number, fit.times, 1), number)
            if np.std(fit.times - line) < _SCATTER * fit.period / 2:
                omega = fit.omega
        name = f"frequency of mode {mode}"
        return xr.DataArray(omega, attrs={"units": "rad/s", "long_name": name})

    return _named("frequency", measure)
