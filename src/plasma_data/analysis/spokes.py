r"""Spoke detection and averages conditioned on the spoke phase.

A rotating spoke is a travelling ionization wave along the periodic (azimuthal) axis
of an E x B discharge. :func:`detect_spoke` finds it in a field sampled over time and
azimuth near the target (the density or the ionization rate, ``field[t, y]``): the
azimuthal Fourier coefficient ``c_m(t)`` of every mode ``m`` (``m`` wavelengths in the
period ``L``), the dominant mode (the largest time-averaged ``|c_m|^2``, ``m >= 1``),
its phase ``arg c_m(t)`` unwrapped in time and, from a straight-line fit of that phase,
the angular frequency and the phase velocity. A field ``A cos(k y - omega t)`` with
``k = 2 pi m / L`` has ``arg c_m = -omega t``, so the phase velocity
``omega / k`` is positive towards ``+y``.

The *spoke phase* of a point ``(t, y)`` is ``psi = k (y - y_0) + arg c_m(t)``, wrapped
to ``[-pi, pi)``: 0 on the crest of the mode, ``+-pi`` midway between two spokes. It
follows the spoke at its instantaneous position, so a spoke that speeds up or slows
down keeps its phase. :func:`conditional_average` bins any quantity over ``(t, y)``
(the target flux, the impact energy, the sputtered flux of
picnic's ``TargetRecorder``) by the spoke phase, and
:func:`spoke_modulation` reads the modulation off it: the depth ``d`` and the phase
shift ``delta`` of ``Q = <Q> (1 + d cos(psi - delta))`` from the first harmonic of the
samples, and the share of the flux the spoke carries above the mean::

    near = moments["density"].sel(species="ions").sel(x=slice(0, 2e-3)).mean("x")
    spoke = detect_spoke(near)
    spoke.mode, spoke.phase_velocity
    modulation = spoke_modulation(target["particle_flux"].sel(species="ions"), spoke)

The phase is tracked between samples, so the record must sample the spoke at least
twice per passage of a crest (``|omega| dt < pi``); :func:`detect_spoke` warns when the
phase jumps by more than ``pi / 2`` between two samples.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from plasma_data._lazy import lazy_module

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "Spoke",
    "conditional_average",
    "detect_spoke",
    "spoke_modulation",
]


def _wrap(phase: np.ndarray) -> np.ndarray:
    """Return ``phase`` wrapped to ``[-pi, pi)``."""
    return (phase + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class Spoke:
    """The dominant azimuthal mode of a field over time, tracked in phase.

    Attributes
    ----------
    mode : int
        The number of wavelengths ``m`` in the period (the spoke count).
    length : float
        The period along the azimuth, m.
    origin : float
        The azimuth ``y_0`` of the first sample, where the phase is measured from, m.
    times : numpy.ndarray
        The times of the samples, s.
    phase : numpy.ndarray
        ``arg c_m(t)`` unwrapped in time, rad.
    amplitude : float
        ``<2 |c_m|> / <c_0>``: the relative amplitude of the mode in the field.
    """

    mode: int
    length: float
    origin: float
    times: np.ndarray
    phase: np.ndarray
    amplitude: float

    @property
    def wavenumber(self) -> float:
        """Return ``k = 2 pi m / L``, rad/m."""
        return 2.0 * np.pi * self.mode / self.length

    @property
    def wavelength(self) -> float:
        """Return ``L / m``, m."""
        return self.length / self.mode

    @property
    def angular_frequency(self) -> float:
        """Return ``omega``, minus the slope of the straight-line fit of the phase, rad/s."""
        if self.times.size < 2:
            return float("nan")
        slope = np.polyfit(self.times, self.phase, 1)[0]
        return float(-slope)

    @property
    def frequency(self) -> float:
        """Return ``|omega| / 2 pi``, the rate at which crests pass a point, Hz."""
        return abs(self.angular_frequency) / (2.0 * np.pi)

    @property
    def phase_velocity(self) -> float:
        """Return ``omega / k``, m/s, positive towards ``+y``."""
        return self.angular_frequency / self.wavenumber

    @property
    def direction(self) -> int:
        """Return the sign of the phase velocity: +1 towards ``+y``, -1 back, 0 at rest."""
        return int(np.sign(self.phase_velocity))

    def phase_at(self, t: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Return the spoke phase ``psi`` in ``[-pi, pi)`` at times ``t`` and azimuths ``y``.

        ``t`` and ``y`` broadcast; the phase is interpolated linearly between the
        samples (held at the ends).
        """
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)
        offset = np.interp(t, self.times, self.phase)
        return _wrap(self.wavenumber * (y - self.origin) + offset)

    def summary(self) -> dict[str, float]:
        """Return the mode, wavelength (m), phase velocity (m/s), frequency (Hz), amplitude."""
        return {
            "mode": self.mode,
            "wavelength": self.wavelength,
            "phase_velocity": self.phase_velocity,
            "frequency": self.frequency,
            "amplitude": self.amplitude,
        }


def _time_azimuth(
    quantity: xr.DataArray, time: str, azimuth: str
) -> tuple[xr.DataArray, list[str]]:
    """Return ``quantity`` with ``time`` and ``azimuth`` leading, and the other dims."""
    missing = {time, azimuth} - set(map(str, quantity.dims))
    if missing:
        raise ValueError(f"the quantity has no dims {sorted(missing)}")
    rest = [str(dim) for dim in quantity.dims if dim not in (time, azimuth)]
    return quantity.transpose(time, azimuth, *rest), rest


def detect_spoke(
    field: xr.DataArray,
    *,
    time: str = "t",
    azimuth: str = "y",
    length: float | None = None,
    max_mode: int | None = None,
) -> Spoke:
    """Return the dominant azimuthal mode of ``field[t, y]`` and its phase over time.

    Parameters
    ----------
    field : xarray.DataArray
        The field over the dims ``time`` and ``azimuth`` only, on a uniform azimuthal
        grid periodic over ``length`` (the last point is not repeated).
    time : str, optional
        The time dim. Default: ``"t"``.
    azimuth : str, optional
        The azimuthal dim. Default: ``"y"``.
    length : float, optional
        The period along the azimuth, m. Default: the number of points times their
        spacing.
    max_mode : int, optional
        The largest mode considered. Default: half the number of points.

    Returns
    -------
    Spoke
        The mode, its phase over time and its amplitude.
    """
    ordered, rest = _time_azimuth(field, time, azimuth)
    if rest:
        raise ValueError(f"select or average the dims {rest} first")
    values = np.asarray(ordered.values, dtype=float)
    times = np.asarray(ordered[time].values, dtype=float)
    y = np.asarray(ordered[azimuth].values, dtype=float)
    num = y.size
    if num < 3:
        raise ValueError("the azimuth needs at least 3 points")
    if length is None:
        length = float(num * (y[1] - y[0]))
    coefficients = np.fft.rfft(values, axis=1) / num
    top = num // 2 if max_mode is None else min(int(max_mode), num // 2)
    if top < 1:
        raise ValueError("max_mode must be >= 1")
    power = np.mean(np.abs(coefficients[:, 1 : top + 1]) ** 2, axis=0)
    mode = int(np.argmax(power)) + 1
    phase = np.unwrap(np.angle(coefficients[:, mode]))
    if times.size > 1 and np.max(np.abs(np.diff(phase))) > 0.5 * np.pi:
        warnings.warn(
            "the spoke phase jumps by more than pi/2 between samples: sample more "
            "often, or the phase velocity may alias",
            stacklevel=2,
        )
    mean = float(np.mean(coefficients[:, 0].real))
    amplitude = float(2.0 * np.mean(np.abs(coefficients[:, mode])) / mean)
    return Spoke(
        mode=mode,
        length=float(length),
        origin=float(y[0]),
        times=times,
        phase=phase,
        amplitude=amplitude,
    )


def _phase_bins(bins: int) -> np.ndarray:
    """Return the ``bins + 1`` edges of the spoke phase in ``[-pi, pi]``."""
    if int(bins) < 2:
        raise ValueError("bins must be >= 2")
    return np.linspace(-np.pi, np.pi, int(bins) + 1)


def _samples(
    quantity: xr.DataArray, spoke: Spoke, time: str, azimuth: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return the spoke phase ``(n,)`` and the values ``(n, rest)`` of every sample."""
    ordered, rest = _time_azimuth(quantity, time, azimuth)
    t = np.asarray(ordered[time].values, dtype=float)
    y = np.asarray(ordered[azimuth].values, dtype=float)
    psi = spoke.phase_at(t[:, None], y[None, :]).reshape(-1)
    values = np.asarray(ordered.values, dtype=float).reshape(psi.size, -1)
    return psi, values, rest


def conditional_average(
    quantity: xr.DataArray,
    spoke: Spoke,
    *,
    bins: int = 16,
    time: str = "t",
    azimuth: str = "y",
) -> xr.DataArray:
    """Return the average of ``quantity`` over ``(t, y)`` in bins of the spoke phase.

    Parameters
    ----------
    quantity : xarray.DataArray
        Any quantity over ``time`` and ``azimuth`` (and other dims, such as
        ``species``, kept); NaN samples (a bin without impacts) are left out.
    spoke : Spoke
        The spoke from :func:`detect_spoke`.
    bins : int, optional
        The number of phase bins over ``[-pi, pi)``. Default: 16.
    time : str, optional
        The time dim. Default: ``"t"``.
    azimuth : str, optional
        The azimuthal dim. Default: ``"y"``.

    Returns
    -------
    xarray.DataArray
        Over the dim ``phase`` (the bin centres, rad; 0 on the spoke crest) and the
        other dims of ``quantity``, with its attributes; NaN in a bin with no sample.
    """
    edges = _phase_bins(bins)
    psi, values, rest = _samples(quantity, spoke, time, azimuth)
    index = np.clip(np.digitize(psi, edges) - 1, 0, edges.size - 2)
    finite = np.isfinite(values)
    sums = np.zeros((edges.size - 1, values.shape[1]))
    counts = np.zeros_like(sums)
    np.add.at(sums, index, np.where(finite, values, 0.0))
    np.add.at(counts, index, finite.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / counts, np.nan)
    shape = [edges.size - 1] + [quantity.sizes[dim] for dim in rest]
    coords = {
        "phase": (
            "phase",
            0.5 * (edges[1:] + edges[:-1]),
            {"units": "rad", "long_name": r"spoke phase $\psi$"},
        )
    }
    coords.update({dim: quantity[dim] for dim in rest if dim in quantity.coords})
    return xr.DataArray(
        mean.reshape(shape),
        dims=("phase", *rest),
        coords=coords,
        attrs=dict(quantity.attrs),
        name=quantity.name,
    )


def spoke_modulation(
    quantity: xr.DataArray,
    spoke: Spoke,
    *,
    bins: int = 16,
    time: str = "t",
    azimuth: str = "y",
) -> xr.Dataset:
    r"""Return how strongly ``quantity`` follows the spoke.

    The mean ``<Q>`` over the samples of ``(t, y)``; from the phase-averaged profile
    ``P(psi)`` (:func:`conditional_average`, so samples missing at random do not bias
    it) the first harmonic ``h = <P e^{-i psi}>``, which gives the depth ``d = 2 |h| /
    (<P> sinc(1 / bins))`` (the sinc undoes the averaging over a bin) and the shift
    ``delta = -arg h`` of ``Q = <Q> (1 + d cos(psi - delta))`` (``delta > 0``: the
    peak of ``Q`` lies ahead of the crest, towards larger phase); the peak over the
    mean, the *excess fraction* ``sum (P - <P>)_+ / sum P``, the share of the flux
    the spoke carries above the mean (``d / pi`` for a cosine), and the *above-mean
    fraction*, the share of the flux in the phases where ``P > <P>`` (``1/2 + d /
    pi`` for a cosine).

    Parameters
    ----------
    quantity : xarray.DataArray
        Any quantity over ``time`` and ``azimuth`` (and other dims, kept).
    spoke : Spoke
        The spoke from :func:`detect_spoke`.
    bins : int, optional
        The number of phase bins of the profile. Default: 16.
    time : str, optional
        The time dim. Default: ``"t"``.
    azimuth : str, optional
        The azimuthal dim. Default: ``"y"``.

    Returns
    -------
    xarray.Dataset
        ``profile`` over ``phase`` (and the other dims), and over the other dims
        ``mean``, ``modulation_depth``, ``phase_shift`` (rad), ``peak_to_mean``,
        ``excess_fraction`` and ``above_mean_fraction``; the spoke's
        :meth:`Spoke.summary` in the attributes.
    """
    profile = conditional_average(
        quantity, spoke, bins=bins, time=time, azimuth=azimuth
    )
    _, values, rest = _samples(quantity, spoke, time, azimuth)
    mean = np.nanmean(values, axis=0)
    p = np.asarray(profile.transpose("phase", *rest).values).reshape(bins, -1)
    filled = np.isfinite(p)
    centres = profile["phase"].values[:, None]
    harmonic = np.where(filled, p * np.exp(-1j * centres), 0.0).sum(axis=0)
    p_mean = np.nanmean(p, axis=0)
    p_total = np.nansum(p, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        harmonic = harmonic / filled.sum(axis=0)
        depth = 2.0 * np.abs(harmonic) / (p_mean * np.sinc(1.0 / bins))
        shift = -np.angle(harmonic)
        peak = np.nanmax(p, axis=0) / p_mean
        excess = np.nansum(np.maximum(p - p_mean, 0.0), axis=0) / p_total
        above = np.nansum(np.where(p > p_mean, p, 0.0), axis=0) / p_total
    shape = [quantity.sizes[dim] for dim in rest]
    coords = {dim: quantity[dim] for dim in rest if dim in quantity.coords}
    units = quantity.attrs.get("units", "1")

    def variable(value: np.ndarray, unit: str, long_name: str) -> xr.DataArray:
        return xr.DataArray(
            np.asarray(value).reshape(shape),
            dims=rest,
            coords=coords,
            attrs={"units": unit, "long_name": long_name},
        )

    return xr.Dataset(
        {
            "profile": profile,
            "mean": variable(mean, units, "mean over time and azimuth"),
            "modulation_depth": variable(depth, "1", "modulation depth $d$"),
            "phase_shift": variable(shift, "rad", r"phase shift $\delta$"),
            "peak_to_mean": variable(peak, "1", "peak over mean of the profile"),
            "excess_fraction": variable(
                excess, "1", "share of the flux above the mean"
            ),
            "above_mean_fraction": variable(
                above, "1", "share of the flux where it exceeds the mean"
            ),
        },
        attrs=spoke.summary(),
    )
