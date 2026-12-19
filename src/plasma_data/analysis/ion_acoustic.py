r"""The ion-acoustic wave of a run: its kinetic root and the mode recorded by a run.

The frequency and the damping (or growth) of the ion mode of Maxwellian electrons and ions
are the root of

.. math::

    1 + \frac{1 + \zeta_e Z(\zeta_e)}{k^2 \lambda_{De}^2}
      + \frac{T_e}{T_i}\,\frac{1 + \zeta_i Z(\zeta_i)}{k^2 \lambda_{De}^2} = 0,
    \qquad \zeta_s = \frac{\omega - k u_s}{\sqrt 2\, k v_{ts}},

with :math:`Z` the plasma dispersion function and :math:`u_e` an optional electron drift.
The root is solved by :func:`plasma_plots.theory.kinetic.solve_dispersion` with the drifting
Maxwellians of that module (:func:`ion_acoustic_root`); :func:`measure` reads the frequency
and the damping rate off the recorded Fourier coefficient of a run's ion mode. Frequencies
are in ``omega_pe``, wavenumbers in ``1 / lambda_De`` and speeds in electron thermal
speeds.

The kinetic theory itself lives in plasma-plots (``plasma-data[analysis]`` installs it); this
module keeps the run-level pieces, so the two do not drift apart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from plasma_plots.theory.kinetic import (
    Maxwellian,
    electrostatic_dielectric,
    solve_dispersion,
)

from plasma_data._lazy import lazy_module

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["ion_acoustic_root", "measure"]


def ion_acoustic_root(
    k: float, temperature_ratio: float, mass_ratio: float, drift: float = 0.0
) -> complex:
    """Return the ion-acoustic root ``omega`` [omega_pe] of the kinetic dispersion relation.

    Parameters
    ----------
    k : float
        The wavenumber in ``1 / lambda_De``.
    temperature_ratio : float
        ``T_e / T_i``.
    mass_ratio : float
        ``m_i / m_e``.
    drift : float, optional
        The electron drift in electron thermal speeds. Default: ``0.0``.

    Returns
    -------
    complex
        The root found from the fluid guess ``k c_s / sqrt(1 + k^2 lambda_De^2)``
        (``c_s`` the cold ion sound speed); its imaginary part is the damping
        rate (negative) or the growth rate.

    See Also
    --------
    plasma_plots.theory.kinetic.ion_acoustic : The root without a drift.

    Examples
    --------
    >>> round(ion_acoustic_root(0.1, 10.0, 1836.0).real, 5)
    0.00218
    """
    species = (
        Maxwellian(drift=drift),
        Maxwellian.ions(mass_ratio=mass_ratio, temperature_ratio=temperature_ratio),
    )
    guess = k * np.sqrt(1.0 / mass_ratio) / np.sqrt(1.0 + k**2)
    return complex(
        solve_dispersion(
            lambda omega, wavenumber: electrostatic_dielectric(
                omega, wavenumber, species
            ),
            k,
            guess,
            continuation=False,
        )
    )


def measure(result: xr.Dataset, start: float = 0.25) -> tuple[float, float]:
    """Return the frequency and the damping rate of the ion mode of a run.

    Parameters
    ----------
    result : xarray.Dataset
        The run: ``mode_real`` and ``mode_imag``, the Fourier coefficient of the ion
        mode against ``t`` (in any time unit; the rates come out in its inverse).
    start : float, optional
        The wave periods skipped before the fit (all the samples are used when
        fewer than three remain). Default: ``0.25``.

    Returns
    -------
    tuple of float
        The frequency, the slope of the unwrapped phase, and the damping rate,
        the slope of the log of the magnitude (negative for a damped wave).
    """
    mode = result["mode_real"].values + 1j * result["mode_imag"].values
    times = result["t"].values
    period = 2.0 * np.pi / abs(np.polyfit(times, np.unwrap(np.angle(mode)), 1)[0])
    window = times >= start * period
    if np.count_nonzero(window) < 3:
        window = np.ones_like(times, dtype=bool)
    frequency = -np.polyfit(times[window], np.unwrap(np.angle(mode[window])), 1)[0]
    damping = np.polyfit(times[window], np.log(np.abs(mode[window])), 1)[0]
    return float(frequency), float(damping)
