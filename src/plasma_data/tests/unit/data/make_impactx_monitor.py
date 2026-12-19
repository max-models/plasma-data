"""Make ``impactx_monitor.h5``: eight H- markers through ImpactX, for test_openpmd.py.

Run with ImpactX 26.11 (conda-forge ``impactx``, no MPI) and plasma-data installed, in an
empty folder::

    python make_impactx_monitor.py

ImpactX loads the markers from ``beam_markers_to_impactx``, writes them at a beam monitor,
tracks them through a 0.3 m exact drift and writes them again: two steps (1 and 3) of
``diags/openPMD/mon.h5``, which is copied here as ``impactx_monitor.h5``.
"""

import shutil
from pathlib import Path

import numpy as np

from plasma_data import beam_markers
from plasma_data.openpmd import beam_markers_to_impactx

H_MINUS = 1.67444380269278e-27  # kg
DURATION = 2.84e-9  # s, one period at 352 MHz


def markers():
    """Eight H- markers at 75 keV, slightly off the plane x = 0, as in the test."""
    k = np.arange(8.0)
    speed = np.sqrt(2.0 * 75e3 * 1.602176634e-19 / H_MINUS)
    position = np.vstack([1e-5 * (k - 3.5), 1e-3 * np.sin(k), 1e-3 * np.cos(2 * k)])
    velocity = np.vstack(
        [speed * (1.0 + 1e-3 * np.cos(k)), 1e4 * np.sin(3 * k), -1e4 * np.cos(k)]
    )
    return beam_markers(
        position, velocity, 1e18, mass=H_MINUS, state="-", relativistic=True
    )


if __name__ == "__main__":
    from impactx import ImpactX, elements, push

    beam_markers_to_impactx(markers(), "markers.h5", duration=DURATION)
    sim = ImpactX()
    sim.space_charge = False
    sim.init_grids()
    push(sim.beam, elements.Source("openPMD", "markers.h5", load_ref_particle=True))
    monitor = elements.BeamMonitor("mon", backend="h5")
    sim.lattice.extend([monitor, elements.ExactDrift(name="d", ds=0.3), monitor])
    sim.track_particles()
    sim.finalize()
    shutil.copy("diags/openPMD/mon.h5", Path(__file__).with_name("impactx_monitor.h5"))
