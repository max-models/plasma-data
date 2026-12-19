"""The layouts through plasma-plots: from_takeout, the run plots and the marker bridge."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data.output import FORMAT, marker_samples, provenance


@pytest.fixture
def run() -> xr.Dataset:
    """A small 2D run of two species in the output format."""
    t = np.array([0.0, 1e-9, 2e-9])
    x = np.linspace(0.0, 1e-2, 5)
    y = np.linspace(0.0, 4e-3, 3)
    rng = np.random.default_rng(0)
    samples = xr.concat(
        [
            xr.concat(
                [
                    marker_samples(
                        np.arange(4),
                        rng.uniform(size=(2, 4)),
                        rng.normal(size=(3, 4)),
                        np.ones(4),
                        num_samples=6,
                    )
                    for _ in range(2)
                ],
                dim="species",
            )
            for _ in t
        ],
        dim="t",
    )
    return xr.Dataset(
        {
            "density": (
                ("t", "species", "x", "y"),
                rng.uniform(size=(3, 2, 5, 3)) * 1e17,
                {"units": "1/m^3"},
            ),
            "potential": (("t", "x", "y"), rng.normal(size=(3, 5, 3)), {"units": "V"}),
            **{name: samples[name] for name in samples.data_vars},
        },
        coords={
            "t": ("t", t, {"units": "s"}),
            "species": ("species", ["electrons", "ions"]),
            "x": ("x", x, {"units": "m"}),
            "y": ("y", y, {"units": "m"}),
        },
        attrs={
            "Conventions": FORMAT,
            "frame": "cartesian",
            "mass": [9.109e-31, 6.6e-26],
            "charge": [-1.602e-19, 1.602e-19],
            **provenance("plasma-data"),
        },
    )


def test_plasma_plots_reads_the_output(tmp_path, run) -> None:
    plasma_plots = pytest.importorskip("plasma_plots")
    if not hasattr(plasma_plots, "from_takeout"):
        pytest.skip("plasma-plots' plasma-data reader is not on its devel branch yet")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    path = plasma_data.write(run, tmp_path / "run.nc")

    decorated = plasma_plots.from_takeout(path)
    assert {"X", "Y", "Z"} <= set(decorated.coords)
    assert decorated.density.attrs["label"] == "$n$"
    assert (
        decorated.potential.isel(t=-1)
        .plasma.plot.slice(x="x", y="y", coords="physical")
        .ax
        is not None
    )
    assert len(decorated.plasma.plot.density().axes) > 0
    assert len(decorated.plasma.plot.overview().axes) > 0

    markers = decorated.plasma.data.markers(snapshot=-1)
    assert markers.sizes["marker"] == 8
    assert (
        markers.plasma.plot.phase_space(x="x", v="vx", species="species").ax is not None
    )
