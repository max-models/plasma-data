"""The amplitude, growth rate and frequency of a mode of made-up waves."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from plasma_data import RunOutput
from plasma_data.analysis.waves import amplitude, frequency, growth_rate

LENGTH, TIMES = 0.5, np.linspace(0.0, 100e-9, 201)
#: a mode of three cells of the grid, and its rate and frequency
RATE, OMEGA = 1e8, 6e8


class Fields(RunOutput):
    """Products over (t, x, y)."""

    def __init__(self, **fields):
        self.fields = fields

    def keys(self):
        return tuple(self.fields)

    def _read(self, name):
        return self.fields[name]


def output(values, points="centres", cells=32, noise=0.0, seed=1):
    """A potential ``values(t, x)`` with another mode and a mean over y."""
    x = np.arange(cells + (points == "both ends")) * LENGTH / cells
    if points == "centres":
        x = x + LENGTH / cells / 2
    y = np.arange(4) * 0.1
    t = TIMES[:, None]
    line = values(t, x) + 5.0 + 3.0 * np.cos(2 * np.pi * x / LENGTH + 1)
    line = line + noise * np.random.default_rng(seed).normal(size=line.shape)
    if points == "both ends":
        line[:, -1] = line[:, 0]
    field = line[..., None] + np.sin(2 * np.pi * y / 0.4)
    potential = xr.DataArray(
        field,
        dims=("t", "x", "y"),
        coords={"t": TIMES, "x": x, "y": y},
        attrs={"units": "V"},
    )
    return Fields(potential=potential)


def k(mode):
    return 2 * np.pi * mode / LENGTH


POINTS = pytest.mark.parametrize("points", ["centres", "nodes", "both ends"])


@POINTS
def test_the_amplitude_on_every_kind_of_grid(points):
    out = output(lambda t, x: 0.3 * (1 + t / 1e-7) * np.cos(k(3) * x + 0.7), points)
    found = amplitude(3)(out)
    assert found.dims == ("t",)
    assert found.attrs["units"] == "V"
    np.testing.assert_allclose(found, 0.3 * (1 + TIMES / 1e-7), rtol=1e-10)
    np.testing.assert_allclose(amplitude(3, length=LENGTH)(out), found)


def test_a_symmetric_wave_on_centres_has_the_length_of_its_box():
    x = (np.arange(32) + 0.5) * LENGTH / 32
    wave = np.cos(k(1) * x) * np.ones((TIMES.size, 1))
    wave[:, -1] = wave[:, 0]  # the same up to rounding, here exactly
    field = xr.DataArray(
        wave, dims=("t", "x"), coords={"t": TIMES, "x": x}, attrs={"units": "V"}
    )
    np.testing.assert_allclose(amplitude(1)(Fields(potential=field)), 1.0, rtol=1e-10)


@POINTS
def test_the_rate_of_a_wave_that_saturates(points):
    def wave(t, x):
        size = 1e-3 * np.exp(RATE * t)
        return size / np.sqrt(1 + (size / 2) ** 4) * np.cos(k(2) * x)

    found = growth_rate(2)(output(wave, points, noise=2e-3))
    assert found.item() == pytest.approx(RATE, rel=0.05)
    assert found.attrs["units"] == "1/s"
    assert 0 < found.attrs["start"] < found.attrs["stop"] < 80e-9


def test_the_rate_of_a_wave_that_still_grows_at_the_end():
    # 1.6 e-foldings above the first level, too few for an earlier end
    out = output(lambda t, x: np.exp(2.3e7 * t) * np.cos(k(2) * x))
    found = growth_rate(2)(out)
    assert found.item() == pytest.approx(2.3e7, rel=0.2)
    assert found.attrs["stop"] == TIMES[-1]


@pytest.mark.parametrize(
    "wave",
    [
        lambda t, x: 0 * t * x,
        lambda t, x: np.cos(OMEGA * t) * np.cos(k(2) * x),
        lambda t, x: np.exp(-RATE * t) * np.cos(k(2) * x),
    ],
    ids=["noise", "stable", "damped"],
)
def test_what_does_not_grow_has_no_rate(wave):
    for seed in range(20):
        assert np.isnan(growth_rate(2)(output(wave, noise=0.05, seed=seed)))


def test_the_rate_in_a_given_window():
    out = output(lambda t, x: np.exp(-3e7 * t) * np.cos(k(2) * x))
    found = growth_rate(2, window=(9.9e-9, 50.1e-9))(out)
    assert found.item() == pytest.approx(-3e7)
    assert (found.attrs["start"], found.attrs["stop"]) == pytest.approx((1e-8, 5e-8))
    with pytest.raises(ValueError, match="has 0 records"):
        growth_rate(2, window=(1.0, 2.0))(out)


@pytest.mark.parametrize("rate", [0.0, 5e7, -5e7])
@pytest.mark.parametrize(
    "wave",
    [
        lambda t, x: np.cos(k(3) * x - OMEGA * t),
        lambda t, x: np.sin(k(3) * x + 0.4) * np.cos(OMEGA * t),
    ],
    ids=["travelling", "standing"],
)
def test_the_frequency(wave, rate):
    out = output(lambda t, x: np.exp(rate * t) * wave(t, x))
    found = frequency(3)(out)
    assert found.item() == pytest.approx(OMEGA, rel=0.01)
    assert found.attrs["units"] == "rad/s"


def test_what_does_not_oscillate_has_no_frequency():
    grows = output(lambda t, x: np.exp(3e7 * t) * np.cos(k(3) * x))
    assert np.isnan(frequency(3)(grows))
    found = [
        frequency(3)(output(lambda t, x: 0 * t * x, noise=0.1, seed=s)).item()
        for s in range(20)
    ]
    assert np.isnan(found).all()


def test_a_species_and_what_is_refused():
    out = output(lambda t, x: np.cos(k(2) * x) + 0 * t)
    density = xr.concat(
        [out.fields["potential"], 2 * out.fields["potential"]], "species"
    )
    density = density.assign_coords(species=["e", "ion"]).assign_attrs(units="1/m^3")
    out.fields["density"] = density
    options = {"product": "density"}
    np.testing.assert_allclose(amplitude(2, species="ion", **options)(out), 2.0)
    for function, error, match in (
        (amplitude(2, **options), ValueError, r"species=.*\['e', 'ion'\]"),
        (amplitude(2, product="b_field_z"), KeyError, "no 'b_field_z'"),
        (amplitude(2, axis="z"), ValueError, "no dimension 'z'"),
        (amplitude(16), ValueError, "mode 16 is not on the 32 points"),
        (amplitude(0), ValueError, "mode 0"),
    ):
        with pytest.raises(error, match=match):
            function(out)
    with pytest.raises(ValueError, match="at least 3 points"):
        amplitude(1)(Fields(potential=out.fields["potential"].isel(x=slice(2))))


def test_the_names_that_a_scan_uses():
    names = [make(1).__name__ for make in (amplitude, growth_rate, frequency)]
    assert names == ["amplitude", "growth_rate", "frequency"]
