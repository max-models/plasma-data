"""Tests of the spoke detection and the averages conditioned on the spoke phase."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from plasma_data.analysis.spokes import (
    conditional_average,
    detect_spoke,
    spoke_modulation,
)

LENGTH = 0.04  # m, the period along y
MODE = 3
SPEED = -1.3e3  # m/s, against +y
DEPTH = 0.3
K = 2.0 * np.pi * MODE / LENGTH


def _wave(
    times: np.ndarray,
    num_y: int = 64,
    depth: float = DEPTH,
    speed: float = SPEED,
    shift: float = 0.0,
    noise: float = 0.0,
) -> xr.DataArray:
    """``n0 (1 + depth cos(k (y - speed t) - shift))`` over ``(t, y)``, with noise."""
    y = np.arange(num_y) * LENGTH / num_y
    phase = K * (y[None, :] - speed * times[:, None]) - shift
    values = 1e15 * (1.0 + depth * np.cos(phase))
    if noise:
        values += np.random.default_rng(1).normal(0.0, noise * 1e15, values.shape)
    return xr.DataArray(
        values,
        dims=("t", "y"),
        coords={"t": times, "y": y},
        attrs={"units": "1/m^3"},
    )


TIMES = np.linspace(0.0, 30e-6, 301)  # about 3 passages of a crest


def test_a_travelling_wave_gives_its_mode_speed_and_amplitude() -> None:
    spoke = detect_spoke(_wave(TIMES, noise=0.05))
    assert spoke.mode == MODE
    assert spoke.phase_velocity == pytest.approx(SPEED, rel=0.01)
    assert spoke.direction == -1
    assert spoke.wavelength == pytest.approx(LENGTH / MODE)
    assert spoke.frequency == pytest.approx(abs(SPEED) / (LENGTH / MODE), rel=0.01)
    assert spoke.amplitude == pytest.approx(DEPTH, rel=0.05)
    summary = spoke.summary()
    assert summary["mode"] == MODE and summary["phase_velocity"] == spoke.phase_velocity
    # the crest is at phase 0: the field peaks where the spoke phase vanishes
    field = _wave(TIMES)
    psi = spoke.phase_at(TIMES[:, None], field["y"].values[None, :])
    assert np.all(np.abs(psi[field.values > 1e15 * (1 + 0.99 * DEPTH)]) < 0.25)


def test_a_wave_towards_plus_y_has_a_positive_speed() -> None:
    spoke = detect_spoke(_wave(TIMES, speed=8e3).transpose("y", "t"), max_mode=4)
    assert spoke.mode == MODE and spoke.direction == 1
    assert spoke.phase_velocity == pytest.approx(8e3, rel=1e-6)


def test_the_flux_conditioned_on_the_phase_gives_depth_shift_and_shares() -> None:
    spoke = detect_spoke(_wave(TIMES))
    # the target flux on its own grid (other times and bins), peaking 0.5 rad ahead
    flux_times = np.linspace(1e-6, 29e-6, 97)
    flux = _wave(flux_times, num_y=40, depth=0.6, shift=0.5)
    flux.attrs["units"] = "1/(m^2 s)"
    modulation = spoke_modulation(flux, spoke, bins=32)
    assert float(modulation["mean"]) == pytest.approx(1e15, rel=1e-3)
    assert float(modulation["modulation_depth"]) == pytest.approx(0.6, rel=1e-3)
    assert float(modulation["phase_shift"]) == pytest.approx(0.5, abs=1e-3)
    # binned: the profile of a cosine, averaged over bins of 2 pi / 32
    smear = np.sinc(1.0 / 32)
    assert float(modulation["peak_to_mean"]) == pytest.approx(
        1.0 + 0.6 * smear, rel=0.01
    )
    assert float(modulation["excess_fraction"]) == pytest.approx(0.6 / np.pi, rel=0.01)
    assert float(modulation["above_mean_fraction"]) == pytest.approx(
        0.5 + 0.6 / np.pi, rel=0.01
    )
    assert modulation["mean"].attrs["units"] == "1/(m^2 s)"
    assert modulation.attrs["mode"] == MODE
    profile = modulation["profile"]
    assert profile.dims == ("phase",) and profile.sizes["phase"] == 32
    assert profile["phase"].attrs["units"] == "rad"
    assert float(profile["phase"][np.argmax(profile.values)]) == pytest.approx(
        0.5, abs=2 * np.pi / 32
    )


def test_a_spoke_that_slows_down_keeps_its_phase() -> None:
    """The phase is tracked sample by sample, not from a fitted constant speed."""
    y = np.arange(64) * LENGTH / 64
    position = 2e3 * TIMES - 0.5 * 6e7 * TIMES**2  # decelerating
    values = 1.0 + 0.4 * np.cos(K * (y[None, :] - position[:, None]))
    field = xr.DataArray(values, dims=("t", "y"), coords={"t": TIMES, "y": y})
    spoke = detect_spoke(field)
    depth = spoke_modulation(field, spoke)["modulation_depth"]
    assert float(depth) == pytest.approx(0.4, rel=1e-3)


def test_a_uniform_flux_has_no_modulation() -> None:
    spoke = detect_spoke(_wave(TIMES))
    flat = _wave(TIMES, depth=0.0, noise=0.01)
    modulation = spoke_modulation(flat, spoke)
    assert float(modulation["modulation_depth"]) < 0.01
    assert float(modulation["excess_fraction"]) < 0.01


def test_other_dims_are_kept_and_missing_samples_left_out() -> None:
    spoke = detect_spoke(_wave(TIMES))
    one = _wave(TIMES, depth=0.2)
    two = _wave(TIMES, depth=0.5)
    both = xr.concat([one, two], dim="species").assign_coords(species=["Ar+", "Cu+"])
    both = both.where(np.random.default_rng(2).random(both.shape) > 0.3)
    average = conditional_average(both.transpose("species", "y", "t"), spoke)
    assert average.dims == ("phase", "species")
    assert list(average["species"].values) == ["Ar+", "Cu+"]
    modulation = spoke_modulation(both, spoke)
    assert modulation["modulation_depth"].sel(species="Cu+") == pytest.approx(
        0.5, rel=0.02
    )
    assert modulation["modulation_depth"].sel(species="Ar+") == pytest.approx(
        0.2, rel=0.05
    )


def test_bad_input_is_refused() -> None:
    wave = _wave(TIMES)
    with pytest.raises(ValueError, match="select or average"):
        detect_spoke(wave.expand_dims(x=[0.0, 1.0]))
    with pytest.raises(ValueError, match="no dims"):
        detect_spoke(wave.rename(y="z"))
    with pytest.raises(ValueError, match="at least 3"):
        detect_spoke(wave.isel(y=slice(0, 2)))
    with pytest.raises(ValueError, match="max_mode"):
        detect_spoke(wave, max_mode=0)
    with pytest.raises(ValueError, match="bins"):
        conditional_average(wave, detect_spoke(wave), bins=1)
    with pytest.warns(UserWarning, match="pi/2"):
        detect_spoke(wave.isel(t=slice(None, None, 30)))
    single = detect_spoke(wave.isel(t=[0]), length=LENGTH)
    assert np.isnan(single.phase_velocity) and single.length == LENGTH
