"""The output format: the validator, the netCDF files, marker samples and provenance."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import output
from plasma_data.output import (
    FORMAT,
    FormatError,
    check,
    git_hash,
    marker_samples,
    moment_units,
    parse_frame_axes,
    provenance,
    read,
    validate,
    write,
)


@pytest.fixture
def run() -> xr.Dataset:
    """A small 2D run of two species in the format, with provenance."""
    t = np.array([0.0, 1e-9, 2e-9])
    x = np.linspace(0.0, 1e-2, 5)
    y = np.linspace(0.0, 4e-3, 3)
    rng = np.random.default_rng(0)
    moment = (3, 2, 5, 3)
    field = (3, 5, 3)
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
    ds = xr.Dataset(
        {
            "density": (("t", "species", "x", "y"), rng.uniform(size=moment)),
            "flux_x": (("t", "species", "x", "y"), rng.normal(size=moment)),
            "moment_xy": (("t", "species", "x", "y"), rng.normal(size=moment)),
            "charge_density": (("t", "x", "y"), rng.normal(size=field)),
            "potential": (("t", "x", "y"), rng.normal(size=field)),
            "e_field_x": (("t", "x", "y"), rng.normal(size=field)),
            "b_field_z": (("x", "y"), np.full((5, 3), 0.02)),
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
            "frame_axes": "x=z y=-s",
            "mass": [9.109e-31, 6.6e-26],
            "charge": [-1.602e-19, 1.602e-19],
            **provenance("plasma-data", parameters="a: 1"),
        },
    )
    for name, units in (
        ("density", "1/m^3"),
        ("flux_x", "1/(m^2 s)"),
        ("moment_xy", "1/(m s^2)"),
        ("charge_density", "C/m^3"),
        ("potential", "V"),
        ("e_field_x", "V/m"),
        ("b_field_z", "T"),
    ):
        ds[name].attrs["units"] = units
    return ds.merge(samples)


def test_a_dataset_in_the_format_passes(run: xr.Dataset) -> None:
    assert validate(run) == []
    assert check(run) is run
    assert plasma_data.validate is validate


def test_the_netcdf_file_reads_back_the_same(run: xr.Dataset, tmp_path: Path) -> None:
    path = write(run, tmp_path / "run.nc")
    back = read(path)
    xr.testing.assert_allclose(back, run)
    assert back.attrs["mass"] == run.attrs["mass"]
    assert back.attrs["git_hash"] == run.attrs["git_hash"]


def test_the_validator_reports_each_problem(run: xr.Dataset, tmp_path: Path) -> None:
    bad = run.copy()
    bad.attrs = {**run.attrs, "Conventions": "other", "frame": "polar"}
    del bad.attrs["git_hash"]
    bad.attrs["mass"] = [1.0]
    bad["density"] = bad["density"].assign_attrs(units="1/cm^3")
    bad["charge_density"] = bad["charge_density"].assign_attrs(units="C/m^2")
    bad["flux_x"] = bad["flux_x"].transpose("species", "t", "x", "y")
    bad["moment_yx"] = bad["moment_xy"]
    bad["e_field_q"] = bad["e_field_x"]
    bad["extra"] = bad["potential"].copy()
    del bad["extra"].attrs["units"]
    bad = bad.assign_coords(y=bad["y"].assign_attrs(units="cm"))
    text = "\n".join(validate(bad))
    for expected in (
        "Conventions",
        "frame is 'polar'",
        "'git_hash' is missing",
        "mass has 1 values for 2 species",
        "density: units '1/cm^3'",
        "charge_density: units 'C/m^2', expected 'C/m^3'",
        "flux_x: dims",
        "moment_yx: not a valid component name",
        "e_field_q: not a valid component name",
        "extra: no units",
        "coordinate 'y' has units 'cm'",
    ):
        assert expected in text, expected
    with pytest.raises(FormatError, match="does not follow"):
        check(bad)
    with pytest.raises(FormatError):
        write(bad, tmp_path / "never-written.nc")
    assert not (tmp_path / "never-written.nc").exists()


def test_grids_samples_and_coordinates_are_checked(run: xr.Dataset) -> None:
    other_grid = run.copy()
    other_grid["b_field_z"] = other_grid["b_field_z"].isel(y=0)
    assert any("different grids" in p for p in validate(other_grid))
    samples = run.copy()
    samples["sample_x"] = samples["sample_x"].isel(sample=0)
    assert any("miss 'sample'" in p for p in validate(samples))
    samples = run.copy()
    samples["sample_vx"] = samples["sample_vx"].transpose("t", "sample", "species")
    assert any("expected 'sample'" in p for p in validate(samples))
    reversed_t = run.isel(t=slice(None, None, -1))
    assert any("'t' is not increasing" in p for p in validate(reversed_t))
    no_coordinate = run.drop_vars(["x", "species"])
    problems = validate(no_coordinate)
    assert "dimension 'x' has no coordinate" in problems
    assert "dimension 'species' has no coordinate" in problems
    extra_dim = run.expand_dims(run=1)
    assert any("unknown dimensions ['run']" in p for p in validate(extra_dim))
    cylindrical = run.copy()
    cylindrical.attrs = {**run.attrs, "frame": "cylindrical"}
    assert "frame_axes is for a cartesian frame" in validate(cylindrical)
    left = run.copy()
    left.attrs = {**run.attrs, "frame_axes": "x=z y=s z=r"}
    assert any("left-handed" in p for p in validate(left))


def test_a_snapshot_follows_the_format_without_provenance(run: xr.Dataset) -> None:
    snapshot = run.isel(t=-1, drop=True).drop_vars(
        [name for name in run.data_vars if name.startswith("sample_")]
    )
    snapshot.attrs = {
        key: value for key, value in run.attrs.items() if key not in output.PROVENANCE
    }
    assert validate(snapshot, require_provenance=False) == []
    assert any("provenance" in p for p in validate(snapshot))


def test_a_steady_dataset_follows_the_format(run: xr.Dataset) -> None:
    steady = run.isel(t=-1, drop=True).drop_vars(
        [name for name in run.data_vars if name.startswith("sample_")]
    )
    assert validate(steady) == []
    assert "t" not in steady.dims
    assert "charge_density" in steady


def test_frame_axes() -> None:
    assert parse_frame_axes("x=z y=-s z=r") == {
        "x": (1, "z"),
        "y": (-1, "theta"),
        "z": (1, "r"),
    }
    assert parse_frame_axes("x=r y=theta") == {"x": (1, "r"), "y": (1, "theta")}
    for text, message in (
        ("x=z y=s z=r", "left-handed"),
        ("x=q", "cannot read"),
        ("x=z x=r", "x is mapped twice"),
        ("x=z y=-z", "z is mapped twice"),
    ):
        with pytest.raises(FormatError, match=message):
            parse_frame_axes(text)


def _missing_git(*args: object, **kwargs: object) -> None:
    raise FileNotFoundError("git")


def test_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert git_hash(tmp_path) == "unknown"
    stamp = provenance("no-such-distribution", parameters="a: 1")
    assert stamp["code_version"] == "unknown"
    assert stamp["git_hash"] == "unknown"
    assert stamp["parameters"] == "a: 1"
    assert set(stamp) == set(output.PROVENANCE)
    own = provenance("plasma-data")
    assert own["parameters"] == ""
    assert own["git_hash"] == git_hash(Path(output.__file__))
    assert own["git_hash"] == "unknown" or len(own["git_hash"].split("-")[0]) == 40
    assert provenance("plasma-data", source=tmp_path)["git_hash"] == "unknown"
    assert provenance("")["git_hash"] == "unknown"
    monkeypatch.setattr(output.subprocess, "run", _missing_git)
    assert git_hash(Path(output.__file__)) == "unknown"


def test_an_ignored_directory_of_a_checkout_has_no_commit(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(".venv/\n")
    installed = tmp_path / ".venv" / "site-packages" / "package"
    installed.mkdir(parents=True)
    assert git_hash(installed) == "unknown"


def test_moment_units() -> None:
    assert [moment_units(k) for k in range(5)] == [
        "1/m^3",
        "1/(m^2 s)",
        "1/(m s^2)",
        "1/s^3",
        "m^1/s^4",
    ]


def test_marker_samples_pad_and_drop() -> None:
    ds = marker_samples([7, 8], [[0.1, 0.2]], [[1.0, 2.0]], [3.0, 4.0], num_samples=3)
    assert ds["sample_id"].values.tolist() == [7, 8, -1]
    assert np.isnan(ds["sample_x"].values[2])
    assert ds["sample_vx"].attrs["units"] == "m/s"
    no_ids = marker_samples(None, [[0.1, 0.2]], [[1.0, 2.0]], [3.0, 4.0], 1)
    assert "sample_id" not in no_ids and no_ids.sizes["sample"] == 1
    assert no_ids["sample_weight"].values.tolist() == [3.0]


def _profile() -> xr.Dataset:
    rho = np.linspace(0.05, 0.95, 4)
    watts = np.ones(4)
    return xr.Dataset(
        {
            "power_density": ("rho", watts, {"units": "W/m^3"}),
            "fast_ion_density": ("rho", watts, {"units": "1/m^3"}),
            "fast_ion_pressure": ("rho", watts, {"units": "Pa"}),
            "fast_ion_current_density": ("rho", watts, {"units": "A/m^2"}),
            "current_density": ("rho", watts, {"units": "A/m^2"}),
            "volume": ("rho", watts, {"units": "m^3"}),
        },
        coords={
            "rho": (
                "rho",
                rho,
                {"units": "1", "radial_coordinate": "poloidal"},
            )
        },
        attrs={
            "Conventions": FORMAT,
            "radial_coordinate": "poloidal",
            **provenance("plasma-data", parameters="a: 1"),
        },
    )


def _distribution() -> xr.Dataset:
    rho = np.linspace(0.05, 0.95, 4)
    energy = np.array([10.0, 30.0, 60.0])
    pitch = np.linspace(-0.75, 0.75, 4)
    return xr.Dataset(
        {
            "f": (
                ("rho", "energy", "pitch"),
                np.ones((4, 3, 4)),
                {"units": "1/(m^3 eV)"},
            ),
            "volume": ("rho", np.ones(4), {"units": "m^3"}),
        },
        coords={
            "rho": ("rho", rho, {"units": "1"}),
            "energy": ("energy", energy, {"units": "eV"}),
            "pitch": ("pitch", pitch, {"units": "1"}),
            "rho_edge": ("rho_edge", np.linspace(0.0, 1.0, 5), {"units": "1"}),
            "energy_edge": (
                "energy_edge",
                np.array([0.0, 20.0, 40.0, 80.0]),
                {"units": "eV"},
            ),
            "pitch_edge": (
                "pitch_edge",
                np.linspace(-1.0, 1.0, 5),
                {"units": "1"},
            ),
        },
        attrs={
            "Conventions": FORMAT,
            "radial_coordinate": "toroidal",
            **provenance("plasma-data", parameters="a: 1"),
        },
    )


def test_flux_surface_profiles_need_no_frame(tmp_path: Path) -> None:
    profile = _profile()
    assert validate(profile) == []
    assert "frame" not in profile.attrs
    path = write(profile, tmp_path / "profile.nc")
    back = read(path)
    xr.testing.assert_allclose(back, profile)
    assert back.rho.attrs["radial_coordinate"] == "poloidal"


def test_flux_surface_profiles_report_problems() -> None:
    bad = _profile()
    bad["power_density"] = bad["power_density"].assign_attrs(units="W")
    bad = bad.assign_coords(rho=bad["rho"] * 2.0)
    bad.attrs = {**bad.attrs, "frame": "polar"}
    bad["mixed"] = ("x", np.zeros(2), {"units": "1"})
    text = "\n".join(validate(bad))
    for expected in (
        "power_density: units 'W'",
        "coordinate 'rho' is outside [0, 1]",
        "frame is 'polar'",
        "mix 'rho'",
        "dimension 'x' has no coordinate",
    ):
        assert expected in text, expected


def test_distribution_layout_checks_dims_units_and_ranges() -> None:
    distribution = _distribution()
    assert validate(distribution) == []
    bad = _distribution()
    bad["f"] = bad["f"].transpose("energy", "rho", "pitch")
    bad = bad.assign_coords(pitch=bad["pitch"] * 2.0)
    bad["f"] = bad["f"].assign_attrs(units="1/m^3")
    bad = bad.assign_coords(energy=bad["energy"].assign_attrs(units="keV"))
    text = "\n".join(validate(bad))
    for expected in (
        "f: dims",
        "(rho, energy, pitch)",
        "f: units '1/m^3'",
        "coordinate 'pitch' is outside [-1, 1]",
        "coordinate 'energy' has units 'keV'",
    ):
        assert expected in text, expected
    with pytest.raises(FormatError, match="output format"):
        check(bad)
