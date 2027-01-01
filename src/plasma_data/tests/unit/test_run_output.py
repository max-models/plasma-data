"""`RunOutput`: the reading interface every code's output shares."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import RunOutput, marker_samples, read, validate

TIMES = np.array([0.0, 1e-9, 2e-9])
X = np.linspace(0.0, 1.0, 5)


class MemoryOutput(RunOutput):
    """A run of two records kept in arrays: what a code's subclass looks like."""

    format_units = {"m^-3": "1/m^3"}

    def __init__(self, samples: bool = True) -> None:
        t = {"t": TIMES}
        self.products = {
            "potential": xr.DataArray(
                np.outer(TIMES, X), dims=("t", "x"), coords={**t, "x": X}
            ).assign_attrs(units="V"),
            "density": xr.DataArray(
                np.ones((3, 2, 5)),
                dims=("t", "species", "x"),
                coords={**t, "species": ["e-", "H+"], "x": X},
            ).assign_attrs(units="m^-3"),
            "energy": xr.DataArray(TIMES * 2, dims="t", coords=t).assign_attrs(
                units="J"
            ),
            "count": xr.DataArray(np.arange(3), dims="t", coords=t),
            "surface_flux": xr.DataArray(
                np.zeros((3, 4)), dims=("t", "surface"), coords=t
            ).assign_attrs(units="1/s"),
        }
        self.samples = samples

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.products))

    def _read(self, name: str) -> xr.DataArray:
        return self.products[name].rename(name)

    @property
    def attrs(self) -> dict:
        return {
            "species": ["H+", "e-"],
            "mass": [1.67e-27, 9.11e-31],
            "charge": [1.6e-19, -1.6e-19],
            **plasma_data.provenance("plasma-data"),
        }

    def _format_samples(self) -> xr.Dataset | None:
        if not self.samples:
            return None
        snapshot = marker_samples(
            np.array([3, 4]), [np.array([0.1, 0.2])], np.zeros((3, 2)), np.ones(2)
        )
        return snapshot.expand_dims(t=[TIMES[-1]], species=["e-"])


def test_evaluate_selects_records_and_points() -> None:
    out = MemoryOutput()
    assert out.evaluate("potential").dims == ("t", "x")
    last = out.evaluate("potential", t=-1, x=0.5)
    assert float(last) == pytest.approx(1e-9)
    assert out.evaluate("potential", t=1.1e-9).t == pytest.approx(1e-9)
    assert out.evaluate("potential", t=[0, 2]).sizes["t"] == 2
    assert out.evaluate("potential", t=slice(1, None)).sizes["t"] == 2
    density = out.evaluate("density", species="H+", x=[0.1, 0.3])
    assert density.dims == ("t", "x")
    with pytest.raises(TypeError, match="index, a slice"):
        out.evaluate("potential", t=True)
    with pytest.raises(TypeError, match="record indices"):
        out.evaluate("potential", t=[0.5])
    with pytest.raises(ValueError, match="not a dimension"):
        out.evaluate("potential", y=0.0)
    with pytest.raises(KeyError):
        out.evaluate("nothing")


def test_scalars_and_repr() -> None:
    out = MemoryOutput()
    assert set(out.scalars.data_vars) == {"count", "energy"}
    assert out.scalars.energy.attrs["units"] == "J"
    assert repr(out).startswith("MemoryOutput(products=['count'")


def test_dataset_is_the_shared_format(tmp_path: Path) -> None:
    out = MemoryOutput()
    ds = out.dataset(frame_axes="x=z")
    assert validate(ds) == []
    assert {"potential", "density", "energy", "sample_x"} <= set(ds.data_vars)
    assert "surface_flux" not in ds and "count" not in ds  # no grid dims, no units
    assert ds.density.attrs["units"] == "1/m^3"
    assert ds.density.dims == ("t", "species", "x")
    # mass and charge follow the dataset's species, not the run's order
    assert list(ds.species.values) == ["H+", "e-"]
    assert ds.attrs["mass"] == [1.67e-27, 9.11e-31]
    assert ds.attrs["frame_axes"] == "x=z"
    assert ds.sample_id.dtype == np.int64
    assert int(ds.sample_id.sel(species="H+").max()) == -1  # padded
    assert ds.x.attrs["units"] == "m" and ds.t.attrs["units"] == "s"
    path = out.to_netcdf(tmp_path / "run.nc", samples=False)
    assert "sample_x" not in read(path)


def test_a_minimal_subclass_has_no_attrs_or_samples() -> None:
    class Bare(RunOutput):
        def keys(self) -> tuple[str, ...]:
            return ("potential",)

        def _read(self, name: str) -> xr.DataArray:
            return MemoryOutput()._read(name)

    ds = Bare().dataset()
    assert ds.attrs == {"Conventions": plasma_data.FORMAT, "frame": "cartesian"}
    assert "sample_x" not in ds
    with pytest.raises(TypeError):
        RunOutput()  # type: ignore[abstract]


class SteadyOutput(RunOutput):
    """A steady run (no ``t``): the products of a beam code."""

    def __init__(self) -> None:
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(0.0, 0.5, 3)
        self.products = {
            "potential": xr.DataArray(
                np.outer(x, np.ones_like(y)), dims=("x", "y"), coords={"x": x, "y": y}
            ).assign_attrs(units="V"),
            "charge_density": xr.DataArray(
                np.ones((5, 3)), dims=("x", "y"), coords={"x": x, "y": y}
            ).assign_attrs(units="C/m^3"),
            "current": xr.DataArray(2.5).assign_attrs(units="A"),
            "surface_flux": xr.DataArray(np.zeros(4), dims=("surface",)).assign_attrs(
                units="1/s"
            ),
        }

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.products))

    def _read(self, name: str) -> xr.DataArray:
        return self.products[name].rename(name)

    @property
    def attrs(self) -> dict:
        return {
            "frame": "cylindrical",
            **plasma_data.provenance("plasma-data"),
        }


def test_a_steady_run_has_no_time_dimension(tmp_path: Path) -> None:
    out = SteadyOutput()
    result = out.evaluate("potential", x=0.5, y=0.25)
    assert result.dims == ()
    with pytest.raises(ValueError, match="steady"):
        out.evaluate("potential", t=-1)
    assert set(out.scalars.data_vars) == {"current"}
    assert float(out.scalars.current) == 2.5
    ds = out.dataset()
    assert validate(ds) == []
    assert "t" not in ds.dims and "t" not in ds.coords
    assert set(ds.data_vars) == {"potential", "charge_density", "current"}
    assert "surface_flux" not in ds
    assert ds.attrs["frame"] == "cylindrical"
    assert ds.charge_density.attrs["units"] == "C/m^3"
    assert ds.potential.dims == ("x", "y")
    path = out.to_netcdf(tmp_path / "steady.nc")
    assert validate(read(path)) == []


class Installed:
    """The entry point of a code."""

    name = "mycode"

    def load(self):
        return lambda folder: (folder, MemoryOutput())


@pytest.fixture
def codes(monkeypatch):
    def entry_points(group):
        assert group == "plasma_data.runs"
        return [Installed()]

    monkeypatch.setattr("plasma_data.run_output.entry_points", entry_points)


def test_a_folder_is_opened_by_its_code(tmp_path, codes):
    (tmp_path / "run.json").write_text('{"code": "mycode"}')
    folder, out = plasma_data.open_run(str(tmp_path))
    assert folder == tmp_path
    assert "potential" in out.keys()


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        (None, FileNotFoundError, "not the folder of a run"),
        ("{}", ValueError, "does not name the code"),
        ("[1]", ValueError, "does not name the code"),
        ('{"code": "other"}', ModuleNotFoundError, "a run of other.*can: mycode"),
    ],
)
def test_a_folder_that_cannot_be_opened(tmp_path, codes, text, error, message):
    if text is not None:
        (tmp_path / "run.json").write_text(text)
    with pytest.raises(error, match=message):
        plasma_data.open_run(tmp_path)


def test_a_run_lists_and_draws_its_products(tmp_path):
    pytest.importorskip("plasma_plots.run_plots")
    out = MemoryOutput()
    assert "density" in repr(out.plot)
    (file,) = out.plot.save("density", tmp_path / "density.png")
    assert Path(file).exists()


def test_a_run_without_plasma_plots_says_what_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "plasma_plots.run_plots", None)
    with pytest.raises(ImportError, match="uv pip install plasma-plots"):
        _ = MemoryOutput().plot


def test_a_code_adds_to_the_figures(tmp_path):
    pytest.importorskip("plasma_plots.run_plots")

    class Known(MemoryOutput):
        def plot_extras(self):
            return {"matrix": lambda: self.plot("energy")}

    out = Known()
    assert out.plot_overlays(out.evaluate("potential")) == {}
    assert out.plot.names()[-1] == "matrix"
    assert out.plot.save("matrix", tmp_path / "m.png")
