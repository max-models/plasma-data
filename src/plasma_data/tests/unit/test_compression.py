"""The compression: the error at every value, what is kept exactly, and the files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import Tolerance, compression, provenance, read, write
from plasma_data.compression import METHODS, compress, decompress

pytest.importorskip("pcodec")
pytest.importorskip("hdf5plugin")


def decoded(ds: xr.Dataset) -> xr.Dataset:
    """What a file would give back for the time codecs (SZ3 works only in a file)."""
    return decompress(ds)


def series(times: int = 200, number: int = 30) -> np.ndarray:
    """Gyrations with drifts, of every size and phase."""
    rng = np.random.default_rng(1)
    t = np.arange(times)[:, None]
    phase = rng.uniform(0.0, 6.0, number)
    return (
        rng.normal(size=number)
        + 1e-2 * t * rng.normal(size=number)
        + rng.uniform(0.0, 1.0, number) * np.cos(0.3 * t + phase)
    )


@pytest.fixture
def run() -> xr.Dataset:
    """Two species with very different fluxes, a potential and marker samples."""
    t, x, y = np.linspace(0.0, 1e-7, 60), np.linspace(0, 1, 12), np.linspace(0, 1, 9)
    wave = np.sin(3 * x[:, None] + 2 * y - 4e7 * t[:, None, None])
    flux = np.stack([1e20 * wave, 1e15 * wave**2], axis=1)
    samples = series(60, 16).reshape(60, 2, 8)
    samples[20:, 0, 3] = np.nan  # a marker that left
    samples[:, 1, 7] = np.nan  # a slot never filled
    ids = np.where(np.isnan(samples), -1, np.arange(8))
    return xr.Dataset(
        {
            "flux_x": (("t", "species", "x", "y"), flux, {"units": "1/(m^2 s)"}),
            "potential": (("t", "x", "y"), 5 * wave, {"units": "V", "long_name": "p"}),
            "b_field_z": (("x", "y"), np.full((12, 9), 0.02), {"units": "T"}),
            "sample_x": (("t", "species", "sample"), samples, {"units": "m"}),
            "sample_id": (("t", "species", "sample"), ids, {"units": "1"}),
        },
        coords={
            "t": ("t", t, {"units": "s"}),
            "species": ("species", ["electrons", "ions"]),
            "x": ("x", x, {"units": "m"}),
            "y": ("y", y, {"units": "m"}),
        },
        attrs={
            "Conventions": plasma_data.FORMAT,
            "frame": "cartesian",
            "mass": [9.109e-31, 6.6e-26],
            "charge": [-1.602e-19, 1.602e-19],
            **provenance("plasma-data", parameters=""),
        },
    )


@pytest.mark.parametrize("method", ["auto", *METHODS])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_every_value_is_within_the_error(
    run: xr.Dataset, tmp_path: Path, method: str, dtype: type
) -> None:
    for name in ("flux_x", "potential"):
        run[name] = run[name].astype(dtype)
    tolerance = Tolerance(relative=1e-3, method=method)
    path = write(run, tmp_path / "run.nc", compress=tolerance)
    back = read(path)
    # the error is a share of the smallest range of a species, not of the electrons'
    ions = run.flux_x.sel(species="ions")
    allowed = 1e-3 * float(ions.max() - ions.min())
    if dtype is np.float32 and method in ("knots", "prediction"):
        # finer than the electrons' values in this type, so nothing can be saved
        xr.testing.assert_identical(back.flux_x, run.flux_x)
    else:
        assert back.flux_x.attrs["compression_error"] == pytest.approx(allowed)
    assert float(abs(back.flux_x.astype(float) - run.flux_x).max()) <= allowed
    potential = back.potential
    assert float(abs(potential.astype(float) - run.potential).max()) <= 1e-2 * 1.0001
    assert potential.dtype == dtype
    assert potential.dims == run.potential.dims
    assert potential.attrs["units"] == "V" and potential.attrs["long_name"] == "p"
    assert potential.attrs["compression_method"] in (
        METHODS if method == "auto" else (method,)
    )
    for name in ("b_field_z", "sample_id", "t", "x", "species"):
        xr.testing.assert_identical(back[name].variable, run[name].variable)


@pytest.mark.parametrize("method", ["knots", "prediction"])
@pytest.mark.parametrize("error", [1e-1, 1e-3, 1e-6])
def test_the_time_codecs_keep_the_error_and_the_gaps(method: str, error: float) -> None:
    values = series()
    values[50:, 2] = np.nan  # ends
    values[:40, 3] = np.nan  # starts late
    values[60:70, 4] = np.nan  # a gap
    values[:, 5] = np.nan  # never there
    values[:, 6] = 0.25  # constant
    values[-1, 7] = np.nan
    values[0, 8] = np.nan
    ds = xr.Dataset({"v": (("sample", "t"), values.T)})
    small, _ = compress(ds, {"v": Tolerance(absolute=error, method=method)})
    assert json.loads(small.v.attrs["compression"])["method"] == method
    back = decoded(small).v
    assert back.dims == ("sample", "t")
    np.testing.assert_array_equal(np.isnan(back), np.isnan(ds.v))
    assert float(abs(back - ds.v).max()) <= error


def test_slow_series_cost_a_few_knots() -> None:
    t = np.arange(4000)[:, None]
    line = xr.Dataset({"v": (("t", "sample"), 1e-3 * t * np.arange(1.0, 9.0))})
    small, _ = compress(line, {"v": Tolerance(absolute=1e-3, method="knots")})
    assert small.v.size < 8 * 100  # bytes, for 8 series of 32 kB each
    assert float(abs(decoded(small).v - line.v).max()) <= 1e-3


def test_the_prediction_follows_a_gyration_better_than_knots() -> None:
    t = np.arange(1500)[:, None]
    values = np.cos(0.5 * t + np.arange(40))
    ds = xr.Dataset({"v": (("t", "sample"), values)})
    sizes = {
        method: compress(ds, {"v": Tolerance(absolute=1e-4, method=method)})[0].v.nbytes
        for method in ("knots", "prediction")
    }
    assert sizes["prediction"] < 0.6 * sizes["knots"]
    auto, _ = compress(ds, {"v": Tolerance(absolute=1e-4)})
    assert json.loads(auto.v.attrs["compression"])["method"] == "prediction"


@pytest.mark.parametrize(
    "values",
    [
        np.full((20, 3), 4.0),  # no range
        np.full((20, 3), np.nan),
        np.where(np.eye(20, 3) > 0, np.inf, 1.0),
        np.zeros((0, 3)),
        np.array([[1.5e308, 1.0, 1.0], [-1.5e308, 1.0, 1.0]] * 9),  # the range is inf
    ],
)
def test_what_cannot_be_compressed_is_kept_exactly(values: np.ndarray) -> None:
    ds = xr.Dataset({"v": (("t", "sample"), values)})
    small, encoding = compress(ds, 1e-3)
    xr.testing.assert_identical(small, ds)
    assert encoding == {"v": {"zlib": True, "shuffle": True}}


@pytest.mark.parametrize("method", METHODS)
def test_an_error_below_the_resolution_is_kept_exactly(method: str) -> None:
    ds = xr.Dataset({"v": (("t", "sample"), 1e10 + series())})
    small, _ = compress(ds, {"v": Tolerance(absolute=1e-9, method=method)})
    if "compression" in small.v.attrs:  # SZ3 may keep such values without loss
        assert method == "sz3"
    else:
        xr.testing.assert_identical(small, ds)


def test_short_records_and_values_without_time(tmp_path: Path) -> None:
    ds = xr.Dataset(
        {"v": (("t", "sample"), series(2, 50)), "w": (("sample",), np.arange(50.0))}
    )
    small, _ = compress(ds, 1e-2)
    assert json.loads(small.v.attrs["compression"])["method"] == "sz3"
    xr.testing.assert_identical(small.w, ds.w)
    named, _ = compress(ds, {"w": Tolerance(absolute=0.1, method="knots")})
    xr.testing.assert_identical(named, ds)


def test_nothing_is_compressed_unless_asked(run: xr.Dataset, tmp_path: Path) -> None:
    back = read(write(run, tmp_path / "run.nc", compress={"potential": 1e-2}))
    xr.testing.assert_identical(back.flux_x, run.flux_x)
    assert "compression_error" in back.potential.attrs
    exact = read(write(run, tmp_path / "exact.nc", engine="h5netcdf"))
    xr.testing.assert_identical(exact.potential, run.potential)


def test_a_file_read_back_can_be_written_again(run: xr.Dataset, tmp_path: Path) -> None:
    back = read(write(run, tmp_path / "a.nc", compress=1e-2))
    again = read(write(back, tmp_path / "b.nc", engine="h5netcdf"))
    np.testing.assert_array_equal(again.potential, back.potential)
    np.testing.assert_array_equal(again.sample_x, back.sample_x)


def test_wrong_settings(run: xr.Dataset, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one of relative and absolute"):
        Tolerance()
    with pytest.raises(ValueError, match="one of relative and absolute"):
        Tolerance(1e-3, 1.0)
    with pytest.raises(ValueError, match="positive"):
        Tolerance(relative=0.0)
    with pytest.raises(ValueError, match="unknown method"):
        Tolerance(1e-3, method="zip")
    with pytest.raises(ValueError, match="no variables"):
        compress(run, {"phi": 1e-3})
    with pytest.raises(ValueError, match="floating-point"):
        compress(run, {"sample_id": 1e-3})
    with pytest.raises(ValueError, match="h5netcdf"):
        write(run, tmp_path / "run.nc", compress=1e-3, engine="scipy")


def test_a_newer_version_is_refused(run: xr.Dataset) -> None:
    small, _ = compress(run, {"potential": Tolerance(1e-2, method="knots")})
    recipe = json.loads(small.potential.attrs["compression"])
    small.potential.attrs["compression"] = json.dumps({**recipe, "version": 99})
    with pytest.raises(ValueError, match="update"):
        decompress(small)


@pytest.mark.parametrize("module", ["pcodec", "hdf5plugin"])
def test_a_missing_extra_is_named(
    run: xr.Dataset, monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=r"plasma-data\[compression\]"):
        compress(run, 1e-3)


def test_a_recurrence_that_could_overflow_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = xr.Dataset({"v": (("t", "sample"), series())})
    monkeypatch.setattr(compression, "_FIXED_BITS", 60)
    small, _ = compress(ds, {"v": Tolerance(absolute=1e-6, method="prediction")})
    xr.testing.assert_identical(small, ds)


@pytest.mark.parametrize("method", ["auto", "sz3"])
@pytest.mark.parametrize("dtype", [">f8", "f2"])
def test_other_float_types_never_reach_sz3(
    tmp_path: Path, method: str, dtype: str
) -> None:
    ds = xr.Dataset({"v": (("t", "sample"), series().astype(dtype))})
    small, _ = compress(ds, {"v": Tolerance(absolute=0.1, method=method)})
    if method == "sz3":
        xr.testing.assert_identical(small, ds)
    else:
        back = decoded(small).v
        assert back.attrs["compression_method"] != "sz3"
        assert back.dtype == np.dtype(dtype)
        assert float(abs(back.astype(float) - ds.v.astype(float)).max()) <= 0.1


def test_a_scalar_is_kept_exactly() -> None:
    ds = xr.Dataset({"v": ((), 3.0)})
    small, encoding = compress(ds, {"v": Tolerance(absolute=0.1)})
    xr.testing.assert_identical(small, ds)
    assert encoding == {"v": {}}


def test_a_result_that_misses_the_error_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encode, decode = compression._CODECS["knots"]

    def spoiled(*args: object) -> np.ndarray:
        values = decode(*args)
        values[7, 3] += 0.25
        return values

    monkeypatch.setitem(compression._CODECS, "knots", (encode, spoiled))
    ds = xr.Dataset({"v": (("t", "sample"), series())})
    small, _ = compress(ds, {"v": Tolerance(absolute=0.1, method="knots")})
    xr.testing.assert_identical(small, ds)


def test_sz3_in_several_chunks(
    run: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compression, "_CHUNK_BYTES", 7 * run.potential[0].nbytes)
    tolerance = Tolerance(absolute=1e-3, method="sz3")
    _, encoding = compress(run, {"potential": tolerance})
    assert encoding["potential"]["chunksizes"] == (7, 12, 9)
    path = write(run, tmp_path / "run.nc", compress={"potential": tolerance})
    assert float(abs(read(path).potential - run.potential).max()) <= 1e-3
