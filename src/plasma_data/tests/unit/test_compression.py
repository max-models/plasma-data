"""The compression: the error at every value, what is kept exactly, and the files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import (
    OutputWriter,
    Tolerance,
    catalog,
    compression,
    provenance,
    read,
    write,
)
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
    # the error is a share of the range of each species
    dims = ["t", "x", "y"]
    allowed = 1e-3 * (run.flux_x.max(dims) - run.flux_x.min(dims)).values.astype(float)
    np.testing.assert_allclose(back.flux_x.attrs["compression_error"], allowed)
    found = abs(back.flux_x.astype(float) - run.flux_x).max(dims)
    assert (found > 0.0).all() and (found <= allowed).all()
    assert back.flux_x.dtype == dtype and back.flux_x.dims == run.flux_x.dims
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
    assert json.loads(small.v.attrs[compression.ATTRIBUTE])["method"] == method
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
    assert json.loads(auto.v.attrs[compression.ATTRIBUTE])["method"] == "prediction"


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
    assert encoding == {"v": {"zlib": True, "shuffle": True, "complevel": 1}}


@pytest.mark.parametrize("method", METHODS)
def test_an_error_below_the_resolution_is_kept_exactly(method: str) -> None:
    ds = xr.Dataset({"v": (("t", "sample"), 1e10 + series())})
    small, _ = compress(ds, {"v": Tolerance(absolute=1e-9, method=method)})
    if compression.ATTRIBUTE in small.v.attrs:  # SZ3 may keep such values without loss
        assert method == "sz3"
    else:
        xr.testing.assert_identical(small, ds)


def test_short_records_and_values_without_time(tmp_path: Path) -> None:
    ds = xr.Dataset(
        {"v": (("t", "sample"), series(2, 50)), "w": (("sample",), np.arange(50.0))}
    )
    small, _ = compress(ds, 1e-2)
    assert json.loads(small.v.attrs[compression.ATTRIBUTE])["method"] == "sz3"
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
    with pytest.raises(ValueError, match="finite"):
        Tolerance(absolute=np.inf)
    with pytest.raises(ValueError, match="unknown method"):
        Tolerance(1e-3, method="zip")
    with pytest.raises(ValueError, match="no variables"):
        compress(run, {"phi": 1e-3})
    with pytest.raises(ValueError, match="floating-point"):
        compress(run, {"sample_id": 1e-3})
    with pytest.raises(ValueError, match="h5netcdf"):
        write(run, tmp_path / "run.nc", compress=1e-3, engine="scipy")


@pytest.mark.parametrize("version", [1, 99])
def test_another_version_is_refused(run: xr.Dataset, version: int) -> None:
    small, _ = compress(run, {"potential": Tolerance(1e-2, method="knots")})
    recipe = json.loads(small.potential.attrs[compression.ATTRIBUTE])
    small.potential.attrs[compression.ATTRIBUTE] = json.dumps(
        {**recipe, "version": version}
    )
    with pytest.raises(
        ValueError, match=f"potential: compressed with version {version}"
    ):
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
    assert encoding == {}


@pytest.mark.parametrize("spoil", ["bound", "nan"])
def test_a_series_that_misses_the_error_is_not_used(
    monkeypatch: pytest.MonkeyPatch, spoil: str
) -> None:
    values = series()
    values[7, 3] = np.nan if spoil == "nan" else values[7, 3]
    ds = xr.Dataset({"v": (("t", "sample"), values)})
    original = compression._from_series

    def spoiled(*args: object) -> xr.DataArray:
        out = original(*args)
        # just past the error, or a number where there was none
        out[7, 3] = 0.0 if spoil == "nan" else values[7, 3] + 0.1 * 1.001
        return out

    tolerance = {"v": Tolerance(absolute=0.1, method="knots")}
    assert compression.ATTRIBUTE in compress(ds, tolerance)[0].v.attrs
    monkeypatch.setattr(compression, "_from_series", spoiled)
    xr.testing.assert_identical(compress(ds, tolerance)[0], ds)


def test_an_sz3_result_that_misses_the_error_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = xr.Dataset({"v": (("t", "sample"), series())})
    tolerance = {"v": Tolerance(absolute=0.01, method="sz3")}
    assert compression.ATTRIBUTE in compress(ds, tolerance)[0].v.attrs
    plugin = compression.load_filters()

    class Loose:
        SZ3 = staticmethod(lambda absolute: plugin.SZ3(absolute=1.5 * absolute))

    monkeypatch.setattr(compression, "load_filters", lambda: Loose)
    xr.testing.assert_identical(compress(ds, tolerance)[0], ds)


@pytest.mark.slow
def test_sz3_in_several_chunks(
    run: xr.Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compression, "_CHUNK_BYTES", 7 * run.potential[0].nbytes)
    tolerance = Tolerance(absolute=1e-3, method="sz3")
    _, encoding = compress(run, {"potential": tolerance})
    assert encoding["potential"]["chunksizes"] == (7, 12, 9)
    path = write(run, tmp_path / "run.nc", compress={"potential": tolerance})
    assert float(abs(read(path).potential - run.potential).max()) <= 1e-3


@pytest.mark.slow
@pytest.mark.parametrize("dims", [5, 6, 7])
def test_sz3_takes_more_dims_than_the_filter(tmp_path: Path, dims: int) -> None:
    # in a process of its own: the filter ends it, with exit code 0, for 5 dims at once
    script = f"""
import numpy as np, xarray as xr
from plasma_data import Tolerance
from plasma_data.compression import compress, open_dataset
shape = (6, 2, 4, 5, 3, 4, 2)[:{dims}]
names = ("t", "species", "x", "y", "z", "w", "u")[:{dims}]
ds = xr.Dataset({{"v": (names, np.random.default_rng(0).normal(size=shape).cumsum(0))}})
out, encoding = compress(ds, {{"v": Tolerance(absolute=0.1, method="sz3")}})
out.to_netcdf({str(tmp_path / "v.nc")!r}, engine="h5netcdf", encoding=encoding)
with open_dataset({str(tmp_path / "v.nc")!r}) as back:
    assert back.v.attrs.get("compression_method") == ("sz3" if {dims} < 7 else None)
    assert float(abs(back.v - ds.v).max()) <= 0.1
print("done")
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=100
    )
    assert done.stdout == "done\n", done.stdout + done.stderr


@pytest.mark.parametrize("method", ["auto", *METHODS])
@pytest.mark.parametrize("constant", [0.0, 1e15])
def test_a_constant_species_is_kept_exactly(
    run: xr.Dataset, tmp_path: Path, method: str, constant: float
) -> None:
    run["flux_x"][:, 1] = constant  # next to electrons of 1e20
    path = write(
        run, tmp_path / "run.nc", compress={"flux_x": Tolerance(1e-3, method=method)}
    )
    back = read(path).flux_x
    errors = back.attrs["compression_error"]
    assert errors[0] > 1e16 and errors[1] == 0.0
    np.testing.assert_array_equal(back[:, 1], run.flux_x[:, 1])
    assert (abs(back - run.flux_x).max(["t", "x", "y"]) <= errors).all()


def test_a_constant_species_with_gaps() -> None:
    values = np.stack([series(60, 8), np.full((60, 8), 3.0)], axis=1)
    values[20:, 1, 2] = np.nan
    ds = xr.Dataset({"v": (("t", "species", "sample"), values)})
    back = decoded(compress(ds, 1e-3)[0]).v
    assert "compression_method" in back.attrs
    np.testing.assert_array_equal(back[:, 1], ds.v[:, 1])


@pytest.mark.parametrize("method", METHODS)
def test_a_constant_species_on_the_last_axis(tmp_path: Path, method: str) -> None:
    values = np.stack([series(60, 8), np.full((60, 8), 1e-7)], axis=-1)
    ds = xr.Dataset({"v": (("t", "sample", "species"), values)})
    small, encoding = compress(ds, {"v": Tolerance(1e-3, method=method)})
    small.to_netcdf(tmp_path / "v.nc", engine="h5netcdf", encoding=encoding)
    with compression.open_dataset(tmp_path / "v.nc") as back:
        assert back.v.attrs["compression_method"] == method
        np.testing.assert_array_equal(back.v[..., 1], values[..., 1])
        error = float(abs(back.v - values).max())
        errors = back.v.attrs["compression_error"]
    assert 0.0 < error <= errors[0] and errors[1] == 0.0


@pytest.mark.parametrize("value", ["5 %", [0.1, 0.2], 0.1])
def test_an_attribute_called_compression_error_does_not_matter(
    run: xr.Dataset, tmp_path: Path, value: object
) -> None:
    run.potential.attrs["compression_error"] = value
    tolerance = Tolerance(absolute=0.02)
    path = write(run, tmp_path / "run.nc", compress={"potential": tolerance})
    assert read(path).potential.attrs["compression_error"] == 0.02


def test_an_attribute_called_compression_is_the_users(
    run: xr.Dataset, tmp_path: Path
) -> None:
    run.potential.attrs["compression"] = "none"
    for compress_ in (None, 1e-2):
        path = write(run, tmp_path / "run.nc", engine="h5netcdf", compress=compress_)
        assert read(path).potential.attrs["compression"] == "none"


def test_the_errors_of_two_compressions_add_up(run: xr.Dataset, tmp_path: Path) -> None:
    once = read(
        write(run, tmp_path / "a.nc", compress={"potential": Tolerance(absolute=0.1)})
    )
    twice = read(
        write(once, tmp_path / "b.nc", compress={"potential": Tolerance(absolute=0.2)})
    )
    assert twice.potential.attrs["compression_error"] == pytest.approx(0.3)


@pytest.mark.parametrize("method", METHODS)
def test_the_catalogue_opens_compressed_files(
    run: xr.Dataset, tmp_path: Path, method: str
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    tolerance = Tolerance(absolute=0.01, method=method)
    write(run, folder / "target.nc", compress={"potential": tolerance})
    places = {"catalog": tmp_path / "runs", "remote": tmp_path / "remote"}
    record = catalog.register(folder, study="s", preset="p", upload=True, **places)
    ds = catalog.open(record.run_id, "target", mirror=tmp_path / "mirror", **places)
    assert ds.potential.dims == run.potential.dims
    assert float(abs(ds.potential - run.potential).max()) <= 0.01
    assert ds.potential.attrs["compression_method"] == method
    ds.close()


@pytest.mark.parametrize("live", [False, True])
def test_two_species_are_smaller_than_with_one_error(
    run: xr.Dataset, tmp_path: Path, live: bool
) -> None:
    flux = run[["flux_x"]]
    noise = np.random.default_rng(0).normal(size=flux.flux_x.shape)  # of the markers
    flux["flux_x"] = flux.flux_x * (1.0 + 0.02 * noise)
    flux.flux_x.attrs = run.flux_x.attrs
    dims = ["t", "x", "y"]
    span = (flux.flux_x.max(dims) - flux.flux_x.min(dims)).values
    assert span[0] / span[1] > 0.9e5

    def stored(name: str, error: object) -> Path:
        if not live:
            return write(flux, tmp_path / name, compress={"flux_x": error})
        with OutputWriter(
            tmp_path / name, compress={"flux_x": error}, records=20
        ) as writer:
            for k in range(0, flux.sizes["t"], 20):
                writer.append(flux.isel(t=slice(k, k + 20)))
        assert writer.blocks > 1
        return writer.path

    each = stored("each.nc", 1e-3)
    one = stored("one.nc", Tolerance(absolute=1e-3 * span[1]))
    assert each.stat().st_size < 0.9 * one.stat().st_size
    back = read(each).flux_x
    assert (abs(back - flux.flux_x).max(dims).values <= 1e-3 * span).all()
    np.testing.assert_allclose(back.attrs["compression_error"], 1e-3 * span)


def test_an_error_and_a_method_for_each_species(
    run: xr.Dataset, tmp_path: Path
) -> None:
    errors = {
        "ions": Tolerance(absolute=1e13, method="knots"),
        "electrons": Tolerance(relative=1e-2, method="prediction"),
    }
    back = read(write(run, tmp_path / "a.nc", compress={"flux_x": errors})).flux_x
    assert back.attrs["compression_method"] == "knots, prediction"
    electrons = run.flux_x[:, 0]
    allowed = [1e-2 * float(electrons.max() - electrons.min()), 1e13]
    np.testing.assert_allclose(back.attrs["compression_error"], allowed)
    found = abs(back - run.flux_x).max(["t", "x", "y"])
    assert (found > 0.0).all() and (found <= allowed).all()


def test_a_species_that_is_not_named_is_exact(run: xr.Dataset) -> None:
    small, _ = compress(run, {"flux_x": {"ions": 1e-3}})
    assert "flux_x" not in small and "flux_x_species_1" in small
    back = decoded(small).flux_x
    xr.testing.assert_equal(back[:, 0], run.flux_x[:, 0])
    assert (
        back.attrs["compression_error"][0] == 0.0 < back.attrs["compression_error"][1]
    )
    assert back.attrs["units"] == run.flux_x.attrs["units"]
    # none named: stored as it is
    xr.testing.assert_identical(compress(run, {"flux_x": {}})[0], run)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_species_that_cannot_be_compressed_leaves_the_others(
    run: xr.Dataset, value: float
) -> None:
    where = np.s_[:, 1] if np.isnan(value) else np.s_[3, 1, 2, 2]
    run["flux_x"].values[where] = value
    back = decoded(compress(run, {"flux_x": Tolerance(absolute=1e17)})[0]).flux_x
    np.testing.assert_array_equal(back[:, 1], run.flux_x[:, 1])
    assert list(back.attrs["compression_error"]) == [1e17, 0.0]


def test_one_species_without_a_coordinate() -> None:
    ds = xr.Dataset({"v": (("species", "t", "sample"), series(60, 8)[None])})
    back = decoded(compress(ds, {"v": {0: 1e-3}})[0]).v
    assert back.dims == ds.v.dims and back.shape == ds.v.shape
    error = back.attrs["compression_error"]
    assert error.shape == (1,) and 0.0 < float(abs(back - ds.v).max()) <= error[0]


def test_the_errors_of_each_species_add_up(run: xr.Dataset, tmp_path: Path) -> None:
    first = {"flux_x": {"electrons": Tolerance(absolute=1e17)}}
    second = {"flux_x": Tolerance(absolute=1e12)}
    once = read(write(run, tmp_path / "a.nc", compress=first))
    twice = read(write(once, tmp_path / "b.nc", compress=second)).flux_x
    np.testing.assert_allclose(twice.attrs["compression_error"], [1e17 + 1e12, 1e12])


def test_wrong_species_are_refused(run: xr.Dataset) -> None:
    with pytest.raises(ValueError, match=r"flux_x: no species \['ion'\]"):
        compress(run, {"flux_x": {"ion": 1e-3}})
    with pytest.raises(ValueError, match="potential has no species"):
        compress(run, {"potential": {"ions": 1e-3}})


@pytest.mark.parametrize("order", ["before", "after"])
def test_the_name_of_a_part_is_taken(run: xr.Dataset, order: str) -> None:
    other = {"flux_x_species_0": run.potential}
    flux = {"flux_x": run.flux_x}
    ds = xr.Dataset({**other, **flux} if order == "before" else {**flux, **other})
    with pytest.raises(ValueError, match="flux_x_species_0 is the name of a species"):
        compress(ds, {"flux_x": 1e-3})


@pytest.mark.parametrize("slow", [False, True])
def test_auto_keeps_the_smallest(slow: bool) -> None:
    t = np.arange(400)[:, None] * (0.003 if slow else 1.3)
    ds = xr.Dataset({"v": (("t", "sample"), np.cos(t + np.arange(30)))})
    sizes = {
        method: compress(ds, {"v": Tolerance(1e-3, method=method)})[0].v.nbytes
        for method in ("knots", "prediction")
    }
    assert min(sizes, key=lambda method: sizes[method]) == (
        "knots" if slow else "prediction"
    )
    small, _ = compress(ds, {"v": Tolerance(1e-3)})
    assert small.v.nbytes == min(sizes.values())


def test_a_constant_species_is_exact_for_an_absolute_error() -> None:
    values = np.stack([series(60, 8), np.full((60, 8), 0.1234)], axis=1)
    ds = xr.Dataset({"v": (("t", "species", "sample"), values)})
    back = decoded(compress(ds, {"v": Tolerance(absolute=0.01, method="knots")})[0]).v
    np.testing.assert_array_equal(back[:, 1], values[:, 1])
    assert list(back.attrs["compression_error"]) == [0.01, 0.0]


def test_the_error_of_a_selected_species_is_kept(
    run: xr.Dataset, tmp_path: Path
) -> None:
    first = {"flux_x": {"electrons": Tolerance(absolute=1e17)}}
    once = read(write(run, tmp_path / "a.nc", compress=first))[["flux_x"]]
    assert once.flux_x.attrs["compression_species"] == '["electrons", "ions"]'
    second = {"flux_x": Tolerance(absolute=1e12, method="knots")}
    for species, expected in (
        (["electrons"], [1e17 + 1e12]),
        (["ions"], [1e12]),
        (["ions", "electrons"], [1e12, 1e17 + 1e12]),
    ):
        back = decoded(compress(once.sel(species=species), second)[0]).flux_x
        np.testing.assert_allclose(back.attrs["compression_error"], expected)
        assert json.loads(back.attrs["compression_species"]) == species
    for species, expected in (("electrons", 1e17 + 1e12), ("ions", 1e12)):
        back = decoded(compress(once.sel(species=species), second)[0]).flux_x
        assert back.attrs["compression_error"] == pytest.approx(expected)
        assert "compression_species" not in back.attrs
    # without the names, and for an unknown one: the largest
    unnamed = once.isel(species=[1]).drop_vars("species")
    for ds in (unnamed, once.isel(species=[1]).assign_coords(species=["muons"])):
        back = decoded(compress(ds, second)[0]).flux_x
        np.testing.assert_allclose(back.attrs["compression_error"], [1e17 + 1e12])


def test_an_encoding_for_a_compressed_variable_is_refused(
    run: xr.Dataset, tmp_path: Path
) -> None:
    how = {"flux_x": {"zlib": True}}
    with pytest.raises(ValueError, match=r"\['flux_x'\] are compressed"):
        write(run, tmp_path / "a.nc", compress=1e-3, encoding=how)
    path = write(run, tmp_path / "a.nc", compress={"potential": 1e-3}, encoding=how)
    xr.testing.assert_equal(read(path).flux_x, run.flux_x)


@pytest.mark.parametrize("how", [{"engine": "scipy"}, {"engine": "h5netcdf"}])
def test_decompressed_output_is_written_with_any_engine(
    run: xr.Dataset, tmp_path: Path, how: dict[str, str]
) -> None:
    run = run.drop_vars("sample_id")  # netCDF3 has no 64-bit integers
    back = read(write(run, tmp_path / "a.nc", compress=1e-3))
    again = read(write(back, tmp_path / "b.nc", **how), **how)
    for name in ("compression_species", "compression_method"):
        assert again.flux_x.attrs[name] == back.flux_x.attrs[name]
    third = decoded(compress(again, {"flux_x": Tolerance(1e-3, method="knots")})[0])
    np.testing.assert_allclose(
        third.flux_x.attrs["compression_error"],
        2 * back.flux_x.attrs["compression_error"],
        rtol=0.01,
    )


@pytest.mark.parametrize("value", [["a", "b"], "a", 3])
def test_names_of_species_that_are_not_ours(run: xr.Dataset, value: object) -> None:
    run.flux_x.attrs.update(
        compression_method="knots", compression_error=1e17, compression_species=value
    )
    tolerance = Tolerance(absolute=1e12, method="knots")
    back = decoded(compress(run, {"flux_x": tolerance})[0]).flux_x
    np.testing.assert_allclose(back.attrs["compression_error"], [1e17 + 1e12] * 2)


def test_the_byte_order_is_kept(run: xr.Dataset) -> None:
    run["flux_x"] = run.flux_x.astype(">f8")
    tolerance = Tolerance(1e-3, method="knots")
    assert decoded(compress(run, {"flux_x": tolerance})[0]).flux_x.dtype == ">f8"
