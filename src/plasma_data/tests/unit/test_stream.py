"""Output written in blocks while a run goes: the same data, the error, and failures."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import (
    FormatError,
    OutputWriter,
    Tolerance,
    compression,
    provenance,
    read,
    stream,
    write,
)
from plasma_data.compression import BLOCKS, METHODS, open_dataset

pytest.importorskip("pcodec")
pytest.importorskip("hdf5plugin")

COMPRESS = {
    "flux_x": 1e-3,
    "potential": Tolerance(absolute=1e-2, method="sz3"),
    "sample_x": Tolerance(absolute=1e-3),
}


def run_output(times: int = 50) -> xr.Dataset:
    """Two species, a potential that grows from zero, orbits with gaps, a static field."""
    t, x, y = np.arange(times) * 1e-9, np.linspace(0, 1, 12), np.linspace(0, 1, 9)
    wave = np.sin(3 * x[:, None] + 2 * y - 1.5e8 * t[:, None, None])
    grown = wave * np.linspace(0.0, 1.0, times)[:, None, None] ** 2
    orbits = np.cos(0.3 * np.arange(times)[:, None] + np.arange(10)).reshape(-1, 2, 5)
    orbits[times // 2 :, 0, 3] = np.nan
    ids = np.where(np.isnan(orbits), -1, np.arange(5))
    return xr.Dataset(
        {
            "flux_x": (
                ("t", "species", "x", "y"),
                np.stack([1e20 * wave, 1e15 * grown], axis=1),
                {"units": "1/(m^2 s)"},
            ),
            "potential": (("t", "x", "y"), 5 * grown, {"units": "V"}),
            "b_field_z": (("x", "y"), np.full((12, 9), 0.02), {"units": "T"}),
            "sample_x": (("t", "species", "sample"), orbits, {"units": "m"}),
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
            **provenance("plasma-data", parameters="a: 1"),
        },
    )


def test_five_blocks_read_back_as_one_file(tmp_path: Path) -> None:
    ds = run_output(50)
    with OutputWriter(tmp_path / "live.nc", compress=COMPRESS, records=10) as writer:
        for k in range(50):
            writer.append(ds.isel(t=[k]))
            assert writer.pending == (k + 1) % 10
    assert (writer.blocks, writer.times) == (5, 50)
    live = read(writer.path)
    once = read(write(ds, tmp_path / "once.nc", compress=COMPRESS))
    assert dict(live.sizes) == dict(once.sizes)
    assert set(live.variables) == set(once.variables)
    assert live.attrs == once.attrs
    for name in ds.variables:
        assert live[name].dims == once[name].dims == ds[name].dims
        assert (
            live[name].attrs["units"] == ds[name].attrs["units"]
            if name != "species"
            else True
        )
        if name not in COMPRESS:
            xr.testing.assert_identical(live[name].variable, ds[name].variable)
    for name in COMPRESS:
        np.testing.assert_array_equal(np.isnan(live[name]), np.isnan(ds[name]))
        allowed = live[name].attrs["compression_error"]
        found = abs(live[name] - ds[name]).max(set(ds[name].dims) - {"species"})
        assert (found > 0.0).all() and (found <= allowed).all()
    # a relative error is one of the range up to the block: at most that of the whole
    assert (
        live.flux_x.attrs["compression_error"]
        <= once.flux_x.attrs["compression_error"] * 1.0000001
    ).all()


def test_the_error_of_a_quiet_start_follows_the_range_so_far(tmp_path: Path) -> None:
    t = np.arange(40.0)
    values = np.where(t[:, None] < 20, 1e-6, 1.0) * np.sin(t[:, None] + np.arange(6))
    ds = run_output(40)[["potential"]].isel(x=slice(0, 6), y=0, drop=True)
    ds["potential"] = ds.potential.copy(data=values)
    with OutputWriter(tmp_path / "a.nc", compress=1e-2, records=20) as writer:
        for k in range(0, 40, 5):
            writer.append(ds.isel(t=slice(k, k + 5)))
    error = abs(read(writer.path).potential - ds.potential)
    assert float(error[:20].max()) <= 1e-2 * 2e-6
    assert 2e-8 < float(error[20:].max()) <= 1e-2 * 2.0
    # a quiet block after a loud one gets the error of the range so far
    with OutputWriter(tmp_path / "b.nc", compress=1e-2, records=20) as writer:
        writer.append(ds.isel(t=slice(20, 40)))
        later = ("t", ds.t[20:].values + 1.0, {"units": "s"})
        writer.append(ds.isel(t=slice(0, 20)).assign_coords(t=later))
    back = read(writer.path)
    assert float(abs(back.potential[20:].values - values[:20]).max()) > 2e-8


def test_the_range_so_far_has_both_ends(tmp_path: Path) -> None:
    ds = run_output(20)[["potential"]]
    values = np.random.default_rng(1).random(ds.potential.shape)
    values[:10] -= 1.0  # -1 to 0, then 0 to 1, and the other way round
    for name, signed in (("a.nc", values), ("b.nc", -values)):
        ds["potential"] = ds.potential.copy(data=signed)
        with OutputWriter(tmp_path / name, compress=1e-2, records=10) as writer:
            writer.append(ds.isel(t=slice(0, 10)))
            writer.append(ds.isel(t=slice(10, 20)))
        error = read(writer.path).potential.attrs["compression_error"]
        assert error == pytest.approx(2e-2, rel=0.01)


def test_nothing_to_compress_at_first(tmp_path: Path) -> None:
    ds = run_output(30)[["potential", "sample_x"]]
    ds["potential"] = ds.potential.where(ds.t >= ds.t[10], 0.0).assign_attrs(units="V")
    ds["sample_x"] = ds.sample_x.where(ds.t >= ds.t[20]).assign_attrs(units="m")
    with OutputWriter(tmp_path / "a.nc", compress=1e-3, records=10) as writer:
        for k in range(0, 30, 10):
            writer.append(ds.isel(t=slice(k, k + 10)))
    back = read(writer.path)
    assert (back.potential[:10] == 0.0).all() and back.sample_x[:20].isnull().all()
    for name in ds.data_vars:
        np.testing.assert_array_equal(np.isnan(back[name]), np.isnan(ds[name]))
        found = abs(back[name] - ds[name]).max(set(ds[name].dims) - {"species"})
        assert (found > 0.0).all() and (found <= back[name].compression_error).all()


def test_the_method_of_a_block_is_kept_and_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tried = []
    compress = compression.compress_parts

    def recorded(ds: xr.Dataset, tolerances: dict[str, list[Tolerance]]) -> tuple:
        tried.append({name: t[0].method for name, t in tolerances.items()})
        return compress(ds, tolerances)

    monkeypatch.setattr(compression, "compress_parts", recorded)
    monkeypatch.setattr(stream, "_TRY_EVERY", 3)
    ds = run_output(40)[["potential", "sample_x"]].isel(sample=slice(0, 3))
    errors = {"potential": Tolerance(absolute=1e-3, method="sz3"), "sample_x": 1e-3}
    with OutputWriter(tmp_path / "a.nc", compress=errors, records=10) as writer:
        writer.append(ds.isel(t=slice(0, 10)))
        for k in range(10, 40, 10):
            writer.append(ds.isel(t=slice(k, k + 10)))
    first = read(writer.path).sample_x.attrs["compression_method"].split(", ")
    assert [t["potential"] for t in tried] == ["sz3"] * 4
    kept = [t["sample_x"] for t in tried]
    assert (kept[0], kept[3]) == ("auto", "auto")
    assert kept[1] == kept[2] and kept[1] in first


def test_a_method_that_fails_is_not_kept(tmp_path: Path) -> None:
    ds = run_output(30)[["potential"]]
    values = ds.potential.values.copy()
    values[10:20, 0, 0] = np.inf  # this block is stored exactly, and so are those after
    values[20:] = np.nan
    ds["potential"] = ds.potential.copy(data=values)
    with OutputWriter(tmp_path / "a.nc", compress=1e-3, records=10) as writer:
        for k in range(0, 30, 10):
            writer.append(ds.isel(t=slice(k, k + 10)))
            assert (("potential", 0) in writer._methods) == (k == 0)
    np.testing.assert_array_equal(read(writer.path).potential[10:], values[10:])


def test_without_compression_the_blocks_are_exact(tmp_path: Path) -> None:
    ds = run_output(7)
    with OutputWriter(tmp_path / "a.nc", records=3) as writer:
        writer.append(ds.isel(t=slice(0, 5)))
        writer.append(ds.isel(t=slice(5, 7)))
    assert writer.blocks == 2
    xr.testing.assert_identical(
        read(writer.path), read(write(ds, tmp_path / "b.nc", engine="h5netcdf"))
    )


def test_the_buffer_is_written_when_it_is_large(tmp_path: Path) -> None:
    ds = run_output(6)
    one = ds.isel(t=[0]).drop_vars(["b_field_z", "x", "y", "species"]).nbytes
    writer = OutputWriter(tmp_path / "a.nc", records=100, max_bytes=2 * one)
    for k in range(5):
        writer.append(ds.isel(t=[k]))
    assert (writer.blocks, writer.times, writer.pending) == (2, 4, 1)


def test_the_records_are_copied(tmp_path: Path) -> None:
    ds = run_output(2)
    expected = ds.potential.values.copy()
    writer = OutputWriter(tmp_path / "a.nc", records=10)
    writer.append(ds)
    ds.potential.values[:] = -1.0  # a run reuses its arrays
    writer.close()
    np.testing.assert_array_equal(read(writer.path).potential, expected)


def test_records_can_follow_a_close(tmp_path: Path) -> None:
    ds = run_output(6)
    writer = OutputWriter(tmp_path / "a.nc", compress=1e-2, records=100)
    writer.append(ds.isel(t=slice(0, 4)))
    writer.close()
    writer.close()
    assert read(writer.path).sizes["t"] == 4
    writer.append(ds.isel(t=slice(4, 6)))
    writer.close()
    np.testing.assert_array_equal(read(writer.path).t, ds.t)


def test_attributes_that_change_are_those_of_the_last_record(tmp_path: Path) -> None:
    ds = run_output(2)
    writer = OutputWriter(tmp_path / "a.nc", records=1)
    writer.append(ds.isel(t=[0]).assign_attrs(note="first", zones=[1, 2, 3]))
    writer.append(ds.isel(t=[1]).assign_attrs(note="last", zones=[1, 2]))
    back = read(writer.path)
    assert back.attrs["note"] == "last" and list(back.attrs["zones"]) == [1, 2]


def test_a_killed_run_keeps_its_complete_blocks(tmp_path: Path) -> None:
    script = f"""
import os, signal
from plasma_data import OutputWriter
from plasma_data.tests.unit.test_stream import run_output
ds = run_output(50)
writer = OutputWriter({str(tmp_path / "a.nc")!r}, compress=1e-2, records=10)
for k in range(37):
    writer.append(ds.isel(t=[k]))
os.kill(os.getpid(), signal.SIGKILL)
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run([sys.executable, "-c", script], env=env, timeout=100)
    assert done.returncode == -signal.SIGKILL
    np.testing.assert_array_equal(read(tmp_path / "a.nc").t, run_output(50).t[:30])


def test_an_incomplete_block_is_not_read_and_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = run_output(6)
    writer = OutputWriter(tmp_path / "a.nc", compress=1e-2, records=3)
    writer.append(ds.isel(t=slice(0, 3)))

    def full_disk(group: h5py.Group, block: xr.Dataset, encoding: object) -> None:
        group["potential"] = np.zeros(3)
        raise OSError("no space left on device")

    monkeypatch.setattr(compression, "write_block", full_disk)
    with pytest.raises(OSError, match="no space"):
        writer.append(ds.isel(t=slice(3, 6)))
    monkeypatch.undo()
    with h5py.File(writer.path) as file:
        assert "block_000001" in file and file.attrs[BLOCKS] == 1
    assert read(writer.path).sizes["t"] == 3
    assert writer.pending == 3
    writer.flush()
    assert read(writer.path).sizes["t"] == 6


def test_records_survive_a_file_that_cannot_be_made(tmp_path: Path) -> None:
    ds = run_output(6)
    (tmp_path / "sub").touch()
    writer = OutputWriter(tmp_path / "sub" / "a.nc", compress=1e-2, records=2)
    for k in range(3):
        with pytest.raises(OSError):
            writer.append(ds.isel(t=[k]))
    assert writer.pending == 3
    (tmp_path / "sub").unlink()
    writer.flush()
    assert read(writer.path).sizes["t"] == 3
    writer.append(ds.isel(t=slice(3, 6)))
    np.testing.assert_array_equal(read(writer.path).t, ds.t)


def test_adding_a_block_does_not_look_at_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import h5netcdf

    ds = run_output(6)
    writer = OutputWriter(tmp_path / "a.nc", compress=1e-2, records=2)
    writer.append(ds.isel(t=[0]))

    def visits_all_objects(*args: object, **kwargs: object) -> None:
        raise AssertionError("opened as netCDF, which takes longer with every block")

    monkeypatch.setattr(h5netcdf, "File", visits_all_objects)
    writer.append(ds.isel(t=slice(1, 6)))
    monkeypatch.undo()
    assert read(writer.path).sizes["t"] == 6


def test_a_species_that_appears_later_keeps_the_error_of_each(tmp_path: Path) -> None:
    ds = run_output(50)[["flux_x"]]
    late = ds.flux_x.where((ds.species == "electrons") | (ds.t >= ds.t[20]), 0.0)
    ds["flux_x"] = late.assign_attrs(units="1/(m^2 s)")
    with OutputWriter(tmp_path / "a.nc", compress=1e-3, records=10) as writer:
        writer.append(ds.isel(t=slice(0, 20)))
        writer.append(ds.isel(t=slice(20, 50)))
    error = abs(read(writer.path).flux_x - ds.flux_x).max(["t", "x", "y"])
    dims = ["t", "x", "y"]
    span = ds.flux_x.max(dims) - ds.flux_x.min(dims)
    assert (error <= 1e-3 * span).all() and (error > 0).all()


def test_coordinates_over_the_time_are_kept(tmp_path: Path) -> None:
    ds = run_output(7).assign_coords(step=("t", np.arange(7) * 10))
    ds = ds.assign_coords(gap=(("t", "x"), np.random.default_rng(1).random((7, 12))))
    with OutputWriter(tmp_path / "a.nc", compress=1e-2, records=3) as writer:
        for k in range(7):
            writer.append(ds.isel(t=[k]))
    back = read(writer.path)
    assert set(back.coords) == set(ds.coords)
    for name in ("step", "gap"):
        np.testing.assert_array_equal(back[name], ds[name])


def test_a_block_can_have_another_method(tmp_path: Path) -> None:
    ds = run_output(30)[["potential"]]
    writer = OutputWriter(tmp_path / "a.nc", compress=1e-2, records=10)
    for k, method in enumerate(METHODS):
        writer._tolerances = {"potential": [Tolerance(absolute=1e-2, method=method)]}
        writer.append(ds.isel(t=slice(10 * k, 10 * k + 9)))
        writer._tolerances = {"potential": [Tolerance(absolute=1e-2, method=method)]}
        writer.append(ds.isel(t=[10 * k + 9]))
    back = read(writer.path)
    assert back.potential.attrs["compression_method"] == ", ".join(METHODS)
    assert 0 < float(abs(back.potential - ds.potential).max()) <= 1e-2


def test_no_block_yet(tmp_path: Path) -> None:
    writer = OutputWriter(tmp_path / "sub" / "a.nc", records=10)
    writer.close()
    assert not writer.path.exists()
    writer.append(run_output(3))
    with open_dataset(writer.path) as ds:
        assert "t" not in ds.dims and "b_field_z" in ds
        assert BLOCKS not in ds.attrs


def test_wrong_records(tmp_path: Path) -> None:
    ds = run_output(4)
    with pytest.raises(ValueError, match="at least 1"):
        OutputWriter(tmp_path / "a.nc", records=0)
    writer = OutputWriter(tmp_path / "a.nc", compress={"phi": 1e-2})
    with pytest.raises(ValueError, match="no variables"):
        writer.append(ds)
    assert not writer.path.exists()
    writer = OutputWriter(tmp_path / "a.nc")
    with pytest.raises(FormatError, match="dim 't'"):
        writer.append(ds.isel(t=0))
    writer.append(ds)
    with pytest.raises(FormatError, match="not after the last"):
        writer.append(ds)
    with pytest.raises(FormatError, match="at least one time"):
        writer.append(ds.isel(t=slice(0, 0)))
    later = ds.assign_coords(t=("t", ds.t.values + 1.0, {"units": "s"}))
    swapped = later.assign_coords(species=["ions", "electrons"])
    moved = later.assign_coords(x=("x", 2 * ds.x.values, {"units": "m"}))
    for other, name in (
        (swapped, "species"),
        (moved, "x"),
        (later.drop_vars("y"), "y"),
        (later.assign_coords(z0=1.0), "z0"),
    ):
        with pytest.raises(FormatError, match=name):
            writer.append(other)
    dates = np.datetime64("2026-01-01", "ns") + np.arange(4)
    for values in (["a", "b", "c", "d"], dates):
        other = later.assign_coords(label=("t", values))
        with pytest.raises(FormatError, match="not numbers"):
            OutputWriter(tmp_path / "b.nc").append(other)
    for other in (ds.drop_vars("potential"), ds.isel(x=slice(0, 4))):
        with pytest.raises(FormatError, match="potential"):
            writer.append(other)


def test_the_units_stay_those_of_the_first_record(tmp_path: Path) -> None:
    ds = run_output(4)
    ds["my_own"] = ds.potential.assign_attrs(units="K")  # not a name of the format
    writer = OutputWriter(tmp_path / "a.nc")
    writer.append(ds.isel(t=slice(0, 2)))
    rest = ds.isel(t=slice(2, 4))
    with pytest.raises(FormatError, match="my_own"):
        writer.append(rest.assign(my_own=rest.my_own.assign_attrs(units="eV")))
    writer.append(rest)


def test_axes_of_equal_length_are_not_exchanged(tmp_path: Path) -> None:
    ds = run_output(4).isel(x=slice(0, 9))
    ds = ds.assign_coords(y=("y", ds.x.values, {"units": "m"}))
    along_x = ds.potential[:, :, 0]
    # a variable of one's own: the format fixes the order for its names
    bare = ds.drop_vars(list(ds.data_vars))
    first, later = slice(0, 2), slice(2, 4)
    writer = OutputWriter(tmp_path / "a.nc")
    writer.append(bare.assign(my_own=along_x).isel(t=first))
    along_y = (("t", "y"), along_x.values, {"units": "V"})
    with pytest.raises(FormatError, match="my_own.*differ from the first"):
        writer.append(bare.assign(my_own=along_y).isel(t=later))
    writer.append(bare.assign(my_own=along_x).isel(t=later))


def test_attributes_come_back_as_from_write(tmp_path: Path) -> None:
    ds = run_output(4)
    attrs = {"names": ["a", "b"], "one": ["a"], "level": [1.0], "range": [1.0, 2.0]}
    ds["potential"] = ds.potential.assign_attrs(attrs)
    with OutputWriter(tmp_path / "a.nc", records=2) as writer:
        writer.append(ds)
    once = read(write(ds, tmp_path / "b.nc", engine="h5netcdf")).potential.attrs
    live = read(writer.path).potential.attrs
    assert {k: type(v) for k, v in live.items()} == {
        k: type(v) for k, v in once.items()
    }
    for key, value in once.items():
        assert np.array_equal(live[key], value)


def test_a_missing_extra_is_an_error_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    with pytest.raises(ImportError, match=r"plasma-data\[compression\]"):
        OutputWriter(tmp_path / "a.nc", compress=1e-2)


def test_each_species_keeps_its_own_method(tmp_path: Path) -> None:
    t = np.arange(60)[:, None]
    fast = np.cos(1.3 * t + np.arange(50))
    slow = 1e-5 * np.where(t < 30, 1.0, 2.0) * np.abs(t - 15.0) * np.ones(50)
    ds = run_output(60)[["t", "species"]]
    orbits = np.stack([fast, slow], axis=1)
    ds["sample_x"] = (("t", "species", "sample"), orbits, {"units": "m"})
    with OutputWriter(tmp_path / "a.nc", compress=1e-3, records=20) as writer:
        for k in range(0, 60, 20):
            writer.append(ds.isel(t=slice(k, k + 20)))
            assert writer._methods["sample_x", 0] != writer._methods["sample_x", 1]
    back = open_dataset(writer.path).sample_x
    span = ds.sample_x.max(["t", "sample"]) - ds.sample_x.min(["t", "sample"])
    assert (abs(back - ds.sample_x).max(["t", "sample"]) <= 1e-3 * span).all()


def test_an_infinity_spoils_only_its_block_and_species(tmp_path: Path) -> None:
    ds = run_output(30)[["flux_x"]]
    ds.flux_x.values[12, 1, 0, 0] = np.inf
    errors = {"flux_x": Tolerance(absolute=1e12)}
    with OutputWriter(tmp_path / "a.nc", compress=errors, records=10) as writer:
        for k, ions in ((0, True), (10, False), (20, True)):
            writer.append(ds.isel(t=slice(k, k + 10)))
            assert ("flux_x", 0) in writer._methods
            assert (("flux_x", 1) in writer._methods) == ions
    back = read(writer.path).flux_x
    np.testing.assert_array_equal(back[10:20, 1], ds.flux_x[10:20, 1])


def test_an_error_for_one_species(tmp_path: Path) -> None:
    ds = run_output(20)
    errors = {"flux_x": {"electrons": 1e-3}}
    with OutputWriter(tmp_path / "a.nc", compress=errors, records=10) as writer:
        writer.append(ds)
    back = read(writer.path).flux_x
    np.testing.assert_array_equal(back[:, 1], ds.flux_x[:, 1])
    assert (
        back.attrs["compression_error"][0] > 0.0 == back.attrs["compression_error"][1]
    )


def test_many_species_keep_their_order(tmp_path: Path) -> None:
    names = [f"s{k}" for k in range(12)]  # HDF5 lists 10 and 11 before 2
    ds = run_output(20).drop_dims(["species", "x", "y"]).assign_coords(species=names)
    orbits = np.arange(1.0, 13.0)[:, None] * np.sin(np.arange(20)[:, None, None] * 0.1)
    ds["sample_x"] = (("t", "species", "sample"), orbits, {"units": "m"})
    ds.attrs.update(mass=[1e-27] * 12, charge=[1.6e-19] * 12)
    with OutputWriter(tmp_path / "a.nc", compress=1e-3, records=10) as writer:
        writer.append(ds)
    back = read(writer.path).sample_x
    assert json.loads(back.attrs["compression_species"]) == names
    errors = back.attrs["compression_error"]
    assert (np.diff(errors) > 0.0).all()
    assert (abs(back - ds.sample_x).max(["t", "sample"]) <= errors).all()


@pytest.mark.parametrize("number", [1, 2])
def test_compressed_output_written_again_in_blocks(tmp_path: Path, number: int) -> None:
    ds = run_output(30)[["flux_x"]].isel(species=slice(0, number))
    ds.attrs.update(mass=[1e-27] * number, charge=[1.6e-19] * number)
    first = {"flux_x": Tolerance(absolute=1e17, method="knots")}
    once = read(write(ds, tmp_path / "a.nc", compress=first))
    once.flux_x.values[10:20] = 3.0  # a block that is stored exactly
    with OutputWriter(tmp_path / "b.nc", compress=first, records=10) as writer:
        for k in range(0, 30, 10):
            writer.append(once.isel(t=slice(k, k + 10)))
    errors = read(writer.path).flux_x.attrs["compression_error"]
    assert errors.shape == (number,)
    assert errors[0] == pytest.approx(2e17)


def test_a_dataset_that_is_not_in_the_format(tmp_path: Path) -> None:
    values = np.sin(np.arange(20.0)[:, None, None] * 0.1 + np.arange(48).reshape(6, 8))
    ds = xr.Dataset({"data": (("t", "vx", "column"), values)}, {"t": np.arange(20.0)})
    with pytest.raises(FormatError, match="unknown dimensions"):
        OutputWriter(tmp_path / "a.nc").append(ds)
    writer = OutputWriter(
        tmp_path / "a.nc", compress=1e-3, records=8, check_format=False
    )
    with writer:
        writer.append(ds)
    back = open_dataset(writer.path)["data"]
    assert 0.0 < abs(back.values - values).max() <= 1e-3 * np.ptp(values)
