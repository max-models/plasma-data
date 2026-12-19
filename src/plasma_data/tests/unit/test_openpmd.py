"""openPMD files of the beam markers and the marker samples: round trips and readers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from plasma_data import (
    FORMAT,
    FormatError,
    Placement,
    beam_markers,
    state_mass,
    validate,
)
from plasma_data.openpmd import (
    ELEMENTARY_CHARGE,
    beam_markers_from_impactx,
    beam_markers_from_openpmd,
    beam_markers_to_impactx,
    beam_markers_to_openpmd,
    charge_number,
    samples_from_openpmd,
    samples_to_openpmd,
)

h5py = pytest.importorskip("h5py")

DEUTERON = 3.3435837768e-27
M_E = 9.1093837015e-31
M_P = 1.67262192369e-27
C = 299792458.0


def _markers(num: int = 7, **kwargs) -> xr.Dataset:
    rng = np.random.default_rng(3)
    position = rng.normal(0.0, 0.02, (3, num))
    velocity = np.vstack([np.full(num, 9.8e6), rng.normal(0.0, 5e4, (2, num))])
    state = np.array(["-", "0", "+"])[np.arange(num) % 3]
    return beam_markers(
        position,
        velocity,
        rng.uniform(1e15, 2e15, num),
        mass=DEUTERON,
        state=state,
        **kwargs,
    )


def _samples(times=(0.0, 1e-9, 2e-9), species=("e", "H+"), size=5) -> xr.Dataset:
    rng = np.random.default_rng(1)
    shape = (len(times), len(species), size)
    dims = ("t", "species", "sample")
    variables = {
        "sample_x": (dims, rng.normal(0.0, 1e-3, shape), {"units": "m"}),
        "sample_y": (dims, rng.normal(0.0, 1e-3, shape), {"units": "m"}),
        "sample_vx": (dims, rng.normal(0.0, 1e5, shape), {"units": "m/s"}),
        "sample_vy": (dims, rng.normal(0.0, 1e5, shape), {"units": "m/s"}),
        "sample_vz": (dims, rng.normal(0.0, 1e5, shape), {"units": "m/s"}),
        "sample_weight": (dims, rng.uniform(1.0, 2.0, shape), {"units": "1"}),
        "sample_id": (
            dims,
            np.broadcast_to(np.arange(size, dtype=np.int64), shape).copy(),
            {"units": "1"},
        ),
    }
    masses = {"e": M_E, "H+": M_P}
    charges = {"e": -ELEMENTARY_CHARGE, "H+": ELEMENTARY_CHARGE}
    ds = xr.Dataset(
        variables,
        coords={
            "t": ("t", np.asarray(times), {"units": "s"}),
            "species": list(species),
        },
        attrs={
            "Conventions": FORMAT,
            "frame": "cartesian",
            "mass": [masses[s] for s in species],
            "charge": [charges[s] for s in species],
            "code": "test",
        },
    )
    if len(times) > 1:  # the electrons lose two markers at the second record
        ds["sample_id"][1, 0, 3:] = -1
        for name in ds.data_vars:
            if name != "sample_id":
                ds[name][1, 0, 3:] = np.nan
    assert validate(ds, require_provenance=False) == []
    return ds


def _assert_same(written: xr.Dataset, read: xr.Dataset) -> None:
    xr.testing.assert_allclose(written, read, rtol=1e-14, atol=0.0)
    assert set(written.attrs) == set(read.attrs)
    for key, value in written.attrs.items():
        assert np.array_equal(np.asarray(value), np.asarray(read.attrs[key])), key


# ---------------------------------------------------------------- beam markers


def test_beam_markers_round_trip(tmp_path) -> None:
    placed = Placement((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), axis_point=0.5)
    markers = _markers(beamlet=np.arange(7) // 2, source="test", placement=placed)
    path = beam_markers_to_openpmd(markers, tmp_path / "beam.h5", species="D")
    _assert_same(markers, beam_markers_from_openpmd(path))
    with h5py.File(path, "r") as h5:
        particles = h5["/data/0/particles"]
        assert sorted(particles) == ["D_minus", "D_neutral", "D_plus"]
        plus = particles["D_plus"]
        assert plus.attrs["chargeState"] == b"+"
        assert plus["charge"].attrs["value"] == pytest.approx(ELEMENTARY_CHARGE)
        # the weighting is the number of particles in one second, the ids their places
        np.testing.assert_array_equal(plus["weighting"][()], plus["rate"][()])
        np.testing.assert_array_equal(plus["id"][()], [2, 5])


def test_beam_markers_relativistic_round_trip(tmp_path) -> None:
    velocity = np.array([[0.9 * C, 0.5 * C], [0.0, 1e6], [0.0, 0.0]])
    markers = beam_markers(
        np.zeros((3, 2)), velocity, [1.0, 2.0], mass=M_E, state="-", relativistic=True
    )
    path = beam_markers_to_openpmd(markers, tmp_path / "fast.h5")
    _assert_same(markers, beam_markers_from_openpmd(path))
    with h5py.File(path, "r") as h5:
        # the physical momentum gamma m v
        px = h5["/data/0/particles/beam_minus/momentum/x"][()]
        assert px[0] == pytest.approx(M_E * 0.9 * C / np.sqrt(1 - 0.81))


def test_the_duration_scales_the_weighting(tmp_path) -> None:
    markers = _markers()
    path = beam_markers_to_openpmd(markers, tmp_path / "beam.h5", duration=1e-6)
    with h5py.File(path, "a") as h5:
        group = h5["/data/0/particles/beam_plus"]
        np.testing.assert_allclose(group["weighting"][()], group["rate"][()] * 1e-6)
        for species in h5["/data/0/particles"].values():
            del species["rate"]  # as from a code that writes no rate
    # the file's duration turns the weighting back into particles per second
    read = beam_markers_from_openpmd(path)
    np.testing.assert_allclose(read["weight"], markers["weight"], rtol=1e-14)
    with h5py.File(path, "a") as h5:
        del h5.attrs["markerDuration"]
    with pytest.raises(FormatError, match="duration"):
        beam_markers_from_openpmd(path)
    halved = beam_markers_from_openpmd(path, duration=2e-6)
    plus = (markers["state"] == "+").values
    np.testing.assert_allclose(
        halved["weight"][plus], markers["weight"][plus] / 2, rtol=1e-14
    )
    with pytest.raises(ValueError, match="duration"):
        beam_markers_to_openpmd(markers, tmp_path / "zero.h5", duration=0.0)


def test_charge_states_by_name_or_mapping(tmp_path) -> None:
    assert [charge_number(s) for s in ("-", "0", "+", "2+", "+3", "-2", "4")] == [
        -1,
        0,
        1,
        2,
        3,
        -2,
        4,
    ]
    for bad in ("H", "+2+", ""):
        with pytest.raises(ValueError, match="charges"):
            charge_number(bad)
    markers = beam_markers(
        np.zeros((3, 2)),
        np.full((3, 2), 1e5),
        1.0,
        mass=DEUTERON,
        state=["D+", "D2+"],
        states=["D+", "D2+"],
    )
    with pytest.raises(ValueError, match="charges"):
        beam_markers_to_openpmd(markers, tmp_path / "names.h5")
    path = beam_markers_to_openpmd(
        markers, tmp_path / "names.h5", charges={"D+": 1, "D2+": 2}
    )
    with h5py.File(path, "r") as h5:
        assert sorted(h5["/data/0/particles"]) == ["beam_2plus", "beam_plus"]
    _assert_same(markers, beam_markers_from_openpmd(path))
    with pytest.raises(FormatError, match="same charge"):
        beam_markers_to_openpmd(
            markers, tmp_path / "same.h5", charges={"D+": 1, "D2+": 1}
        )


def test_states_from_the_charge_of_other_codes_species(tmp_path) -> None:
    markers = _markers(6)
    path = beam_markers_to_openpmd(markers, tmp_path / "beam.h5")
    with h5py.File(path, "a") as h5:
        for key in ("states", "kinetics", "markerDuration"):
            del h5.attrs[key]
        for group in h5["/data/0/particles"].values():
            del group.attrs["chargeState"]
            del group["id"]
            group["charge"].attrs["value"] *= 2
    read = beam_markers_from_openpmd(path, duration=1.0)
    assert read.attrs["states"] == ["2-", "0", "2+"]
    # without ids, the species one after the other; relativistic without kinetics
    assert list(read["state"].values) == ["2-"] * 2 + ["0"] * 2 + ["2+"] * 2
    assert read.attrs["kinetics"] == "relativistic"
    only = beam_markers_from_openpmd(path, species="beam_neutral", duration=1.0)
    assert only.sizes["marker"] == 2


def test_beam_marker_reader_errors(tmp_path) -> None:
    path = beam_markers_to_openpmd(_markers(), tmp_path / "beam.h5")
    with pytest.raises(FormatError, match="no particles"):
        beam_markers_from_openpmd(path, species="electrons")
    with pytest.raises(KeyError, match="no iteration 3"):
        beam_markers_from_openpmd(path, iteration=3)
    assert beam_markers_from_openpmd(path, iteration=-1).sizes["marker"] == 7
    with h5py.File(path, "a") as h5:
        h5["/data/0/particles/beam_plus/mass"].attrs["value"] = 2 * DEUTERON
    # one mass per state: each species' own, whatever the root attribute says
    assert state_mass(beam_markers_from_openpmd(path), "+") == 2 * DEUTERON
    with h5py.File(path, "a") as h5:
        del h5["/data/0/particles/beam_plus/mass"]
    with pytest.raises(FormatError, match="no mass"):
        beam_markers_from_openpmd(path)
    with h5py.File(path, "a") as h5:
        del h5.attrs["mass"]
    with pytest.raises(FormatError, match="no mass for the states"):
        beam_markers_from_openpmd(path, species="beam_neutral")
    plain = tmp_path / "plain.h5"
    with h5py.File(plain, "w") as h5:
        h5.create_group("data")
    with pytest.raises(FormatError, match="not an openPMD file"):
        beam_markers_from_openpmd(plain)
    with h5py.File(plain, "a") as h5:
        h5.attrs["openPMD"] = b"1.1.0"
    with pytest.raises(FormatError, match="no iterations"):
        beam_markers_from_openpmd(plain)
    with h5py.File(plain, "a") as h5:
        h5.attrs["iterationEncoding"] = b"fileBased"
    with pytest.raises(FormatError, match="group-based"):
        beam_markers_from_openpmd(plain)
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w") as h5:
        h5.attrs["openPMD"] = b"1.1.0"
        h5.create_group("data/0/particles/beam").create_group("charge")
    with pytest.raises(FormatError, match="no weighting"):
        beam_markers_from_openpmd(empty)
    with h5py.File(empty, "a") as h5:
        h5["data/0/particles/beam"].create_dataset("weighting", data=[1.0])
    with pytest.raises(FormatError, match="no mass"):
        beam_markers_from_openpmd(empty)


def test_the_writer_refuses_markers_at_light_speed_and_openpmd_names(tmp_path) -> None:
    fast = beam_markers(np.zeros((3, 1)), [[C], [0.0], [0.0]], 1.0, mass=M_E)
    with pytest.raises(ValueError, match="speed of light"):
        beam_markers_to_openpmd(fast, tmp_path / "fast.h5")
    markers = _markers()
    markers.attrs["date"] = "today"
    with pytest.raises(FormatError, match="openPMD's own"):
        beam_markers_to_openpmd(markers, tmp_path / "date.h5")


# -------------------------------------------------------------- marker samples


def test_samples_round_trip(tmp_path) -> None:
    samples = _samples()
    path = samples_to_openpmd(samples, tmp_path / "samples.h5")
    _assert_same(samples, samples_from_openpmd(path))
    with h5py.File(path, "r") as h5:
        assert sorted(h5["/data"]) == ["0", "1", "2"]
        assert h5["/data/1"].attrs["time"] == pytest.approx(1e-9)
        # the padding is left out
        assert h5["/data/1/particles/e/id"].shape == (3,)


def test_samples_without_species_time_ids_or_velocities(tmp_path) -> None:
    one = _samples(times=(0.0,), species=("e",)).isel(t=0, species=0, drop=True)
    one.attrs.update(mass=M_E, charge=-ELEMENTARY_CHARGE)
    path = samples_to_openpmd(one, tmp_path / "one.h5", species="electrons")
    read = samples_from_openpmd(path)
    _assert_same(one, read)
    with h5py.File(path, "r") as h5:
        assert list(h5["/data/0/particles"]) == ["electrons"]
    # without ids the padding is where the positions are NaN
    padded = _samples().drop_vars("sample_id")
    path = samples_to_openpmd(padded, tmp_path / "noid.h5")
    read = samples_from_openpmd(path)
    assert "sample_id" not in read
    _assert_same(padded, read)
    # without velocities the momentum is zero
    still = _samples().drop_vars(["sample_vx", "sample_vy", "sample_vz"])
    path = samples_to_openpmd(still, tmp_path / "still.h5")
    with h5py.File(path, "r") as h5:
        momentum = h5["/data/0/particles/e/momentum/x"]
        assert momentum.attrs["value"] == 0.0
        assert tuple(momentum.attrs["shape"]) == (5,)
    read = samples_from_openpmd(path)
    np.testing.assert_array_equal(np.nan_to_num(read["sample_vx"]), 0.0)


def test_samples_reader_options(tmp_path) -> None:
    path = samples_to_openpmd(_samples(), tmp_path / "samples.h5")
    ions = samples_from_openpmd(path, species="H+")
    assert list(ions["species"].values) == ["H+"]
    assert list(ions.attrs["mass"]) == [M_P]
    assert samples_from_openpmd(path, num_samples=8).sizes["sample"] == 8
    with pytest.raises(FormatError, match="no particles"):
        samples_from_openpmd(path, species="O")
    with h5py.File(path, "a") as h5:  # as from another code
        for key in ("speciesNames", "sampleCount", "sampleDims", "mass", "charge"):
            del h5.attrs[key]
    read = samples_from_openpmd(path)
    assert list(read["species"].values) == ["H+", "e"]
    assert read.sizes["sample"] == 5
    assert list(read.attrs["mass"]) == [M_P, M_E]
    plain = tmp_path / "plain.h5"
    with h5py.File(plain, "w") as h5:
        h5.create_group("data")
    with pytest.raises(FormatError, match="not an openPMD file"):
        samples_from_openpmd(plain)


def test_samples_writer_errors(tmp_path) -> None:
    samples = _samples()
    del samples.attrs["mass"]
    with pytest.raises(FormatError):
        samples_to_openpmd(samples, tmp_path / "nomass.h5")
    fields = samples.drop_vars([n for n in samples.data_vars if "sample" in n])
    fields.attrs["mass"] = [M_E, M_P]
    with pytest.raises(FormatError, match="no marker samples"):
        samples_to_openpmd(fields, tmp_path / "none.h5")
    single = _samples(times=(0.0,), species=("e",)).isel(species=0, drop=True)
    single.attrs.update(mass=M_E)
    del single.attrs["charge"]
    with pytest.raises(FormatError, match="charge"):
        samples_to_openpmd(single, tmp_path / "nocharge.h5")


# ------------------------------------------------------- what other tools read


@pytest.mark.parametrize("which", ["beam", "samples"])
def test_the_openpmd_validator_passes(tmp_path, which) -> None:
    check_h5 = pytest.importorskip("openpmd_validator.check_h5")
    if which == "beam":
        path = beam_markers_to_openpmd(_markers(), tmp_path / "beam.h5")
    else:
        path = samples_to_openpmd(_samples(), tmp_path / "samples.h5")
    errors, _warnings = check_h5.check_file(str(path))
    assert errors == 0


def test_openpmd_api_reads_the_files(tmp_path) -> None:
    io = pytest.importorskip("openpmd_api")
    markers = _markers()
    path = beam_markers_to_openpmd(markers, tmp_path / "beam.h5")
    series = io.Series(str(path), io.Access.read_only)
    species = series.iterations[0].particles["beam_plus"]
    weighting = species["weighting"][io.Record_Component.SCALAR].load_chunk()
    x = species["position"]["x"].load_chunk()
    series.flush()
    plus = (markers["state"] == "+").values
    np.testing.assert_array_equal(weighting, markers["weight"].values[plus])
    np.testing.assert_array_equal(x, markers["position"].values[0, plus])
    assert species["charge"].unit_dimension[2] == 1.0  # time
    series.close()


def test_plasma_plots_reads_and_plots_the_files(tmp_path) -> None:
    plasma_plots = pytest.importorskip("plasma_plots")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    markers = _markers()
    beam = plasma_plots.from_openpmd(
        beam_markers_to_openpmd(markers, tmp_path / "beam.h5")
    )
    order = np.argsort(beam["id"].values)
    np.testing.assert_allclose(
        beam["vx"].values[0, order], markers["velocity"].values[0], rtol=1e-14
    )
    beam.isel(t=0).plasma.plot.phase_space(x="x", v="vx")
    samples = _samples()
    read = plasma_plots.from_openpmd(
        samples_to_openpmd(samples, tmp_path / "samples.h5")
    )
    assert read.sizes == {"t": 3, "marker": 10}
    # the two electrons lost at the second record are NaN there
    electrons = read["species"].values == "e"
    lost = electrons & (read["id"].values >= 3)
    assert np.isnan(read["x"].values[1, lost]).all()
    read.plasma.plot.phase_space(x="x", v="vx", t=-1, species="species")


# ---------------------------------------------------------------------- ImpactX

DATA = Path(__file__).with_name("data")
H_MINUS = 1.67444380269278e-27


def _h_minus(num: int = 6, **kwargs) -> xr.Dataset:
    rng = np.random.default_rng(5)
    speed = np.sqrt(2.0 * 75e3 * ELEMENTARY_CHARGE / H_MINUS)
    velocity = np.vstack(
        [speed * (1 + rng.normal(0, 1e-3, num)), rng.normal(0, 1e4, (2, num))]
    )
    position = np.vstack([rng.normal(0, 1e-4, num), rng.normal(0, 2e-3, (2, num))])
    kwargs.setdefault("state", "-")
    return beam_markers(
        position, velocity, 1e18, mass=H_MINUS, relativistic=True, **kwargs
    )


def test_impactx_round_trip(tmp_path) -> None:
    placed = Placement((1.0, 2.0, 0.0), (0.0, 1.0, 0.0))
    markers = _h_minus(placement=placed, source="test")
    path = beam_markers_to_impactx(markers, tmp_path / "beam.h5", duration=2.84e-9)
    read = beam_markers_from_impactx(path)
    xr.testing.assert_allclose(markers, read, rtol=1e-12, atol=1e-15)
    assert read.attrs == markers.attrs
    with h5py.File(path, "r") as h5:
        beam = h5["/data/0/particles/beam"]
        bg = beam.attrs["beta_gamma_ref"]
        assert beam.attrs["mass_ref"] == H_MINUS
        assert beam.attrs["charge_ref"] == -ELEMENTARY_CHARGE
        # the reference: the mean kinetic energy of the markers, about 75 keV
        energy = (beam.attrs["gamma_ref"] - 1) * H_MINUS * C**2 / ELEMENTARY_CHARGE
        assert energy == pytest.approx(75e3, rel=1e-2)
        assert beam.attrs["gyromagnetic_anomaly_ref"] == 0.0
        assert sorted(beam) == [
            "id", "momentum", "position", "positionOffset", "qm", "spin", "weighting",
        ]  # fmt: skip
        # ImpactX's x is the beamline's y, normalised to the reference momentum
        local = placed.vectors_to_beamline(markers["velocity"].values)
        gamma = 1 / np.sqrt(1 - (local**2).sum(0) / C**2)
        np.testing.assert_allclose(
            beam["momentum/x"][()], gamma * local[1] / (C * bg), rtol=1e-12
        )
        np.testing.assert_allclose(beam["weighting"][()], 1e18 * 2.84e-9)
        np.testing.assert_allclose(beam["qm"][()], -ELEMENTARY_CHARGE / H_MINUS)


def test_impactx_takes_one_charge_state(tmp_path) -> None:
    markers = _h_minus(6, state=["-", "0", "-", "0", "-", "-"])
    with pytest.raises(ValueError, match="reference_state"):
        beam_markers_to_impactx(markers, tmp_path / "both.h5")
    with pytest.raises(ValueError, match="no markers of the state"):
        beam_markers_to_impactx(markers, tmp_path / "plus.h5", reference_state="+")
    path = beam_markers_to_impactx(markers, tmp_path / "zero.h5", reference_state="0")
    read = beam_markers_from_impactx(path)
    neutral = markers.isel(marker=(markers["state"] == "0").values)
    np.testing.assert_allclose(read["velocity"], neutral["velocity"], rtol=1e-12)
    assert list(read["state"].values) == ["0", "0"]
    assert read.attrs["states"] == ["-", "0", "+"]


def test_impactx_reference_energy_arrival_time_and_errors(tmp_path) -> None:
    markers = _h_minus()
    energy = 80e3 * ELEMENTARY_CHARGE
    path = beam_markers_to_impactx(
        markers, tmp_path / "beam.h5", kinetic_energy=energy, arrival_time=1e-9
    )
    with h5py.File(path, "r") as h5:
        beam = h5["/data/0/particles/beam"]
        gm1 = beam.attrs["gamma_ref"] - 1
        assert gm1 * H_MINUS * C**2 == pytest.approx(energy, rel=1e-12)
        assert np.all(beam["momentum/t"][()] > 0)  # slower than the reference
        plane = beam.attrs["s_ref"]
        x = markers["position"].values[0]
        vx = markers["velocity"].values[0]
        np.testing.assert_allclose(
            beam["position/t"][()], C * ((plane - x) / vx + 1e-9), rtol=1e-12
        )
    # a later arrival puts a marker behind where it was
    read = beam_markers_from_impactx(path)
    np.testing.assert_allclose(
        read["position"], markers["position"] - markers["velocity"] * 1e-9, rtol=1e-9
    )
    backwards = _h_minus()
    backwards["velocity"][0, 0] *= -1
    backwards["power"] = markers["power"]
    with pytest.raises(ValueError, match=r"\+x"):
        beam_markers_to_impactx(backwards, tmp_path / "back.h5")
    with pytest.raises(ValueError, match="duration"):
        beam_markers_to_impactx(markers, tmp_path / "zero.h5", duration=0.0)
    plain = beam_markers_to_openpmd(markers, tmp_path / "plain.h5")
    with pytest.raises(FormatError, match="no ImpactX beam"):
        beam_markers_from_impactx(plain)


def test_an_impactx_beam_monitor() -> None:
    """ImpactX 26.11's monitor before and after a 0.3 m exact drift (data/make_impactx_monitor.py)."""
    import runpy

    maker = runpy.run_path(str(DATA / "make_impactx_monitor.py"), run_name="test")
    markers = maker["markers"]()
    path = DATA / "impactx_monitor.h5"
    with pytest.raises(FormatError, match="duration"):
        beam_markers_from_impactx(path)
    start = beam_markers_from_impactx(path, iteration=1, duration=maker["DURATION"])
    # ImpactX writes its ids packed with the CPU number; the markers keep their order
    np.testing.assert_allclose(
        start["position"], markers["position"], rtol=1e-12, atol=1e-15
    )
    np.testing.assert_allclose(start["velocity"], markers["velocity"], rtol=1e-12)
    np.testing.assert_allclose(start["weight"], markers["weight"], rtol=1e-12)
    assert list(start["state"].values) == ["-"] * 8
    end = beam_markers_from_impactx(path, duration=maker["DURATION"])
    np.testing.assert_allclose(end["velocity"], markers["velocity"], rtol=1e-12)
    # an exact drift: every marker 0.3 m further along its straight line, at the time
    # the reference particle takes for it
    position, velocity = markers["position"].values, markers["velocity"].values
    with h5py.File(path, "r") as h5:
        beta = h5["/data/3/particles/beam"].attrs["beta_ref"]
    expected = position + velocity * 0.3 / (beta * C)
    np.testing.assert_allclose(end["position"], expected, atol=1e-11)
    np.testing.assert_allclose(start["position"], position, atol=1e-15)
