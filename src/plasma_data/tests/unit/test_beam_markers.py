"""Beam markers: the layout, the placement of a beamline and netCDF files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from plasma_data import (
    BEAM_MARKERS_FORMAT,
    ENERGY_COMPONENTS,
    FieldMap,
    FormatError,
    Placement,
    beam_markers,
    check_beam_markers,
    kinetic_energy,
    marker_mass,
    read_beam_markers,
    state_mass,
    validate_beam_markers,
    write_beam_markers,
)

DEUTERON = 3.3435837768e-27
PROTON = 1.67262192e-27
ELECTRON = 9.1093837e-31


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


def test_the_builder_follows_the_layout() -> None:
    data = _markers(beamlet=np.arange(7) // 2, source="test")
    assert validate_beam_markers(data) == []
    assert data.attrs["Conventions"] == BEAM_MARKERS_FORMAT
    assert data.attrs["frame"] == "beamline" and data.attrs["source"] == "test"
    assert data["position"].dims == ("component", "marker")
    assert list(data["beamlet"].values) == [0, 0, 1, 1, 2, 2, 3]
    energy = 0.5 * DEUTERON * (data["velocity"].values ** 2).sum(axis=0)
    np.testing.assert_allclose(data["power"], data["weight"] * energy, rtol=1e-14)


def test_the_relativistic_energy_joins_the_classical_one_at_low_speed() -> None:
    slow = np.array([[3.0e3], [0.0], [4.0e3]])
    assert kinetic_energy(2.0, slow, relativistic=True) == pytest.approx(
        kinetic_energy(2.0, slow), rel=1e-9
    )
    fast = np.array([[0.6 * 299792458.0], [0.0], [0.0]])
    # gamma = 1.25: (gamma - 1) m c^2
    assert kinetic_energy(2.0, fast, relativistic=True)[0] == pytest.approx(
        0.25 * 2.0 * 299792458.0**2, rel=1e-12
    )
    data = _markers(relativistic=True)
    assert data.attrs["kinetics"] == "relativistic"
    assert validate_beam_markers(data) == []


def test_a_placement_is_a_rigid_motion_and_inverts() -> None:
    placement = Placement([5.0, -2.0, 0.3], [-3.0, 4.0, 0.0], axis_point=7.0)
    rotation = placement.rotation
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-15)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    # the beam axis goes to the direction, the vertical stays vertical
    np.testing.assert_allclose(rotation[:, 0], [-0.6, 0.8, 0.0])
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(
        placement.points_to_machine([[7.0], [0.0], [0.0]])[:, 0], [5.0, -2.0, 0.3]
    )
    points = np.random.default_rng(1).normal(size=(3, 9))
    np.testing.assert_allclose(
        placement.points_to_beamline(placement.points_to_machine(points)),
        points,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        placement.vectors_to_beamline(placement.vectors_to_machine(points)),
        points,
        atol=1e-14,
    )
    back = Placement.from_attrs(placement.attrs())
    np.testing.assert_allclose(back.rotation, rotation)
    assert back.axis_point == 7.0
    assert back == placement and back != Placement([0, 0, 0], [1, 0, 0])
    assert back != "a placement"


def test_a_placement_checks_its_vectors() -> None:
    with pytest.raises(ValueError, match="up must not be along"):
        Placement([0, 0, 0], [0, 0, 2.0])
    with pytest.raises(ValueError, match="must not vanish"):
        Placement([0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError, match="three components"):
        Placement([0, 0], [1, 0, 0])
    with pytest.raises(FormatError, match="placement_up"):
        Placement.from_attrs({"placement_origin": [0, 0, 0]})


def test_placed_markers_are_in_the_machine_frame_and_keep_their_power() -> None:
    placement = Placement([6.0, 1.0, 0.0], [-1.0, 0.2, 0.05], up=[0.1, 0.0, 1.0])
    local, placed = _markers(), _markers(placement=placement)
    assert placed.attrs["frame"] == "machine"
    assert validate_beam_markers(placed) == []
    np.testing.assert_allclose(placed["power"], local["power"], rtol=1e-12)
    back = Placement.from_attrs(placed.attrs)
    np.testing.assert_allclose(
        back.points_to_beamline(placed["position"].values),
        local["position"].values,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        back.vectors_to_beamline(placed["velocity"].values),
        local["velocity"].values,
        rtol=1e-12,
        atol=1e-6,
    )


def test_a_machine_field_is_sampled_along_the_beamline() -> None:
    placement = Placement([3.0, 0.0, 0.0], [0.0, 1.0, 0.0], axis_point=1.0)

    def vertical_field(points: np.ndarray) -> np.ndarray:
        # B_z falling with the machine's x, plus a field along the beam (machine y)
        return np.stack(
            [0.0 * points[:, 0], 0.2 + 0.0 * points[:, 0], 0.1 * points[:, 0]], axis=1
        )

    field = placement.field_in_beamline(vertical_field)
    points = np.array([[1.0, 0.0, 0.0], [2.0, 0.5, 0.0]])
    # beamline y is machine -x here: the second point sits at machine x = 2.5
    np.testing.assert_allclose(field(points), [[0.2, 0.0, 0.3], [0.2, 0.0, 0.25]])
    field_map = FieldMap.from_function(
        field,
        {"x": np.linspace(0.0, 2.0, 5), "y": np.linspace(-1.0, 1.0, 5)},
        source="test: machine field along the beamline",
    )
    np.testing.assert_allclose(
        field_map.magnetic_field(points), [[0.2, 0.0, 0.3], [0.2, 0.0, 0.25]]
    )


def test_markers_round_trip_through_netcdf(tmp_path: Path) -> None:
    placement = Placement([6.0, 1.0, 0.0], [-1.0, 0.2, 0.0])
    data = _markers(beamlet=np.arange(7), placement=placement, source="test")
    path = write_beam_markers(data, tmp_path / "port.nc")
    back = read_beam_markers(path)
    # netCDF3 as well: scipy's engine has no unicode strings
    nc3 = write_beam_markers(data, tmp_path / "port3.nc", engine="scipy")
    xr.testing.assert_identical(read_beam_markers(nc3, engine="scipy"), back)
    assert validate_beam_markers(back) == []
    for name in ("position", "velocity", "weight", "power", "beamlet"):
        np.testing.assert_array_equal(back[name], data[name])
    assert list(back["state"].values) == list(data["state"].values)
    assert back.attrs["states"] == ["-", "0", "+"]
    np.testing.assert_allclose(
        Placement.from_attrs(back.attrs).rotation, placement.rotation
    )
    # one state name comes back from netCDF as a string, not a list
    single = beam_markers(
        np.zeros((3, 2)), np.ones((3, 2)), 1.0, mass=1.0, states=["0"]
    )
    assert read_beam_markers(write_beam_markers(single, tmp_path / "single.nc")).attrs[
        "states"
    ] == ["0"]


def test_the_validator_names_every_problem(tmp_path: Path) -> None:
    good = _markers(beamlet=np.arange(7))
    with pytest.raises(FormatError, match="Conventions"):
        check_beam_markers(good.assign_attrs(Conventions="other"))
    wrong_mass = good.assign_attrs(mass=[2.0 * 1.66053906660e-27] * 3)
    assert any(
        "power: not weight times" in p for p in validate_beam_markers(wrong_mass)
    )
    cases = {
        "frame": good.assign_attrs(frame="tokamak"),
        "kinetics": good.assign_attrs(kinetics="fast"),
        "attribute mass": good.assign_attrs(mass=-1.0),
        "per state of": good.assign_attrs(mass=[DEUTERON, DEUTERON]),
        "attribute mass is 'heavy'": good.assign_attrs(mass="heavy"),
        "states is missing": xr.Dataset(
            good.data_vars,
            good.coords,
            {k: v for k, v in good.attrs.items() if k != "states"},
        ),
        "are incomplete": good.assign_attrs(frame="machine", placement_axis_point=0.0),
        "carry no placement": good.assign_attrs(placement_axis_point=0.0),
        "component must be": good.assign_coords(component=["a", "b", "c"]),
        "weight: missing": good.drop_vars("weight"),
        "position: dims": good.assign(
            position=good["position"].transpose("marker", "component")
        ),
        "velocity: units": good.assign(
            velocity=good["velocity"].assign_attrs(units="km/s")
        ),
        "are not among the states": good.assign(state=("marker", np.full(7, "2+"))),
        "weight: negative": good.assign(weight=-good["weight"]),
        "power: not finite": good.assign(power=good["power"] * np.nan),
        "beamlet: dtype": good.assign(
            beamlet=good["beamlet"].astype(float).assign_attrs(units="1")
        ),
        "energy_component: ['quarter']": good.assign(
            energy_component=("marker", np.full(7, "quarter"))
        ),
        "rho: negative": good.assign(rho=("marker", np.full(7, -0.1), {"units": "1"})),
        "rho: units": good.assign(rho=("marker", np.full(7, 0.1), {"units": "m"})),
        "pitch: beyond [-1, 1]": good.assign(
            pitch=("marker", np.full(7, 1.5), {"units": "1"})
        ),
        "pitch: not finite": good.assign(
            pitch=("marker", np.full(7, np.nan), {"units": "1"})
        ),
    }
    for message, data in cases.items():
        problems = validate_beam_markers(data)
        assert any(message in problem for problem in problems), (message, problems)
    with pytest.raises(FormatError, match="weight: negative"):
        write_beam_markers(cases["weight: negative"], tmp_path / "bad.nc")


def _positive_ion_beam(**kwargs) -> xr.Dataset:
    """H+, H2+ and H3+ at 60 kV and the atoms they leave, each with its own mass."""
    states = ("H+", "H2+", "H3+", "H0")
    masses = {
        "H+": PROTON,
        "H2+": 2 * PROTON + ELECTRON,
        "H3+": 3 * PROTON + 2 * ELECTRON,
        "H0": PROTON + ELECTRON,
    }
    energy = 60.0e3 * 1.602176634e-19
    state = np.array(["H+", "H2+", "H3+", "H0", "H0", "H0"])
    component = np.array(["full", "half", "third", "full", "half", "third"])
    # the ions carry the full energy; an atom carries the share of its molecule
    share = {"full": 1.0, "half": 0.5, "third": 1.0 / 3.0}
    speed = []
    for s, c in zip(state, component, strict=True):
        particle = energy * (share[c] if s == "H0" else 1.0)
        speed.append(np.sqrt(2.0 * particle / masses[s]))
    velocity = np.vstack([speed, np.zeros((2, 6))])
    return beam_markers(
        np.zeros((3, 6)),
        velocity,
        1.0e18,
        mass=masses,
        state=state,
        states=states,
        energy_component=component,
        **kwargs,
    )


def test_a_positive_ion_beam_keeps_a_mass_per_state(tmp_path: Path) -> None:
    data = _positive_ion_beam()
    assert validate_beam_markers(data) == []
    assert data.attrs["mass"][1] == pytest.approx(2 * PROTON + ELECTRON)
    assert state_mass(data, "H0") == pytest.approx(PROTON + ELECTRON)
    np.testing.assert_allclose(
        marker_mass(data)[:4],
        [PROTON, 2 * PROTON + ELECTRON, 3 * PROTON + 2 * ELECTRON, PROTON + ELECTRON],
    )
    # every ion carries 60 keV; the atoms the full, half and third of it
    power = data["power"].values / (1.0e18 * 60.0e3 * 1.602176634e-19)
    np.testing.assert_allclose(power, [1, 1, 1, 1, 0.5, 1 / 3], rtol=1e-12)
    assert set(data["energy_component"].values) == set(ENERGY_COMPONENTS)
    # one mass for all states would get the power of the molecules wrong
    one_mass = data.assign_attrs(mass=[PROTON] * 4)
    assert any("power: not weight times" in p for p in validate_beam_markers(one_mass))
    for engine in (None, "scipy"):  # the default engine, and netCDF3
        back = read_beam_markers(
            write_beam_markers(data, tmp_path / f"{engine}.nc", engine=engine),
            engine=engine,
        )
        assert back.attrs["mass"] == data.attrs["mass"]
        assert list(back["energy_component"].values) == list(
            data["energy_component"].values
        )
    with pytest.raises(FormatError, match="no state 'D0'"):
        state_mass(data, "D0")


def test_the_builder_checks_the_states_and_masses() -> None:
    with pytest.raises(ValueError, match="no value for the states"):
        beam_markers(np.zeros((3, 1)), np.ones((3, 1)), 1.0, mass={"0": 1.0})
    with pytest.raises(ValueError, match="are not among the states"):
        beam_markers(np.zeros((3, 1)), np.ones((3, 1)), 1.0, mass=1.0, state="2+")


def test_fast_ions_in_a_plasma_carry_rho_and_pitch(tmp_path: Path) -> None:
    births = _markers(
        frame="machine",
        rho=np.linspace(0.0, 0.9, 7),
        pitch=np.linspace(-1.0, 1.0, 7),
        source="test: births of a deposition",
    )
    assert validate_beam_markers(births) == []
    assert births["rho"].attrs["units"] == "1"
    back = read_beam_markers(write_beam_markers(births, tmp_path / "births.nc"))
    xr.testing.assert_identical(back[["rho", "pitch"]], births[["rho", "pitch"]])


def test_the_builder_checks_the_frame() -> None:
    assert "placement_origin" not in _markers(frame="machine").attrs
    with pytest.raises(ValueError, match="frame: 'tokamak'"):
        _markers(frame="tokamak")
    with pytest.raises(ValueError, match="from the beamline frame"):
        _markers(frame="machine", placement=Placement([0, 0, 0], [1, 0, 0]))
