"""Units when a run is read: times and places with a unit in, results in other units out."""

from __future__ import annotations

import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest
import xarray as xr

from plasma_data import RunOutput
from plasma_data.units import convert, has_unit, select_records

TIMES = np.array([0.0, 1e-8, 2e-8, 3e-8])
X = np.linspace(0.0, 0.01, 5)
ENERGY = np.array([1.0, 2.0, 3.0])


class Run(RunOutput):
    """Four records of a potential, a density per species and an energy distribution."""

    def keys(self) -> tuple[str, ...]:
        return ("density", "distribution", "potential", "steady")

    def _read(self, name: str) -> xr.DataArray:
        t, x = ("t", TIMES, {"units": "s"}), ("x", X, {"units": "m"})
        arrays = {
            "potential": xr.DataArray(
                1e9 * TIMES[:, None] + 1e3 * X, {"t": t, "x": x}, ("t", "x")
            ).assign_attrs(units="V", compression_error=0.5),
            "density": xr.DataArray(
                np.ones((4, 2, 5)),
                {"t": t, "species": ["e-", "H+"], "x": x},
                ("t", "species", "x"),
            ).assign_attrs(units="m^-3"),
            "distribution": xr.DataArray(
                ENERGY**2, {"energy": ("energy", ENERGY, {"units": "eV"})}, ("energy",)
            ).assign_attrs(units="1"),
            # coordinates without units: metres, as the format says
            "steady": xr.DataArray(X, {"x": X}, ("x",)),
        }
        return arrays[name].rename(name)


@pytest.fixture
def out() -> Run:
    return Run()


@pytest.mark.parametrize("t", ["19 ns", 19 * u.ns, "0.019 us", 1.9e-8])
def test_a_time_with_a_unit_is_the_nearest_record(out: Run, t: object) -> None:
    found = out.evaluate("potential", t=t)
    assert found.dims == ("x",)
    assert float(found.t) == 2e-8


def test_several_times_and_a_window(out: Run) -> None:
    for t in (["1 ns", "29 ns"], [1, 29] * u.ns, [1 * u.ns, 29 * u.ns]):
        assert list(out.evaluate("potential", t=t).t) == [0.0, 3e-8]
    window = out.evaluate("potential", t=slice("10 ns", "20 ns"))
    assert list(window.t) == [1e-8, 2e-8]
    assert out.evaluate("potential", t=slice("15 ns", None)).sizes["t"] == 2
    assert out.evaluate("potential", t=slice(None, "1 ns")).sizes["t"] == 1


def test_an_index_stays_an_index() -> None:
    for t in (None, 2, -1, 1.9e-8, slice(1, None), [0, 2]):
        assert select_records(t, TIMES) is t


def test_places_are_interpolated(out: Run) -> None:
    for x in ("0.3 cm", 3 * u.mm, 0.003):
        assert float(out.evaluate("potential", t=0, x=x)) == pytest.approx(3.0)
    several = out.evaluate("potential", t=0, x=["1 mm", "0.3 cm"])
    np.testing.assert_allclose(several, [1.0, 3.0])
    part = out.evaluate("potential", t=0, x=slice("2 mm", "6 mm"))
    np.testing.assert_allclose(part.x, [0.0025, 0.005])
    assert float(out.evaluate("steady", x="5 mm")) == pytest.approx(0.005)


def test_a_coordinate_keeps_its_own_unit(out: Run) -> None:
    assert float(out.evaluate("distribution", energy="0.002 keV")) == pytest.approx(4.0)
    joule = 2 * u.eV.to(u.J) * u.J
    assert float(out.evaluate("distribution", energy=joule)) == pytest.approx(4.0)


def test_labels_are_no_quantities(out: Run) -> None:
    assert out.evaluate("density", t="20 ns", species="H+").dims == ("x",)


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ({"t": "5"}, "t needs a unit, such as '5.0 s'"),
        ({"t": "1 cm"}, "t is in cm, which is no s"),
        ({"t": "soon"}, "cannot read 'soon'"),
        ({"t": ["1 ns", 3]}, "give every value its unit"),
        ({"t": slice("1 ns", "9 ns", 2)}, "no step"),
        ({"x": "0.5"}, "x needs a unit, such as '0.5 m'"),
        ({"x": "1 ns"}, "x is in ns, which is no m"),
    ],
)
def test_wrong_units_are_refused(out: Run, selection: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        out.evaluate("potential", **selection)


def test_a_run_without_records() -> None:
    with pytest.raises(ValueError, match="nothing is recorded"):
        select_records("1 ns", [])


def test_result_in_other_units(out: Run) -> None:
    phi = out.evaluate("potential", t=-1)
    new = phi.unit.to("mV", x="cm", t="ns")
    np.testing.assert_allclose(new, 1e3 * phi)
    np.testing.assert_allclose(new.x, 100 * X)
    assert float(new.t) == pytest.approx(30.0)
    assert [new.units, new.x.units, new.t.units] == ["mV", "cm", "ns"]
    assert new.name == "potential"
    # the error of a stored product is in its units
    assert new.attrs["compression_error"] == pytest.approx(500.0)
    # the index follows the coordinate, and the original is as it was
    assert float(new.sel(x=0.5)) == pytest.approx(float(phi.sel(x=0.005)) * 1e3)
    assert (phi.units, phi.x.units) == ("V", "m")
    np.testing.assert_array_equal(phi.x, X)
    assert phi.unit.to(x=u.cm).x.units == "cm"


def test_temperatures_convert_between_kelvin_and_electronvolts() -> None:
    temperature = xr.DataArray([1.0], dims="x", attrs={"units": "eV"})
    assert float(temperature.unit.to("K")[0]) == pytest.approx(11604.5, rel=1e-5)


def test_quantity(out: Run) -> None:
    quantity = out.evaluate("potential", t=-1).unit.quantity
    assert quantity.unit == u.V
    assert quantity[0].to_value(u.mV) == pytest.approx(3e4)


def test_dataset_in_other_units() -> None:
    markers = xr.Dataset(
        {
            "x": ("marker", [0.01], {"units": "m"}),
            "vx": ("marker", [2e3], {"units": "m/s"}),
        },
        coords={"marker": [0], "t": ((), 1e-9, {"units": "s"})},
    )
    new = markers.unit.to(x="cm", vx="km/s", t="ns")
    assert (float(new.x[0]), float(new.vx[0])) == pytest.approx((1.0, 2.0))
    assert float(new.t) == pytest.approx(1.0)
    assert new.vx.units == "km/s"
    with pytest.raises(ValueError, match=r"no variable \['y'\]"):
        markers.unit.to(y="cm")


def test_bounds_of_a_region_follow_their_coordinate() -> None:
    binned = xr.DataArray(
        [1.0, 2.0], {"x": ("x", [0.1, 0.2], {"units": "m"})}, ("x",)
    ).assign_attrs(units="1", region_x=np.array([0.0, 0.3]))
    np.testing.assert_allclose(binned.unit.to(x="cm").attrs["region_x"], [0.0, 30.0])
    np.testing.assert_allclose(binned.attrs["region_x"], [0.0, 0.3])


@pytest.mark.parametrize(
    ("array", "unit", "message"),
    [
        (xr.DataArray([1.0]), "cm", "has no units"),
        (xr.DataArray([1.0], attrs={"units": "1"}), "cm", "is in 1, which is no cm"),
        (xr.DataArray([1.0], attrs={"units": "m"}), "s", "is in m, which is no s"),
        (xr.DataArray([1.0], attrs={"units": "1/omega_pe"}), "s", "cannot convert"),
        (xr.DataArray([1.0], attrs={"units": "m"}), "furlongs", "cannot convert"),
    ],
)
def test_impossible_conversions(array: xr.DataArray, unit: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        array.unit.to(unit)


def test_bins_of_velocity_without_units_are_in_metres_per_second() -> None:
    binned = xr.DataArray([1.0, 2.0], {"vx": [1e3, 2e3]}, ("vx",))
    assert list(binned.unit.to(vx="km/s").vx) == pytest.approx([1.0, 2.0])


def test_unknown_coordinate(out: Run) -> None:
    with pytest.raises(ValueError, match=r"no coordinate \['y'\]"):
        out.evaluate("potential").unit.to(y="cm")


@pytest.mark.parametrize(
    ("unit", "same"),
    [
        ("m^-3", u.m**-3),
        ("1/m^3", u.m**-3),
        ("1/(m^2 s)", u.m**-2 / u.s),
        ("m^-2 s^-1", u.m**-2 / u.s),
        ("m^(-1) s^-2", u.m**-1 * u.s**-2),
        ("kg/(m s)", u.kg / u.m / u.s),
        ("1/(m^2 s eV deg)", u.m**-2 / u.s / u.eV / u.deg),
        ("V s/m", u.V * u.s / u.m),
        ("T m", u.T * u.m),
        ("µA", u.uA),
        ("1", u.dimensionless_unscaled),
    ],
)
def test_the_spellings_of_the_codes(unit: str, same: u.UnitBase) -> None:
    array = xr.DataArray([2.0], attrs={"units": unit})
    assert array.unit.quantity[0] == 2.0 * same


def test_has_unit() -> None:
    assert has_unit("1 m") and has_unit(1 * u.m) and has_unit([1 * u.m])
    assert not (has_unit(1.0) or has_unit([1, 2]) or has_unit(np.ones(2)))
    np.testing.assert_allclose(convert([1, 2] * u.cm, "m"), [0.01, 0.02])


def _fresh(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_accessor_is_there_after_reading_and_plain_reading_loads_no_astropy() -> (
    None
):
    _fresh(
        "import sys, plasma_data, xarray as xr\n"
        "class Run(plasma_data.RunOutput):\n"
        "    def keys(self): return ('a',)\n"
        "    def _read(self, name):\n"
        "        return xr.DataArray([1.0, 2.0], {'t': [0.0, 1.0]}, ('t',), name='a')"
        ".assign_attrs(units='m')\n"
        "assert float(Run().evaluate('a', t=-1)) == 2.0\n"
        "assert 'astropy' not in sys.modules and 'plasma_params' not in sys.modules\n"
        "assert float(Run().evaluate('a', t=-1).unit.to('cm')) == 200.0\n"
        "assert float(Run().scalars.a.unit.to('cm')[0]) == 100.0\n"
    )


def test_units_without_plasma_params_name_the_extra() -> None:
    _fresh(
        "import sys\n"
        "sys.modules['plasma_params'] = None\n"
        "from plasma_data.units import convert, select_records\n"
        "assert select_records(-1, [0.0]) == -1\n"
        "try:\n"
        "    convert('1 m', 'm')\n"
        "except ImportError as error:\n"
        "    assert 'plasma-data[units]' in str(error)\n"
        "else:\n"
        "    raise AssertionError\n"
    )
