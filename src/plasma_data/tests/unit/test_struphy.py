"""Struphy conventions in the mapped-grid layout and the Struphy adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import (
    FormatError,
    from_struphy,
    is_struphy,
    to_struphy,
    validate_mapped_grid,
    write_mapped_grid,
)
from plasma_data.mapped_grid import MAPPED_LOGICAL, mapped_grid, mapped_marker_samples


def _grid(
    size: int = 3,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    eta = np.linspace(0.0, 1.0, size)
    x, y, z = np.meshgrid(eta, eta, eta, indexing="ij")
    return eta, (x, y, z)


def _coords(size: int = 3) -> tuple[np.ndarray, dict]:
    eta, (x, y, z) = _grid(size)
    return eta, {
        "eta1": eta,
        "eta2": eta,
        "eta3": eta,
        "X": (("eta1", "eta2", "eta3"), x),
        "Y": (("eta1", "eta2", "eta3"), y),
        "Z": (("eta1", "eta2", "eta3"), z),
    }


def _field(
    name: str = "phi", *, vector: bool = False, time: bool = False
) -> xr.DataArray:
    _, coords = _coords()
    dims: tuple[str, ...] = ("eta1", "eta2", "eta3")
    data = np.ones((3, 3, 3))
    if time:
        coords["t"] = np.array([0.0, 0.1])
        dims = ("t", *dims)
        data = np.stack([data, 2 * data])
    if vector:
        coords["component"] = np.arange(3)
        if time:
            dims = ("t", "component", "eta1", "eta2", "eta3")
            data = np.stack([data, -data, 0.5 * data], axis=1)
        else:
            dims = ("component", "eta1", "eta2", "eta3")
            data = np.stack([data, -data, 0.5 * data], axis=0)
    return xr.DataArray(
        data,
        dims=dims,
        coords=coords,
        name=name,
        attrs={"label": rf"${name}$", "units": "V"},
    )


def _orbits(time: bool = True, *, ids: bool = True) -> xr.Dataset:
    marker = np.arange(3)
    coords: dict = {"marker": marker}
    shape = (3,)
    dims = ("marker",)
    if time:
        coords["t"] = np.array([0.0, 1.0])
        shape = (2, 3)
        dims = ("t", "marker")
    data = {
        "x": np.ones(shape),
        "y": np.zeros(shape),
        "z": np.full(shape, 0.5),
        "v1": np.full(shape, 2.0),
        "v2": np.zeros(shape),
        "v3": np.full(shape, -1.0),
        "weight": np.array([1.0, 2.0, 3.0])
        if not time
        else np.tile([1.0, 2.0, 3.0], (2, 1)),
    }
    if ids:
        data["id"] = np.tile(marker, (2, 1)) if time else marker
    return xr.Dataset(
        {name: (dims, values) for name, values in data.items()},
        coords=coords,
        attrs={"product": "orbits", "label": "marker orbits"},
    )


class _Output:
    """A minimal Output-like source with keys() and evaluate(name)."""

    def __init__(self, products: dict[str, xr.DataArray | xr.Dataset]) -> None:
        self._products = products

    def keys(self) -> tuple[str, ...]:
        return tuple(self._products)

    def evaluate(self, name: str) -> xr.DataArray | xr.Dataset:
        return self._products[name]


def test_field_round_trip_keeps_struphy_conventions() -> None:
    E = _field("e_field", vector=True, time=True)
    ds = from_struphy(E, nfp=2)
    assert validate_mapped_grid(ds) == []
    assert ds["e_field"].dims == ("t", "component", "eta1", "eta2", "eta3")
    assert tuple(ds["eta1"].dims) == ("eta1",)
    assert ds["eta1"].attrs["units"] == "1"
    assert ds["component"].values.tolist() == [0, 1, 2]
    assert ds["e_field"].attrs["units"] == "V"
    assert ds["e_field"].attrs["long_name"] == "$e_field$"
    assert ds["X"].dims == ("eta1", "eta2", "eta3")
    assert int(ds.attrs["nfp"]) == 2
    back = to_struphy(ds)
    assert back["e_field"].dims == ("t", "component", "eta1", "eta2", "eta3")
    assert back["component"].values.tolist() == [0, 1, 2]
    assert "Conventions" not in back.attrs
    np.testing.assert_allclose(back["e_field"].values, E.values)


def test_from_struphy_accepts_dataarrays_without_time_or_position() -> None:
    eta, coords = _coords()
    phi = xr.DataArray(
        np.ones((3, 3, 3)),
        dims=("eta1", "eta2", "eta3"),
        coords={"eta1": eta, "eta2": eta, "eta3": eta},
        name="phi",
        attrs={"label": r"$\phi$", "units": "V"},
    )
    _, (x, y, z) = _grid()
    ds = from_struphy(phi, position=(x, y, z))
    assert validate_mapped_grid(ds) == []
    assert ds["phi"].dims == ("eta1", "eta2", "eta3")


def test_from_struphy_dataset_scalars_and_output_like() -> None:
    dataset = xr.Dataset(
        {
            "phi": _field("phi"),
            "energy": (("t",), np.array([1.0, 2.0]), {"units": "J"}),
        },
        coords={"t": np.array([0.0, 1.0])},
    )
    ds = from_struphy(dataset)
    assert validate_mapped_grid(ds) == []
    assert ds["phi"].dims == ("eta1", "eta2", "eta3")
    assert ds["energy"].dims == ("t",)

    output = _Output(
        {
            "fields/phi": _field("phi"),
            "fields/mod_B": _field("mod_B").assign_attrs(units="T"),
        }
    )
    converted = from_struphy(output)
    assert validate_mapped_grid(converted) == []
    assert set(converted.data_vars) == {"phi", "mod_B"}

    mapping = {"potential": _field("phi")}
    renamed = from_struphy(mapping)
    assert set(renamed.data_vars) == {"potential"}


def test_from_struphy_orbits_and_back() -> None:
    orbit = _orbits()
    ds = from_struphy(orbit, species="ions")
    assert validate_mapped_grid(ds) == []
    assert ds.sizes["species"] == 1
    assert ds["species"].values.tolist() == ["ions"]
    assert ds["sample_x"].dims == ("t", "species", "sample")
    np.testing.assert_allclose(ds["sample_vx"].values, 2.0)
    np.testing.assert_allclose(ds["sample_vz"].values, -1.0)
    assert ds["sample_id"].values.dtype.kind == "i"

    back = to_struphy(ds)
    assert back.attrs["product"] == "orbits"
    assert set(back.data_vars) == {"x", "y", "z", "v1", "v2", "v3", "weight", "id"}
    assert back["x"].dims == ("t", "marker")
    np.testing.assert_allclose(back["v1"].values, orbit["v1"].values)
    np.testing.assert_allclose(back["weight"].values, orbit["weight"].values)


def test_orbits_without_time_ids_or_velocities() -> None:
    no_time = _orbits(time=False, ids=False)
    ds = from_struphy(no_time)
    assert validate_mapped_grid(ds) == []
    assert ds["sample_x"].dims == ("sample",)
    cold = no_time.drop_vars(["v1", "v2", "v3"])
    cold_ds = from_struphy(cold)
    assert validate_mapped_grid(cold_ds) == []
    assert "sample_vx" not in cold_ds
    back = to_struphy(cold_ds)
    assert set(back.data_vars) == {"x", "y", "z", "weight"}
    assert back["x"].dims == ("marker",)


def test_to_struphy_rescales_flux_coordinates_and_components() -> None:
    rho = np.linspace(0.0, 1.0, 3)
    theta = np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
    zeta = np.linspace(0.0, np.pi, 2, endpoint=False)
    r, th, z = np.meshgrid(rho, theta, zeta, indexing="ij")
    ds = mapped_grid(
        {
            "B": (
                ("component", "rho", "theta", "zeta"),
                np.ones((3, 3, 4, 2)),
                {"units": "T"},
            )
        },
        rho=rho,
        theta=theta,
        zeta=zeta,
        position=(r * np.cos(th), r * np.sin(th), z),
        nfp=2,
        attrs=plasma_data.provenance("plasma-data"),
    )
    out = to_struphy(ds)
    assert out["B"].dims == ("component", "eta1", "eta2", "eta3")
    assert out["component"].values.tolist() == [0, 1, 2]
    np.testing.assert_allclose(out["eta1"].values, rho)
    np.testing.assert_allclose(out["eta2"].values, theta / (2 * np.pi))
    np.testing.assert_allclose(out["eta3"].values, zeta / np.pi)
    assert out["eta2"].attrs["units"] == "1"


def test_is_struphy() -> None:
    assert is_struphy(_field())
    assert is_struphy(_orbits())
    assert not is_struphy(from_struphy(_field()))
    assert not is_struphy(xr.DataArray([1.0], dims=("x",)))
    assert not is_struphy("not an xarray object")


def test_write_mapped_grid_round_trip(tmp_path: Path) -> None:
    ds = from_struphy(_field(vector=True))
    path = write_mapped_grid(ds, tmp_path / "struphy.nc")
    back = plasma_data.read_mapped_grid(path)
    assert validate_mapped_grid(back) == []
    np.testing.assert_allclose(back["phi"].values, ds["phi"].values)
    assert back["component"].values.tolist() == [0, 1, 2]


def test_adapter_reports_missing_conventions() -> None:
    eta, coords = _coords()
    no_units = xr.DataArray(
        np.ones((3, 3, 3)), dims=MAPPED_LOGICAL, coords=coords, name="phi"
    )
    converted = from_struphy(no_units)
    assert validate_mapped_grid(converted) == []
    assert converted["phi"].attrs["units"] == "1"
    no_position = xr.DataArray(
        np.ones((3, 3, 3)),
        dims=MAPPED_LOGICAL,
        coords={"eta1": eta, "eta2": eta, "eta3": eta},
        name="phi",
        attrs={"units": "V"},
    )
    with pytest.raises(ValueError, match="mapped coordinates"):
        from_struphy(no_position)
    with pytest.raises(ValueError, match="positions"):
        from_struphy(xr.Dataset({"x": ("marker", [1.0])}, attrs={"product": "orbits"}))
    with pytest.raises(ValueError, match="weight"):
        from_struphy(
            xr.Dataset(
                {
                    "x": ("marker", [1.0]),
                    "y": ("marker", [1.0]),
                    "z": ("marker", [1.0]),
                },
                attrs={"product": "orbits"},
            )
        )
    bad_component = _field(vector=True).assign_coords(component=["a", "b", "c"])
    with pytest.raises(FormatError):
        from_struphy(bad_component)


def test_mapped_grid_accepts_logical_conventions_directly() -> None:
    eta = np.linspace(0.0, 1.0, 3)
    x, y, z = np.meshgrid(eta, eta, eta, indexing="ij")
    samples = mapped_marker_samples(
        [1],
        [[0.1], [0.2], [0.3]],
        [[1.0], [0.0], [0.0]],
        [1.0],
        coordinates=("eta1", "eta2", "eta3"),
    )
    ds = mapped_grid(
        {
            "B": (
                ("component", "eta1", "eta2", "eta3"),
                np.ones((3, 3, 3, 3)),
                {"units": "T"},
            ),
        },
        eta1=eta,
        eta2=eta,
        eta3=eta,
        position=(x, y, z),
        component=(0, 1, 2),
        samples=samples,
        attrs={"Conventions": plasma_data.MAPPED_GRID_FORMAT},
    )
    assert validate_mapped_grid(ds, require_provenance=False) == []
    assert ds["component"].values.tolist() == [0, 1, 2]
    assert ds.sizes["eta1"] == 3
    assert ds["X"].dims == ("eta1", "eta2", "eta3")
    bad_range = ds.assign_coords(eta1=("eta1", [0.0, 0.5, 2.0]))
    assert any(
        "outside [0, 1]" in p
        for p in validate_mapped_grid(bad_range, require_provenance=False)
    )
    mixed = mapped_grid(
        {"f": (("rho",), eta, {"units": "1"})},
        rho=eta,
        position=(eta, eta, eta),
        attrs={"Conventions": plasma_data.MAPPED_GRID_FORMAT},
    )
    mixed["g"] = (("eta1",), eta, {"units": "1"})
    assert any(
        "not both" in p for p in validate_mapped_grid(mixed, require_provenance=False)
    )
    with pytest.raises(ValueError, match="not both"):
        mapped_grid(
            {"f": (("rho",), eta, {"units": "1"})},
            rho=eta,
            eta1=eta,
            position=(eta, eta, eta),
        )
