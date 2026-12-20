"""PolarFEEC's evaluation Datasets read into the mapped-grid layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import MAPPED_GRID_FORMAT, FormatError, provenance
from plasma_data.mapped_grid import (
    mapped_grid,
    read_mapped_grid,
    validate_mapped_grid,
    write_mapped_grid,
)
from plasma_data.polarfeec import from_polarfeec, is_polarfeec

NFP = 3


def polarfeec_dataset(
    *,
    quantities=("B", "mod_B", "iota", "p", "Phi", "chi"),
    nrho=5,
    ntheta=8,
    nzeta=4,
    nfp: int | None = NFP,
):
    """A Dataset laid out as PolarFEEC's legacy ``Equilibrium.evaluate``.

    The old PolarFEEC wrapper builds the Dataset by hand: no ``Conventions`` or
    provenance, no units on the coordinates, and none on ``iota`` or ``p`` (all other
    quantities have their units), with ``nfp`` on the Dataset and every variable.
    """
    quantities = [quantities] if isinstance(quantities, str) else list(quantities)
    rho = np.linspace(0.0, 1.0, nrho)
    theta = np.linspace(0.0, 2 * np.pi, ntheta, endpoint=False)
    if nfp is None:
        nfp_value = 1
    else:
        nfp_value = nfp
    zeta = np.linspace(0.0, 2 * np.pi / nfp_value, nzeta, endpoint=False)
    r, th, z = np.meshgrid(rho, theta, zeta, indexing="ij")
    radius = 5.3582 + 0.43 * r * np.cos(th)
    position = np.stack(
        [
            radius * np.cos(z),
            radius * np.sin(z),
            0.43 * r * np.sin(th) / 1.5,
        ]
    )
    shape = (nrho, ntheta, nzeta)
    dims = ("rho", "theta", "zeta")
    coords: dict[str, object] = {
        "rho": (
            "rho",
            rho,
            {"label": r"$\rho$", "long_name": "normalized toroidal flux radius"},
        ),
        "theta": (
            "theta",
            theta,
            {
                "label": r"$\theta$",
                "long_name": "poloidal angle",
                "period": 2 * np.pi,
            },
        ),
        "zeta": (
            "zeta",
            zeta,
            {
                "label": r"$\zeta$",
                "long_name": "toroidal angle",
                "period": 2 * np.pi / nfp_value,
            },
        ),
        **{
            axis: (dims, position[i], {"label": f"${axis}$", "units": "m"})
            for i, axis in enumerate("XYZ")
        },
        "component": ("component", ["x", "y", "z"]),
    }
    metadata = {
        "B": {"label": r"$\mathbf{B}$", "units": "T", "long_name": "magnetic field"},
        "mod_B": {
            "label": r"$|B|$",
            "units": "T",
            "long_name": "magnetic field strength",
        },
        "iota": {"label": r"$\iota$", "long_name": "rotational transform"},
        "p": {"label": r"$p$", "long_name": "pressure"},
        "Phi": {
            "label": r"$\Phi$",
            "long_name": "toroidal flux / 2 pi",
            "units": "Wb",
        },
        "chi": {
            "label": r"$\chi$",
            "long_name": "poloidal flux / 2 pi",
            "units": "Wb",
        },
    }
    attrs = {} if nfp is None else {"nfp": nfp}
    per_variable = {} if nfp is None else {"nfp": nfp}
    field = np.stack(
        [
            np.ones(shape),
            0.2 + 0.1 * r,
            -0.3 + 0.2 * np.sin(th) + 0 * z,
        ]
    )
    profiles = {
        "iota": 0.42 + 0.2 * rho**2,
        "p": 1.0e4 * (1.0 - rho**2) ** 2,
        "Phi": np.pi * 0.5 * rho**2,
        "chi": np.pi * 0.1 * rho**2,
    }
    data: dict[str, object] = {}
    if "B" in quantities or "mod_B" in quantities:
        if "B" in quantities:
            data["B"] = (
                ("component", *dims),
                field,
                {**metadata["B"], **per_variable},
            )
        if "mod_B" in quantities:
            data["mod_B"] = (
                dims,
                np.linalg.norm(field, axis=0),
                {**metadata["mod_B"], **per_variable},
            )
    for name in quantities:
        if name in profiles:
            data[name] = (
                ("rho",),
                profiles[name],
                {**metadata[name], **per_variable},
            )
    if "B" not in quantities:
        coords.pop("component")
    ds = xr.Dataset(
        {
            name: (dims_, values, {**attrs_, **per_variable})
            for name, (dims_, values, attrs_) in data.items()
        },
        coords=coords,
        attrs=attrs,
    )
    return ds


def test_from_polarfeec_fills_the_layout_and_validates() -> None:
    raw = polarfeec_dataset()
    before = {name: dict(var.attrs) for name, var in raw.variables.items()}
    assert is_polarfeec(raw)
    assert is_polarfeec(raw.mod_B)
    ds = from_polarfeec(raw)
    assert isinstance(ds, xr.Dataset)
    assert {name: dict(var.attrs) for name, var in raw.variables.items()} == before
    assert ds.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert ds.attrs["nfp"] == NFP
    assert ds.attrs["code"] == "polarfeec"
    assert validate_mapped_grid(ds) == []
    assert ds["rho"].attrs["units"] == "1"
    assert ds["theta"].attrs["units"] == "rad"
    assert ds["theta"].attrs["period"] == pytest.approx(2 * np.pi)
    assert ds["zeta"].attrs["units"] == "rad"
    assert ds["zeta"].attrs["period"] == pytest.approx(2 * np.pi / NFP)
    assert ds["X"].attrs["units"] == "m"
    assert ds["Y"].attrs["long_name"] == "Y"
    assert ds.B.dims == ("component", "rho", "theta", "zeta")
    assert ds.mod_B.dims == ("rho", "theta", "zeta")
    assert ds.iota.dims == ("rho",)
    assert ds.iota.attrs["units"] == "1"
    assert ds.p.attrs["units"] == "Pa"
    assert ds.B.attrs["units"] == "T"
    assert ds.B.attrs["nfp"] == NFP
    assert ds["component"].values.tolist() == ["x", "y", "z"]
    np.testing.assert_allclose(ds.B.values, raw.B.values)
    np.testing.assert_allclose(ds.p.values, raw.p.values)
    np.testing.assert_allclose(ds.X.values, raw.X.values)
    assert plasma_data.from_polarfeec is from_polarfeec
    assert plasma_data.is_polarfeec is is_polarfeec


def test_single_quantity_and_profile_only_datasets() -> None:
    only = from_polarfeec(polarfeec_dataset(quantities="mod_B"))
    assert validate_mapped_grid(only) == []
    assert set(only.data_vars) == {"mod_B"}
    assert "component" not in only.coords
    assert only.mod_B.dims == ("rho", "theta", "zeta")

    profiles = from_polarfeec(polarfeec_dataset(quantities=("iota", "p")))
    assert validate_mapped_grid(profiles) == []
    assert set(profiles.data_vars) == {"iota", "p"}
    assert profiles.iota.dims == ("rho",)
    assert profiles.p.dims == ("rho",)


def test_already_mapped_grid_data_is_returned_unchanged() -> None:
    raw = polarfeec_dataset()
    converted = from_polarfeec(raw)
    again = from_polarfeec(converted)
    assert again.identical(converted)
    assert is_polarfeec(converted)
    plasma = mapped_grid(
        {
            "mod_B": (
                ("rho",),
                np.ones(3),
                {"units": "T"},
            )
        },
        rho=[0.0, 0.5, 1.0],
        position=([0.0, 0.5, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        attrs=provenance("plasma-data"),
    )
    assert not is_polarfeec(plasma)
    copy = from_polarfeec(plasma)
    assert copy is not plasma
    assert copy.identical(plasma)


def test_dataarrays_and_custom_attrs_units() -> None:
    raw = polarfeec_dataset()
    array = from_polarfeec(raw.mod_B)
    assert isinstance(array, xr.DataArray)
    assert array.dims == ("rho", "theta", "zeta")
    assert array.attrs["units"] == "T"
    assert array.attrs["nfp"] == NFP
    assert array.theta.attrs["period"] == pytest.approx(2 * np.pi)
    assert array.zeta.attrs["period"] == pytest.approx(2 * np.pi / NFP)
    assert validate_mapped_grid(from_polarfeec(raw)) == []

    custom = from_polarfeec(
        raw,
        nfp=5,
        attrs={**provenance("plasma-data"), "code": "test"},
        units={"p": "eV/m^3", "B": "G"},
    )
    assert custom.attrs["code"] == "test"
    assert custom.p.attrs["units"] == "eV/m^3"
    assert custom.B.attrs["units"] == "G"
    assert custom["zeta"].attrs["period"] == pytest.approx(2 * np.pi / 5)
    assert validate_mapped_grid(custom) == []


def _drop_nfp(ds: xr.Dataset) -> xr.Dataset:
    """Remove the ``nfp`` attribute from the Dataset and every variable."""
    out = ds.copy(deep=True)
    out.attrs = {key: value for key, value in ds.attrs.items() if key != "nfp"}
    for name in out.variables:
        out[name].attrs = {
            key: value for key, value in ds[name].attrs.items() if key != "nfp"
        }
    return out


def test_nfp_from_period_and_netcdf_round_trip(tmp_path: Path) -> None:
    raw = polarfeec_dataset()
    ds = from_polarfeec(raw, nfp=4)
    assert ds.attrs["nfp"] == 4
    assert validate_mapped_grid(ds) == []
    # Without nfp the zeta period says one field period; the explicit argument wins.
    derived = from_polarfeec(_drop_nfp(polarfeec_dataset()))
    assert derived.attrs["nfp"] == NFP
    assert validate_mapped_grid(derived) == []

    path = write_mapped_grid(ds, tmp_path / "polarfeec.nc")
    back = read_mapped_grid(path)
    xr.testing.assert_allclose(back.mod_B, ds.mod_B)
    assert int(back.attrs["nfp"]) == 4
    assert back.attrs["Conventions"] == MAPPED_GRID_FORMAT


def test_errors() -> None:
    with pytest.raises(TypeError, match="xarray.Dataset"):
        from_polarfeec("not data")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="flux-coordinate dimensions"):
        from_polarfeec(xr.Dataset({"f": (("x",), [1.0, 2.0], {"units": "1"})}))
    with pytest.raises(ValueError, match="needs its mapped coordinates"):
        from_polarfeec(polarfeec_dataset().drop_vars("X"))
    with pytest.raises(ValueError, match="needs its mapped coordinates"):
        from_polarfeec(polarfeec_dataset().iota)
    with pytest.raises(ValueError, match="flux-coordinate dimensions"):
        # SegmentNodes.to_dataset() is the beam-segment layout, not a mapped grid.
        from_polarfeec(
            xr.Dataset({"t": ("node", [0.0, 1.0]), "rho": ("node", [0.2, 0.6])})
        )
    bad = polarfeec_dataset()
    wrong = bad.assign_coords(X=bad.X.transpose("theta", "rho", "zeta"))
    with pytest.raises(ValueError, match="mapped coordinate 'X' has dims"):
        from_polarfeec(wrong)
    with pytest.raises(FormatError, match="unknown dimensions"):
        from_polarfeec(polarfeec_dataset().assign(node=("node", [0.0, 1.0])))
    assert not is_polarfeec(xr.Dataset({"f": (("x",), [1.0])}))
    assert not is_polarfeec("not data")  # type: ignore[arg-type]
