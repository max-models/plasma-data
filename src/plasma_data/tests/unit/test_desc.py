"""DESC's evaluation Datasets read into the mapped-grid layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import MAPPED_GRID_FORMAT, FormatError
from plasma_data.desc import DESC_DIMS, DESC_POLOIDAL, from_desc, is_desc
from plasma_data.mapped_grid import (
    read_mapped_grid,
    validate_mapped_grid,
    write_mapped_grid,
)

R0, A, NFP = 5.0, 0.3, 5


def desc_dataset(nrho=5, ntheta=7, nzeta=4, *, sfl=None):
    """A Dataset laid out as ``plasma_plots.from_desc`` returns one."""
    rho = np.linspace(0.0, 1.0, nrho)
    theta = np.linspace(0.0, 2 * np.pi, ntheta, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / NFP, nzeta, endpoint=False)
    r, t, z = np.meshgrid(rho, theta, zeta, indexing="ij")
    radius = R0 + A * r * np.cos(t)
    position = {
        "X": radius * np.cos(z),
        "Y": radius * np.sin(z),
        "Z": 0.5 * r * np.sin(t),
    }
    poloidal = "theta_P" if sfl == "pest" else "theta"
    dims = ("rho", poloidal, "zeta")
    shape = r.shape
    coords = {
        "rho": (
            "rho",
            rho,
            {"label": r"$\rho$", "long_name": "normalized toroidal flux radius"},
        ),
        poloidal: (
            poloidal,
            theta,
            {
                "label": r"$\theta_P$" if sfl == "pest" else r"$\theta$",
                "long_name": "PEST poloidal angle"
                if sfl == "pest"
                else "poloidal angle",
                "period": 2 * np.pi,
            },
        ),
        "zeta": (
            "zeta",
            zeta,
            {
                "label": r"$\zeta$",
                "long_name": "toroidal angle",
                "period": 2 * np.pi / NFP,
            },
        ),
        **{
            axis: (dims, values, {"label": f"${axis}$", "units": "m"})
            for axis, values in position.items()
        },
    }
    if sfl == "pest":
        coords["theta"] = (
            dims,
            np.ones_like(r) * 0.5,
            {
                "label": r"$\theta$",
                "long_name": "DESC poloidal angle",
                "period": 2 * np.pi,
            },
        )
    variables = {
        "|B|": (
            dims,
            1.0 + 0.1 * r,
            {
                "label": r"$|\mathbf{B}|$",
                "long_name": "modulus of the magnetic field",
                "units": r"$\mathrm{T}$",
                "nfp": NFP,
            },
        ),
        "B": (
            ("component", *dims),
            np.ones((3, *shape)),
            {
                "label": r"$\mathbf{B}$",
                "long_name": "magnetic field",
                "units": r"$\mathrm{T}$",
                "nfp": NFP,
            },
        ),
        "iota": (
            ("rho",),
            0.7 + 0.4 * rho,
            {
                "label": r"$\iota$",
                "long_name": "rotational transform",
                "nfp": NFP,
            },
        ),
        "sqrt(g)": (
            dims,
            radius,
            {
                "label": r"$\sqrt{g}$",
                "long_name": "Jacobian determinant",
                "units": r"$\mathrm{m}^{3}$",
                "nfp": NFP,
            },
        ),
        "p": (
            ("rho",),
            2.0 + 0.0 * rho,
            {
                "label": r"$p$",
                "long_name": "pressure",
                "units": r"$\mathrm{Pa}$",
                "nfp": NFP,
            },
        ),
        "V": (
            (),
            1.0,
            {
                "label": r"$V$",
                "long_name": "volume",
                "units": r"$\mathrm{m}^{3}$",
                "nfp": NFP,
            },
        ),
    }
    coords["component"] = ("component", ["x", "y", "z"])
    return xr.Dataset(variables, coords=coords, attrs={"nfp": NFP})


def test_from_desc_converts_to_the_mapped_grid_layout() -> None:
    raw = desc_dataset()
    before = {name: dict(variable.attrs) for name, variable in raw.variables.items()}
    assert is_desc(raw) and is_desc(raw["|B|"])
    ev = from_desc(raw)
    assert {
        name: dict(variable.attrs) for name, variable in raw.variables.items()
    } == before
    assert isinstance(ev, xr.Dataset)
    assert not is_desc(ev)
    assert ev.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert int(ev.attrs["nfp"]) == NFP
    assert validate_mapped_grid(ev) == []
    assert ev["|B|"].dims == ("rho", "theta", "zeta")
    assert ev.B.dims == ("component", "rho", "theta", "zeta")
    assert ev.iota.dims == ("rho",)
    assert ev.V.dims == ()
    assert ev["component"].values.tolist() == ["x", "y", "z"]
    assert ev.X.attrs["units"] == "m" and ev.X.attrs["label"] == "$X$"
    assert ev["|B|"].attrs["label"] == r"$|\mathbf{B}|$"
    assert ev["|B|"].attrs["units"] == "T"
    assert ev.B.attrs["units"] == "T"
    assert ev["sqrt(g)"].attrs["units"] == "m^3"
    assert ev.p.attrs["units"] == "Pa"
    assert ev.iota.attrs["units"] == "1"
    assert ev.rho.attrs["units"] == "1"
    assert ev.theta.attrs["units"] == "rad"
    assert ev.theta.attrs["period"] == pytest.approx(2 * np.pi)
    assert ev.zeta.attrs["period"] == pytest.approx(2 * np.pi / NFP)
    assert ev.theta.attrs["label"] == r"$\theta$"
    assert ev.zeta.attrs["label"] == r"$\zeta$"
    assert ev.rho.attrs["label"] == r"$\rho$"
    assert ev["|B|"].attrs["nfp"] == NFP
    assert ev.attrs["code"] == "plasma-plots"
    assert {"git_hash", "parameters", "created", "code_version"} <= set(ev.attrs)
    assert from_desc(ev).identical(ev)
    assert plasma_data.from_desc is from_desc and plasma_data.is_desc is is_desc
    assert DESC_DIMS == ("rho", "theta", "zeta")
    assert DESC_POLOIDAL == ("theta", "theta_P")


def test_pest_grid_becomes_a_mapped_grid() -> None:
    raw = desc_dataset(sfl="pest")
    assert is_desc(raw)
    ev = from_desc(raw)
    assert validate_mapped_grid(ev) == []
    assert ev["|B|"].dims == ("rho", "theta_P", "zeta")
    assert ev.theta_P.attrs["units"] == "rad"
    assert ev.theta_P.attrs["period"] == pytest.approx(2 * np.pi)
    assert ev.theta_P.attrs["label"] == r"$\theta_P$"
    assert ev.theta.dims == ("rho", "theta_P", "zeta")
    assert ev.theta.attrs["units"] == "rad"
    assert ev.theta.attrs["period"] == pytest.approx(2 * np.pi)
    assert ev.X.dims == ("rho", "theta_P", "zeta")


def test_units_attrs_and_nfp_overrides() -> None:
    raw = desc_dataset()
    raw["J"] = (
        ("rho", "theta", "zeta"),
        np.ones((5, 7, 4)),
        {
            "label": r"$\mathbf{J}$",
            "long_name": "current density",
            "units": r"$\mathrm{A} \cdot \mathrm{m}^{-2}$",
        },
    )
    raw["plain"] = (
        ("rho", "theta", "zeta"),
        np.zeros((5, 7, 4)),
        {"units": "1/s"},
    )
    ev = from_desc(raw, nfp=7, attrs={"code": "test"}, units={"p": "bar"})
    assert validate_mapped_grid(ev) == []
    assert ev.attrs["code"] == "test"
    assert int(ev.attrs["nfp"]) == 7
    assert ev.zeta.attrs["period"] == pytest.approx(2 * np.pi / 7)
    assert ev.p.attrs["units"] == "bar"
    assert ev.J.attrs["units"] == "A m^-2"
    assert ev.plain.attrs["units"] == "1/s"
    assert ev.iota.attrs["units"] == "1"
    no_nfp = desc_dataset()
    no_nfp.attrs.pop("nfp")
    for variable in no_nfp.variables:
        no_nfp[variable].attrs.pop("nfp", None)
    inferred = from_desc(no_nfp)
    assert int(inferred.attrs["nfp"]) == NFP
    assert validate_mapped_grid(inferred) == []


def test_dataarrays_and_errors() -> None:
    raw = desc_dataset()
    array = from_desc(raw["|B|"])
    assert isinstance(array, xr.DataArray)
    assert array.dims == ("rho", "theta", "zeta")
    assert array.attrs["units"] == "T"
    assert array.attrs["nfp"] == NFP
    assert array.theta.attrs["period"] == pytest.approx(2 * np.pi)
    with pytest.raises(TypeError, match="xarray.Dataset"):
        from_desc("not data")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mapped coordinates X, Y and Z"):
        from_desc(raw.drop_vars("Z"))
    bad = desc_dataset()
    bad["junk"] = (("rho", "k"), np.zeros((5, 2)), {"units": "1"})
    with pytest.raises(FormatError, match="mapped-grid layout"):
        from_desc(bad)
    both = xr.Dataset(
        {"f": (("rho", "theta", "theta_P"), np.zeros((5, 2, 7)), {"units": "1"})},
        coords={
            "rho": ("rho", np.linspace(0, 1, 5), {"units": "1"}),
            "theta": ("theta", [0.0, 1.0], {"units": "rad", "period": 2 * np.pi}),
            "theta_P": (
                "theta_P",
                np.linspace(0, 2 * np.pi, 7, endpoint=False),
                {"units": "rad", "period": 2 * np.pi},
            ),
        },
    )
    with pytest.raises(ValueError, match="either 'theta' or 'theta_P'"):
        from_desc(both)


def test_netcdf_round_trip(tmp_path: Path) -> None:
    ev = from_desc(desc_dataset())
    path = write_mapped_grid(ev, tmp_path / "desc.nc")
    back = read_mapped_grid(path)
    xr.testing.assert_allclose(back, ev)
    assert back["|B|"].attrs["units"] == "T"
    assert back.attrs["Conventions"] == MAPPED_GRID_FORMAT


def test_mapped_grid_without_conventions_is_upgraded() -> None:
    ev = from_desc(desc_dataset())
    plain = ev.copy()
    plain.attrs = {"nfp": NFP}
    upgraded = from_desc(plain)
    assert upgraded.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert validate_mapped_grid(upgraded) == []
    assert upgraded.attrs["code"] == "plasma-plots"
