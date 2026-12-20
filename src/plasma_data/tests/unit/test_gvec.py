"""GVEC's evaluation Datasets read into the mapped-grid layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import MAPPED_GRID_FORMAT, FormatError, provenance
from plasma_data.gvec import GVEC_DIMS, from_gvec, is_gvec
from plasma_data.mapped_grid import (
    read_mapped_grid,
    validate_mapped_grid,
    write_mapped_grid,
)

R0, A, B, NFP = 3.0, 1.0, 0.6, 3


def gvec_dataset(
    nrho=9, ntheta=24, nzeta=18, *, sfl=None, integration=False, index=True
):
    """A Dataset laid out as GVEC's: logical angles, or Boozer or PEST ones."""
    if integration:
        nodes, gauss = np.polynomial.legendre.leggauss(nrho)
        rho, rad_weight = (nodes + 1) / 2, gauss / 2
    else:
        rho = np.linspace(0.0, 1.0, nrho)
    theta = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    zeta = np.linspace(0, 2 * np.pi / NFP, nzeta, endpoint=False)
    r, t, z = np.meshgrid(rho, theta, zeta, indexing="ij")
    alpha = NFP * z
    u, v = r * A * np.cos(t), r * B * np.sin(t)
    X1 = R0 + u * np.cos(alpha) - v * np.sin(alpha)
    X2 = u * np.sin(alpha) + v * np.cos(alpha)
    pos = np.stack([X1 * np.cos(z), X1 * np.sin(z), X2])
    names = {
        None: ("theta", "zeta"),
        "boozer": ("theta_B", "zeta_B"),
        "pest": ("theta_P", "zeta"),
    }[sfl]
    coords = {
        "rho": ("rad", rho),
        names[0]: ("pol", theta),
        names[1]: ("tor", zeta),
        "xyz": ("xyz", ["x", "y", "z"]),
    }
    if integration:
        coords.update(
            rad_weight=("rad", rad_weight),
            pol_weight=("pol", np.full(ntheta, 2 * np.pi / ntheta)),
            tor_weight=("tor", np.full(nzeta, 2 * np.pi / nzeta)),
        )
    grid = ("rad", "pol", "tor")
    ds = xr.Dataset(
        {
            "X1": (
                grid,
                X1,
                {"long_name": "first reference coordinate", "symbol": "X^1"},
            ),
            "X2": (
                grid,
                X2,
                {"long_name": "second reference coordinate", "symbol": "X^2"},
            ),
            "pos": (
                ("xyz", *grid),
                pos,
                {"long_name": "position vector", "symbol": r"\mathbf{x}"},
            ),
            "B": (
                ("xyz", *grid),
                np.stack([X1 * 0.1, 0.2 + 0 * X1, X2 * 0.1]),
                {"long_name": "magnetic field", "symbol": r"\mathbf{B}"},
            ),
            "mod_B": (
                grid,
                R0 / X1,
                {
                    "long_name": "modulus of the magnetic field",
                    "symbol": r"\left|\mathbf{B}\right|",
                },
            ),
            "Jac": (
                grid,
                X1 * A * B * r,
                {"long_name": "Jacobian determinant", "symbol": r"\mathcal{J}"},
            ),
            "iota": (
                ("rad",),
                0.625 + 0.35 * rho**2,
                {"long_name": "rotational transform", "symbol": r"\iota"},
            ),
            "N_FP": (
                (),
                NFP,
                {"long_name": "number of field periods", "symbol": r"N_\text{FP}"},
            ),
        },
        coords=coords,
    )
    if sfl is None:
        ds["theta_P"] = (
            ("pol", "rad", "tor"),
            np.moveaxis(t + 0.2 * np.sin(t), 0, 1),
            {"long_name": "poloidal angle in PEST coordinates", "symbol": r"\theta_P"},
        )
    else:
        ds["theta"] = (
            grid,
            t,
            {"long_name": "Logical poloidal angle", "symbol": r"\theta"},
        )
    for name, symbol in zip(
        ("rho", *names), (r"\rho", rf"\{names[0]}", rf"\{names[1]}"), strict=True
    ):
        ds[name].attrs.update(long_name=name, symbol=symbol)
        if index:
            ds = ds.set_xindex(name)
    return ds


def test_from_gvec_converts_to_the_mapped_grid_layout() -> None:
    raw = gvec_dataset()
    before = {name: dict(var.attrs) for name, var in raw.variables.items()}
    assert is_gvec(raw) and is_gvec(raw.mod_B)
    ev = from_gvec(raw)
    assert {name: dict(var.attrs) for name, var in raw.variables.items()} == before
    assert isinstance(ev, xr.Dataset)
    assert not is_gvec(ev)
    assert ev.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert ev.attrs["nfp"] == NFP
    assert validate_mapped_grid(ev) == []
    assert ev.mod_B.dims == ("rho", "theta", "zeta")
    assert ev.B.dims == ("component", "rho", "theta", "zeta")
    assert ev.iota.dims == ("rho",)
    assert ev["component"].values.tolist() == ["x", "y", "z"]
    np.testing.assert_allclose(ev.X.values, raw.pos.sel(xyz="x").values)
    np.testing.assert_allclose(ev.B.sel(component="y").values, 0.2)
    assert ev.X.attrs["units"] == "m" and ev.X.attrs["label"] == "$X$"
    assert ev.mod_B.attrs["label"] == r"$|\mathbf{B}|$"
    assert ev.mod_B.attrs["units"] == "T"
    assert ev.B.attrs["units"] == "T"
    assert ev.Jac.attrs["units"] == "m^3"
    assert ev.iota.attrs["units"] == "1"
    assert ev.N_FP.attrs["units"] == "1"
    assert ev.rho.attrs["units"] == "1"
    assert ev.theta.attrs["units"] == "rad" and ev.theta.attrs["period"] == (2 * np.pi)
    assert ev.zeta.attrs["period"] == pytest.approx(2 * np.pi / NFP)
    assert ev.theta.attrs["label"] == r"$\theta$"
    assert ev.zeta.attrs["label"] == r"$\zeta$"
    assert ev.rho.attrs["label"] == r"$\rho$"
    assert ev.attrs["code"] == "gvec"
    assert ev.attrs["git_hash"] == "unknown"
    assert "pos" not in ev and "X1" in ev.coords and "theta_P" in ev.coords
    assert ev.X1.attrs["units"] == "m"
    assert ev.theta_P.attrs["units"] == "rad"
    assert ev.theta_P.attrs["label"] == r"$\theta_P$"
    assert from_gvec(ev).identical(ev)
    assert plasma_data.from_gvec is from_gvec and plasma_data.is_gvec is is_gvec
    assert GVEC_DIMS == ("rad", "pol", "tor")
    # data with the mapped dims and coordinates but no Conventions is upgraded too
    plain = ev.copy()
    plain.attrs = {}
    upgraded = from_gvec(plain)
    assert validate_mapped_grid(upgraded) == []
    assert upgraded.attrs["Conventions"] == MAPPED_GRID_FORMAT


def test_boozer_and_pest_angles_become_theta_and_zeta() -> None:
    boozer = from_gvec(gvec_dataset(sfl="boozer"))
    assert validate_mapped_grid(boozer) == []
    assert boozer.mod_B.dims == ("rho", "theta", "zeta")
    assert boozer.theta.attrs["label"] == r"$\theta_B$"
    assert boozer.theta.attrs["long_name"] == "theta_B"
    assert boozer.theta.attrs["gvec_angle"] == "theta_B"
    assert boozer.theta.attrs["period"] == pytest.approx(2 * np.pi)
    assert boozer.zeta.attrs["period"] == pytest.approx(2 * np.pi / NFP)
    assert "gvec_theta" in boozer.coords
    assert boozer.gvec_theta.dims == ("rho", "theta", "zeta")
    assert boozer.gvec_theta.attrs["units"] == "rad"
    assert boozer.mod_B.attrs["nfp"] == NFP

    pest = from_gvec(gvec_dataset(sfl="pest"))
    assert validate_mapped_grid(pest) == []
    assert pest.mod_B.dims == ("rho", "theta", "zeta")
    assert pest.theta.attrs["label"] == r"$\theta_P$"
    assert pest.theta.attrs["long_name"] == "theta_P"
    assert "gvec_theta" in pest.coords


def test_gauss_weights_cover_the_sampled_grid() -> None:
    ev = from_gvec(gvec_dataset(integration=True))
    assert validate_mapped_grid(ev) == []
    assert ev.rho_weight.dims == ("rho",)
    assert ev.theta_weight.dims == ("theta",)
    assert ev.zeta_weight.dims == ("zeta",)
    assert float(ev.theta_weight.sel(theta=ev.theta.values[0])) == pytest.approx(
        2 * np.pi / 24
    )
    assert float(ev.zeta_weight.sel(zeta=ev.zeta.values[0])) == pytest.approx(
        2 * np.pi / 18 / NFP
    )
    assert ev.rho_weight.attrs["units"] == "1"
    assert ev.theta_weight.attrs["units"] == "rad"
    assert ev.zeta_weight.attrs["units"] == "rad"


def test_scalar_weights_and_single_variables() -> None:
    raw = gvec_dataset()
    raw = raw.assign_coords(
        pol_weight=2 * np.pi / 24,
        tor_weight=2 * np.pi / 18,
    )
    ev = from_gvec(raw)
    assert validate_mapped_grid(ev) == []
    assert ev.theta_weight.sizes == {"theta": 24}
    assert float(ev.zeta_weight.sel(zeta=ev.zeta.values[0])) == pytest.approx(
        2 * np.pi / 18 / NFP
    )
    raw = gvec_dataset()
    array = from_gvec(raw.mod_B)
    assert isinstance(array, xr.DataArray)
    assert array.dims == ("rho", "theta", "zeta")
    assert array.attrs["units"] == "T"
    assert array.attrs["nfp"] == NFP
    assert array.theta.attrs["period"] == pytest.approx(2 * np.pi)


def test_nfp_from_grid_and_attributes_units() -> None:
    raw = gvec_dataset().drop_vars("N_FP")
    ev = from_gvec(raw)
    assert ev.attrs["nfp"] == NFP
    assert validate_mapped_grid(ev) == []
    no_periods = gvec_dataset(nzeta=1).drop_vars("N_FP")
    ev = from_gvec(no_periods, nfp=5)
    assert ev.attrs["nfp"] == 5
    assert ev.zeta.attrs["period"] == pytest.approx(2 * np.pi / 5)
    custom = from_gvec(
        gvec_dataset(),
        attrs={**provenance("plasma-data"), "code": "test"},
        units={"mod_B": "G"},
    )
    assert custom.attrs["code"] == "test"
    assert custom.mod_B.attrs["units"] == "G"
    assert validate_mapped_grid(custom) == []


def test_netcdf_round_trip(tmp_path: Path) -> None:
    ev = from_gvec(gvec_dataset(integration=True))
    path = write_mapped_grid(ev, tmp_path / "gvec.nc")
    back = read_mapped_grid(path)
    xr.testing.assert_allclose(back, ev)
    assert back.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert int(back.attrs["nfp"]) == NFP


def test_errors() -> None:
    with pytest.raises(TypeError, match="xarray.Dataset"):
        from_gvec("not data")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs its 'pos'"):
        from_gvec(gvec_dataset().drop_vars("pos"))
    missing = gvec_dataset().drop_vars("rho")
    with pytest.raises(ValueError, match="no coordinate among"):
        from_gvec(missing)
    bad = gvec_dataset()
    bad["junk"] = (("rad", "k"), np.zeros((9, 2)), {"units": "1"})
    with pytest.raises(FormatError, match="mapped-grid layout"):
        from_gvec(bad)


def test_plasma_plots_reads_the_converted_dataset(tmp_path: Path) -> None:
    plasma_plots = pytest.importorskip("plasma_plots")
    if "max-models-mapped-grid" not in getattr(
        getattr(plasma_plots, "plasma_data", None), "CONVENTIONS", {}
    ):
        pytest.skip("plasma-plots' mapped-grid reader is not on its devel branch yet")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ev = from_gvec(gvec_dataset())
    path = write_mapped_grid(ev, tmp_path / "gvec.nc")
    ds = plasma_plots.from_plasma_data(path)
    assert ds.mod_B.attrs["label"] == r"$|\mathbf{B}|$"
    assert (
        ds.mod_B.plasma.plot.slice(coords="physical", plane="RZ", zeta=0.0).ax
        is not None
    )
    import matplotlib.pyplot as plt

    plt.close("all")
