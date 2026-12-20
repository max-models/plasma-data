"""The mapped-grid layout: builder, validator, markers and netCDF files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import MAPPED_GRID_FORMAT, FormatError, provenance
from plasma_data.mapped_grid import (
    check_mapped_grid,
    mapped_grid,
    mapped_marker_samples,
    read_mapped_grid,
    validate_mapped_grid,
    write_mapped_grid,
)


def _markers(logical: bool = True, t: bool = False) -> xr.Dataset:
    """Marker samples with one padded row."""
    positions = np.array(
        [
            [0.2, 0.4, 0.6],
            [1.0, 2.0, 3.0],
            [0.5, 0.0, 1.0],
        ]
    )
    velocities = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 0.5], [0.2, 0.3, 0.4]])
    samples = mapped_marker_samples(
        [10, 11, 12],
        positions,
        velocities,
        [1.0, 2.0, 3.0],
        coordinates=("rho", "theta", "zeta") if logical else ("x", "y", "z"),
        num_samples=4,
    )
    if t:
        samples = samples.expand_dims(t=[0.0]).assign_coords(
            t=("t", [0.0], {"units": "s"})
        )
    return samples


def _build(**kwargs) -> xr.Dataset:
    """A full 3-D time-dependent vector dataset with a profile, diagnostics and markers."""
    nfp = 2
    t = np.array([0.0, 0.1])
    rho = np.array([0.0, 0.5, 1.0])
    theta = np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 3, endpoint=False)
    r, th, z = np.meshgrid(rho, theta, zeta, indexing="ij")
    position = (
        5.0 * np.ones_like(r),
        r * np.cos(th),
        r * np.sin(th),
    )
    shape = (rho.size, theta.size, zeta.size)
    rng = np.random.default_rng(0)
    variables = {
        "B": (
            ("t", "component", "rho", "theta", "zeta"),
            rng.normal(size=(t.size, 3, *shape)),
            {"label": r"$\mathbf{B}$", "long_name": "magnetic field", "units": "T"},
        ),
        "mod_B": (
            ("rho", "theta", "zeta"),
            1.0 + r,
            {"label": r"$|B|$", "long_name": "magnetic field strength", "units": "T"},
        ),
        "iota": (
            ("rho",),
            0.5 + rho,
            {"label": r"$\iota$", "units": "1"},
        ),
        "density": (
            ("t", "species", "rho", "theta", "zeta"),
            rng.uniform(size=(t.size, 2, *shape)),
            {"units": "1/m^3"},
        ),
        "energy": (("t",), rng.uniform(size=t.size), {"units": "J"}),
    }
    samples = _markers()
    defaults = {
        "t": t,
        "species": ["electrons", "ions"],
        "rho": rho,
        "theta": theta,
        "zeta": zeta,
        "position": position,
        "nfp": nfp,
        "weights": {"rho_weight": np.ones(rho.size)},
        "samples": samples,
        "attrs": provenance("plasma-data", parameters="a: 1"),
    }
    defaults.update(kwargs)
    return mapped_grid(variables, **defaults)


def test_a_dataset_in_the_layout_passes() -> None:
    ds = _build()
    assert ds.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert ds.attrs["nfp"] == 2
    assert validate_mapped_grid(ds) == []
    assert check_mapped_grid(ds) is ds
    assert plasma_data.mapped_grid is mapped_grid
    assert ds["theta"].attrs["period"] == 2 * np.pi
    assert ds["zeta"].attrs["period"] == np.pi
    assert ds["X"].dims == ("rho", "theta", "zeta")
    assert ds["component"].values.tolist() == ["x", "y", "z"]
    assert ds["mod_B"].dims == ("rho", "theta", "zeta")


def test_builder_is_repeatable_and_accepts_dataarrays() -> None:
    ds = _build()
    variables = {name: ds[name] for name in ("B", "mod_B", "iota", "density", "energy")}
    again = mapped_grid(
        variables,
        t=ds["t"].values,
        species=ds["species"].values,
        rho=ds["rho"].values,
        theta=ds["theta"].values,
        zeta=ds["zeta"].values,
        position=(
            ds["X"].values,
            ds["Y"].values,
            ds["Z"].values,
        ),
        nfp=2,
        weights={"rho_weight": ds["rho_weight"].values},
        samples=_markers(),
        attrs=provenance("plasma-data", parameters="a: 1"),
    )
    assert check_mapped_grid(again) is again
    assert set(again.data_vars) == set(ds.data_vars)


def test_two_dimensional_and_profile_datasets() -> None:
    rho = np.linspace(0.0, 1.0, 3)
    theta = np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
    r, th = np.meshgrid(rho, theta, indexing="ij")
    two_d = mapped_grid(
        {
            "potential": (
                ("rho", "theta"),
                r * np.cos(th),
                {"units": "V"},
            )
        },
        rho=rho,
        theta=theta,
        position=(r * np.cos(th), r * np.sin(th), 0 * r),
        attrs=provenance("plasma-data"),
    )
    assert validate_mapped_grid(two_d) == []
    profile = mapped_grid(
        {"iota": (("rho",), rho, {"units": "1"})},
        rho=rho,
        position=(rho, 0 * rho, 0 * rho),
        attrs=provenance("plasma-data"),
    )
    assert validate_mapped_grid(profile) == []
    scalar = mapped_grid(
        {"energy": (("t",), [1.0, 2.0], {"units": "J"})},
        t=[0.0, 1.0],
        attrs=provenance("plasma-data"),
    )
    assert validate_mapped_grid(scalar) == []


def test_netcdf_round_trip(tmp_path: Path) -> None:
    ds = _build()
    path = write_mapped_grid(ds, tmp_path / "grid.nc")
    back = read_mapped_grid(path)
    xr.testing.assert_allclose(back, ds)
    assert back.attrs["Conventions"] == MAPPED_GRID_FORMAT
    assert int(back.attrs["nfp"]) == 2
    assert back.attrs["git_hash"] == ds.attrs["git_hash"]
    assert back["sample_id"].values.tolist() == [10, 11, 12, -1]


def test_the_validator_reports_each_problem(tmp_path: Path) -> None:
    ds = _build()
    bad = ds.copy()
    bad.attrs = {**ds.attrs, "Conventions": "other", "nfp": 0}
    del bad.attrs["git_hash"]
    bad["mod_B"] = bad["mod_B"].assign_attrs(units="")
    bad["B"] = bad["B"].transpose("component", "t", "rho", "theta", "zeta")
    bad = bad.assign_coords(theta=bad["theta"].assign_attrs(period=1.0))
    bad = bad.assign_coords(rho=(bad["rho"] * 2.0).assign_attrs(units="cm"))
    bad = bad.drop_vars("Y")
    text = "\n".join(validate_mapped_grid(bad))
    for expected in (
        "Conventions",
        "positive integer",
        "'git_hash' is missing",
        "mod_B: no units",
        "B: dims",
        "order",
        "coordinate 'theta' has period",
        "coordinate 'rho' has units 'cm'",
        "coordinate 'rho' is outside [0, 1]",
        "mapped coordinate 'Y' is missing",
    ):
        assert expected in text, expected
    with pytest.raises(FormatError, match="mapped-grid layout"):
        check_mapped_grid(bad)
    with pytest.raises(FormatError):
        write_mapped_grid(bad, tmp_path / "never.nc")
    assert not (tmp_path / "never.nc").exists()


def test_more_structure_problems() -> None:
    ds = _build()
    unknown = ds.expand_dims(r=1)
    assert any("unknown dimensions ['r']" in p for p in validate_mapped_grid(unknown))
    wrong_grid = ds.copy()
    wrong_grid["X"] = wrong_grid["X"].isel(zeta=0)
    assert any(
        "mapped coordinate 'X' has dims" in p for p in validate_mapped_grid(wrong_grid)
    )
    wrong_units = ds.copy()
    wrong_units["X"] = wrong_units["X"].assign_attrs(units="cm")
    assert any("'X' has units" in p for p in validate_mapped_grid(wrong_units))
    component = ds.copy()
    component = component.assign_coords(component=["a", "b", "c"])
    assert any("expected x, y, z" in p for p in validate_mapped_grid(component))
    weight = ds.copy()
    weight["rho_weight"] = weight["rho_weight"].assign_attrs(units="m")
    assert any("rho_weight: units" in p for p in validate_mapped_grid(weight))
    dims = ds.assign_coords(theta=ds["theta"].values[::-1])
    assert any("'theta' is not increasing" in p for p in validate_mapped_grid(dims))
    markers = ds.copy()
    markers["sample_zeta"] = markers["sample_zeta"].isel(sample=0)
    assert any("miss 'sample'" in p for p in validate_mapped_grid(markers))
    markers = ds.copy()
    markers["sample_vx"] = markers["sample_vx"].assign_attrs(units="m")
    assert any("sample_vx: units" in p for p in validate_mapped_grid(markers))
    markers = ds.copy()
    markers["sample_vx"] = markers["sample_vx"].assign_attrs(units="1")
    assert validate_mapped_grid(markers) == []
    markers = ds.copy()
    markers["sample_extra"] = ("sample", np.zeros(ds.sizes["sample"]), {"units": "1"})
    assert any(
        "not a valid marker sample variable" in p for p in validate_mapped_grid(markers)
    )


def test_marker_groups_and_dimensions() -> None:
    ds = _build()
    partial = ds.drop_vars("sample_zeta")
    assert any("logical positions need" in p for p in validate_mapped_grid(partial))
    no_positions = ds.drop_vars(["sample_rho", "sample_theta", "sample_zeta"])
    assert any("no positions" in p for p in validate_mapped_grid(no_positions))
    wrong_order = ds.copy()
    wrong_order["sample_weight"] = (
        wrong_order["sample_weight"].expand_dims(t=[0.0]).transpose("sample", "t")
    )
    assert any("ordered" in p for p in validate_mapped_grid(wrong_order))


def test_markers_cartesian_and_time() -> None:
    samples = _markers(logical=False, t=True)
    ds = mapped_grid(
        {
            "energy": (
                ("t",),
                [1.0],
                {"units": "J"},
            )
        },
        t=[0.0],
        samples=samples,
        attrs=provenance("plasma-data"),
    )
    assert validate_mapped_grid(ds) == []
    assert "sample_x" in ds and "sample_rho" not in ds
    assert ds["sample_x"].attrs["units"] == "m"


def test_builder_checks_its_inputs() -> None:
    rho = np.linspace(0.0, 1.0, 3)
    y = np.zeros((3, 1))
    with pytest.raises(ValueError, match="no coordinate"):
        mapped_grid(
            {"f": (("rho",), rho, {"units": "1"})},
            position=(rho, rho, rho),
        )
    with pytest.raises(ValueError, match="position"):
        mapped_grid({"f": (("rho",), rho, {"units": "1"})}, rho=rho)
    with pytest.raises(ValueError, match="position X has shape"):
        mapped_grid(
            {"f": (("rho",), rho, {"units": "1"})},
            rho=rho,
            position=(y, y, y),
        )
    profile_grid = mapped_grid(
        {"f": (("rho",), rho, {"units": "1"})},
        rho=rho,
        theta=[0.0, 1.0],
        position=(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2))),
        attrs=provenance("plasma-data"),
    )
    assert validate_mapped_grid(profile_grid) == []
    with pytest.raises(ValueError, match="t is required"):
        mapped_grid(
            {"f": (("t",), [1.0], {"units": "1"})},
            attrs=provenance("plasma-data"),
        )
    with pytest.raises(ValueError, match="species is required"):
        mapped_grid(
            {"f": (("species",), [1.0], {"units": "1"})},
            attrs=provenance("plasma-data"),
        )
    with pytest.raises(ValueError, match="unknown weight"):
        mapped_grid(
            {"f": (("rho",), rho, {"units": "1"})},
            rho=rho,
            position=(rho, rho, rho),
            weights={"mass": rho},
            attrs=provenance("plasma-data"),
        )
    with pytest.raises(ValueError, match="needs the dimension"):
        mapped_grid(
            {"f": (("rho",), rho, {"units": "1"})},
            rho=rho,
            position=(rho, rho, rho),
            weights={"theta_weight": rho},
            attrs=provenance("plasma-data"),
        )
    with pytest.raises(ValueError, match="position must"):
        mapped_grid(
            {"f": (("rho",), rho, {"units": "1"})},
            rho=rho,
            position=[[rho]],
            attrs=provenance("plasma-data"),
        )


def test_snapshots_and_unsupported_versions() -> None:
    snapshot = _build(attrs=None)
    assert any("provenance" in p for p in validate_mapped_grid(snapshot))
    assert validate_mapped_grid(snapshot, require_provenance=False) == []
    future = _build()
    future.attrs = {**future.attrs, "Conventions": "max-models-mapped-grid-2.0"}
    assert any("mapped-grid-1.0" in p for p in validate_mapped_grid(future))


def test_mapped_marker_samples_padding() -> None:
    samples = mapped_marker_samples(
        [1, 2],
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        [[1.0, 2.0]],
        [3.0, 4.0],
        coordinates=("rho", "theta", "zeta"),
    )
    assert samples["sample_id"].values.tolist() == [1, 2]
    assert samples["sample_rho"].attrs["units"] == "1"
    assert samples["sample_theta"].attrs["units"] == "rad"
    padded = mapped_marker_samples(
        [1, 2],
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        [[1.0, 2.0]],
        [3.0, 4.0],
        num_samples=3,
    )
    assert padded["sample_id"].values.tolist() == [1, 2, -1]
    assert np.isnan(padded["sample_x"].values[2])
    assert (
        mapped_marker_samples(None, [[0.1], [0.2], [0.3]], [[1.0]], [1.0]).sizes[
            "sample"
        ]
        == 1
    )
    with pytest.raises(ValueError, match="coordinates"):
        mapped_marker_samples(None, [[0.1]], [[1.0]], [1.0], coordinates=("x", "y"))
    with pytest.raises(ValueError, match="positions need"):
        mapped_marker_samples(
            None, [[0.1]], [[1.0]], [1.0], coordinates=("x", "y", "z")
        )
    with pytest.raises(ValueError, match="same length"):
        mapped_marker_samples(None, [[0.1], [0.2], [0.3]], [[1.0, 2.0]], [1.0])
    with pytest.raises(ValueError, match="at most 3"):
        mapped_marker_samples(None, [[0.1], [0.2], [0.3]], np.ones((4, 1)), [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        mapped_marker_samples(
            None,
            [[0.1], [0.2], [0.3]],
            [[1.0]],
            [1.0],
            num_samples=-1,
        )


def _desc_pest_dataset() -> xr.Dataset:
    """A Dataset laid out as ``plasma_plots.from_desc(..., sfl="pest")``."""
    nfp = 5
    rho = np.linspace(0.0, 1.0, 5)
    theta_p = np.linspace(0.0, 2 * np.pi, 7, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 4, endpoint=False)
    r, th, z = np.meshgrid(rho, theta_p, zeta, indexing="ij")
    radius = 5.0 + 0.3 * r * np.cos(th)
    position = {
        "X": radius * np.cos(z),
        "Y": radius * np.sin(z),
        "Z": 0.5 * r * np.sin(th),
    }
    dims = ("rho", "theta_P", "zeta")
    coords = {
        "rho": (
            "rho",
            rho,
            {
                "label": r"$\rho$",
                "long_name": "normalized toroidal flux radius",
                "units": "1",
            },
        ),
        "theta_P": (
            "theta_P",
            theta_p,
            {
                "label": r"$\theta_P$",
                "long_name": "PEST poloidal angle",
                "period": 2 * np.pi,
                "units": "rad",
            },
        ),
        "theta": (
            dims,
            2 * np.pi * np.ones_like(r),
            {
                "label": r"$\theta$",
                "long_name": "DESC poloidal angle",
                "period": 2 * np.pi,
                "units": "rad",
            },
        ),
        "zeta": (
            "zeta",
            zeta,
            {
                "label": r"$\zeta$",
                "long_name": "toroidal angle",
                "period": 2 * np.pi / nfp,
                "units": "rad",
            },
        ),
        **{
            axis: (
                dims,
                values,
                {"label": f"${axis}$", "long_name": axis.lower(), "units": "m"},
            )
            for axis, values in position.items()
        },
        "component": ("component", ["x", "y", "z"]),
    }
    variables = {
        "|B|": (
            dims,
            np.ones_like(r),
            {
                "label": r"$|\mathbf{B}|$",
                "long_name": "magnetic field strength",
                "units": r"$\mathrm{T}$",
                "nfp": nfp,
            },
        ),
        "<|B|>": (
            dims,
            np.ones_like(r),
            {
                "label": r"$\langle |B| \rangle$",
                "long_name": "flux-surface average",
                "units": r"$\mathrm{T}$",
                "nfp": nfp,
            },
        ),
        "B": (
            ("component", *dims),
            np.ones((3, *r.shape)),
            {
                "label": r"$\mathbf{B}$",
                "long_name": "magnetic field",
                "units": r"$\mathrm{T}$",
                "nfp": nfp,
            },
        ),
        "iota": (
            ("rho",),
            0.7 + 0.4 * rho,
            {
                "label": r"$\iota$",
                "long_name": "rotational transform",
                "units": "1",
                "nfp": nfp,
            },
        ),
        "V": (
            (),
            1.0,
            {
                "label": r"$V$",
                "long_name": "volume",
                "units": r"$\mathrm{m}^{3}$",
                "nfp": nfp,
            },
        ),
    }
    return xr.Dataset(
        variables,
        coords=coords,
        attrs={
            "Conventions": MAPPED_GRID_FORMAT,
            "nfp": nfp,
            **provenance("plasma-data"),
        },
    )


def test_desc_pest_layout_is_compatible(tmp_path: Path) -> None:
    ds = _desc_pest_dataset()
    assert validate_mapped_grid(ds) == []
    assert plasma_data.MAPPED_SPATIAL == ("rho", "theta", "zeta")
    wrong_order = ds.assign(B=ds["B"].transpose("rho", "component", "theta_P", "zeta"))
    assert any(
        "not in the order" in message for message in validate_mapped_grid(wrong_order)
    )
    path = write_mapped_grid(ds, tmp_path / "desc.nc")
    back = read_mapped_grid(path)
    xr.testing.assert_allclose(back, ds)
    assert "_mapped_grid_names" not in back.attrs


def test_desc_pest_layout_reports_angle_and_dimension_problems() -> None:
    ds = _desc_pest_dataset()
    bad_period = ds.assign_coords(theta_P=ds["theta_P"].assign_attrs(period=1.0))
    assert any(
        "coordinate 'theta_P' has period" in message
        for message in validate_mapped_grid(bad_period)
    )
    variables = {
        "f": (("rho", "theta", "theta_P"), np.zeros((5, 2, 7)), {"units": "1"})
    }
    both = xr.Dataset(
        variables,
        coords={
            "rho": ("rho", ds["rho"].values, {"units": "1"}),
            "theta": ("theta", [0.0, 1.0], {"units": "rad", "period": 2 * np.pi}),
            "theta_P": (
                "theta_P",
                ds["theta_P"].values,
                {"units": "rad", "period": 2 * np.pi},
            ),
        },
        attrs=ds.attrs,
    )
    assert any(
        "both 'theta' and 'theta_P'" in message
        for message in validate_mapped_grid(both)
    )


def test_builder_accepts_a_pest_grid() -> None:
    nfp = 2
    rho = np.array([0.0, 0.5, 1.0])
    theta_p = np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 3, endpoint=False)
    r, th, z = np.meshgrid(rho, theta_p, zeta, indexing="ij")
    position = (5.0 * np.ones_like(r), r * np.cos(th), r * np.sin(th))
    dims = ("rho", "theta_P", "zeta")
    ds = mapped_grid(
        {
            "mod_B": (dims, 1.0 + r, {"units": "T"}),
            "B": (("component", *dims), np.ones((3, *r.shape)), {"units": "T"}),
            "iota": (("rho",), 0.5 + rho, {"units": "1"}),
        },
        rho=rho,
        theta_P=theta_p,
        zeta=zeta,
        position=position,
        nfp=nfp,
        attrs=provenance("plasma-data"),
    )
    assert validate_mapped_grid(ds) == []
    assert ds["theta_P"].attrs["period"] == 2 * np.pi
    assert ds["theta_P"].attrs["units"] == "rad"
    assert ds["X"].dims == dims
    assert "theta" not in ds.dims
    with pytest.raises(ValueError, match="either theta or theta_P"):
        mapped_grid(
            {"mod_B": (dims, r, {"units": "T"})},
            rho=rho,
            theta=theta_p,
            theta_P=theta_p,
            zeta=zeta,
            position=position,
            attrs=provenance("plasma-data"),
        )
    with pytest.raises(ValueError, match="no coordinate"):
        mapped_grid(
            {"mod_B": (dims, r, {"units": "T"})},
            rho=rho,
            zeta=zeta,
            position=position,
            attrs=provenance("plasma-data"),
        )
