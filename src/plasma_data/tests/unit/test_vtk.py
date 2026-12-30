"""The VTK files of `write_vtk`, read back by VTK itself."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import plasma_data

vtk = pytest.importorskip("vtk")
from vtk.util.numpy_support import vtk_to_numpy  # noqa: E402

TURN = 2 * np.pi


def opened(path):
    """What VTK reads from a file; a warning or an error of VTK fails the test."""
    reader = {
        ".vts": vtk.vtkXMLStructuredGridReader,
        ".vtm": vtk.vtkXMLMultiBlockDataReader,
    }[path.suffix]()
    problems = []
    reader.AddObserver("ErrorEvent", lambda *_: problems.append("error"))
    reader.SetFileName(str(path))
    reader.Update()
    assert not problems and reader.GetErrorCode() == 0
    return reader.GetOutput()


def points(grid):
    return vtk_to_numpy(grid.GetPoints().GetData())


def dimensions(grid):
    lengths = [0, 0, 0]
    grid.GetDimensions(lengths)
    return tuple(lengths)


def arrays(data):
    return {
        data.GetArrayName(n): vtk_to_numpy(data.GetArray(n))
        for n in range(data.GetNumberOfArrays())
    }


def leaves(blocks):
    """The grids of a multi-block file with the names of their groups."""
    found = []
    for n in range(blocks.GetNumberOfBlocks()):
        group = blocks.GetBlock(n)
        name = blocks.GetMetaData(n).Get(vtk.vtkCompositeDataSet.NAME())
        found += [(name, group.GetBlock(k)) for k in range(group.GetNumberOfBlocks())]
    return found


def volume(grid):
    """The volume of the cells that are not hidden."""
    sizes = vtk.vtkCellSizeFilter()
    sizes.SetInputData(grid)
    sizes.Update()
    cells = arrays(sizes.GetOutput().GetCellData())
    shown = cells.get("vtkGhostType", np.zeros(grid.GetNumberOfCells())) == 0
    return cells["Volume"][shown].sum()


def sector(level, box, cells=(8, 6, 4)):
    """A patch of the annulus 1 < r < 2 on the cells ``box`` of a level."""
    unit = (1.0, TURN, 1.0)
    origin = (1.0, 0.0, 0.0)
    logical = {}
    for name, (lo, hi), n, length, start in zip(
        ("xi", "eta", "zeta"), box, cells, unit, origin, strict=True
    ):
        nodes = start + length * np.arange(lo, hi + 1) / (n * 2**level)
        logical[f"{name}_node"] = nodes
        logical[name] = (nodes[1:] + nodes[:-1]) / 2
    coords = dict(logical)
    for suffix in ("_node", ""):
        dims = tuple(f"{name}{suffix}" for name in ("xi", "eta", "zeta"))
        r, t, z = np.meshgrid(*(logical[d] for d in dims), indexing="ij")
        coords |= {
            f"x{suffix}": (dims, r * np.cos(t)),
            f"y{suffix}": (dims, r * np.sin(t)),
            f"z{suffix}": (dims, z),
        }
    ds = xr.Dataset(coords=coords, attrs={"level": level})
    ds["phi"] = ds["x_node"] + 10 * ds["y_node"] + 100 * ds["z_node"]
    ds["n"] = (ds["x"] + 10 * ds["y"] + 100 * ds["z"]).astype(np.float32)
    ds["E"] = xr.concat([ds["phi"], 2 * ds["phi"], 3 * ds["phi"]], "component")
    return ds


def test_a_mapped_patch_keeps_its_positions_nodes_cells_and_vectors(tmp_path):
    ds = sector(0, ((0, 8), (0, 6), (0, 4)))
    path = plasma_data.write_vtk(ds, tmp_path / "patch.vts")
    assert path == tmp_path / "patch.vts"
    grid = opened(path)
    assert dimensions(grid) == (9, 7, 5)
    x, y, z = points(grid).T
    nodes, cells = arrays(grid.GetPointData()), arrays(grid.GetCellData())
    assert set(nodes) == {"phi", "E"} and set(cells) == {"n"}
    np.testing.assert_allclose(nodes["phi"], x + 10 * y + 100 * z, atol=1e-12)
    np.testing.assert_array_equal(nodes["E"], nodes["phi"][:, None] * [1, 2, 3])
    assert cells["n"].dtype == np.float32
    centres = vtk.vtkCellCenters()
    centres.SetInputData(grid)
    centres.Update()
    zc = points(centres.GetOutput())[:, 2]
    np.testing.assert_allclose(  # the cells are where VTK has them, in the same order
        cells["n"], ds["n"].transpose("zeta", "eta", "xi").values.ravel()
    )
    np.testing.assert_allclose(zc, np.repeat([0.125, 0.375, 0.625, 0.875], 48))


@pytest.mark.parametrize("levels", [True, False])
def test_coarse_cells_below_a_finer_patch_are_hidden(tmp_path, levels):
    blocks = [
        sector(0, ((0, 8), (0, 6), (0, 4))),
        sector(1, ((4, 12), (2, 8), (0, 8))),
        sector(2, ((12, 20), (8, 12), (4, 8))),
    ]
    if not levels:  # the size of the cells tells
        blocks = [ds.drop_attrs() for ds in blocks]
    path = plasma_data.write_vtk(blocks, tmp_path / "mesh")
    assert path.suffix == ".vtm"
    found = leaves(opened(path))
    names = ["level 0", "level 1", "level 2"] if levels else ["blocks"] * 3
    assert [name for name, _ in found] == names
    hidden = [arrays(g.GetCellData()).get("vtkGhostType") for _, g in found]
    # 4 x 3 x 4 coarse cells below level 1, and 4 x 2 x 2 of these below level 2
    assert [0 if h is None else np.count_nonzero(h) for h in hidden] == [48, 16, 0]
    # the shown cells fill the box once: chords instead of arcs, by the angle of the cells
    shares = [(TURN / n) / np.sin(TURN / n) for n in (6, 12, 24)]
    parts = [volume(g) * s for (_, g), s in zip(found, shares, strict=True)]
    assert sum(parts) == pytest.approx(3 * np.pi)


def test_flux_coordinates_close_around_the_period(tmp_path):
    rho = np.linspace(0.2, 1.0, 5)
    theta = np.linspace(0.0, TURN, 32, endpoint=False)
    zeta = np.linspace(0.0, TURN, 48, endpoint=False)
    r, t, z = np.meshgrid(rho, theta, zeta, indexing="ij")
    major = 3.0 + r * np.cos(t)
    ds = plasma_data.mapped_grid(
        {
            "p": (("rho",), 1.0 - rho**2, {"units": "Pa"}),
            "n": (
                ("species", "rho", "theta", "zeta"),
                np.stack([r, 2 * r]),
                {"units": "1/m^3"},
            ),
        },
        rho=rho,
        theta=theta,
        zeta=zeta,
        species=["D", "T"],
        position=(major * np.cos(z), major * np.sin(z), r * np.sin(t)),
        nfp=1,
        attrs=plasma_data.provenance("test"),
    )
    grid = opened(plasma_data.write_vtk(ds, tmp_path / "torus"))
    assert dimensions(grid) == (5, 33, 49)
    nodes = arrays(grid.GetPointData())
    assert set(nodes) == {"p", "n_D", "n_T"}
    np.testing.assert_array_equal(nodes["n_T"], 2 * nodes["n_D"])
    np.testing.assert_allclose(nodes["p"], 1 - nodes["n_D"] ** 2)
    exact = 2 * np.pi**2 * 3.0 * (1.0 - 0.2**2)
    assert abs(volume(grid)) == pytest.approx(exact, rel=0.015)


def test_a_field_period_stays_open(tmp_path):
    zeta = np.linspace(0.0, TURN / 5, 6, endpoint=False)
    ds = xr.Dataset(
        {"f": (("rho", "zeta"), np.ones((3, 6)))},
        {"rho": [0.0, 0.5, 1.0], "zeta": ("zeta", zeta, {"period": TURN / 5})},
    )
    ds = ds.assign_coords(X=ds.rho * np.cos(ds.zeta), Y=ds.rho * np.sin(ds.zeta))
    grid = opened(plasma_data.write_vtk(ds, tmp_path / "s"))
    assert dimensions(grid) == (3, 6, 1)


def test_an_output_dataset_becomes_a_collection_of_its_times(tmp_path):
    x, y = np.linspace(0, 1, 3), np.linspace(0, 2, 4)
    t = np.array([0.0, 1e-9, 5e-9])
    phi = t[:, None, None] * 1e9 + x[:, None] + y
    ds = xr.Dataset(
        {"potential": (("t", "x", "y"), phi), "steady": (("y",), y)},
        {"t": t, "x": x, "y": y},
    )
    path = plasma_data.write_vtk(ds, tmp_path / "run.pvd")
    import xml.etree.ElementTree as ET

    entries = ET.parse(path).getroot().findall("Collection/DataSet")
    assert [float(e.get("timestep")) for e in entries] == list(t)
    for entry, time in zip(entries, t, strict=True):
        grid = opened(tmp_path / entry.get("file"))
        nodes = arrays(grid.GetPointData())
        place = points(grid)
        np.testing.assert_allclose(
            nodes["potential"], time * 1e9 + place[:, 0] + place[:, 1]
        )
        np.testing.assert_array_equal(nodes["steady"], place[:, 1])


def test_a_mesh_that_changes_is_given_by_time(tmp_path):
    coarse, fine = sector(0, ((0, 8), (0, 6), (0, 4))), sector(1, ((0, 4),) * 3)
    path = plasma_data.write_vtk({2.0: [coarse, fine], 1.0: coarse}, tmp_path / "a.b")
    assert path.name == "a.b.pvd"
    text = path.read_text()
    assert text.index('timestep="1.0"') < text.index('timestep="2.0"')
    assert len(leaves(opened(tmp_path / "a.b_steps" / "step_000001.vtm"))) == 2


def test_an_rz_grid_and_the_types_of_values(tmp_path):
    ds = xr.Dataset(
        {
            "flag": (("r", "z"), np.array([[True, False]])),
            "count": (("r", "z"), np.array([[3, 4]], dtype=np.int32)),
            "wave": (("r_node", "z_node"), np.arange(6).reshape(2, 3) * 1j),
            "drift": (("r_node", "z_node", "component"), np.ones((2, 3, 2))),
            "half": (("r_node", "z_node"), np.ones((2, 3), dtype=np.float16)),
        },
        {"r": [0.5], "z": [0.5, 1.5], "r_node": [0.0, 1.0], "z_node": [0.0, 1.0, 2.0]},
    )
    grid = opened(plasma_data.write_vtk(ds, tmp_path / "rz"))
    np.testing.assert_array_equal(points(grid)[:, 1], 0.0)
    np.testing.assert_array_equal(points(grid)[:, 2], [0, 0, 1, 1, 2, 2])
    cells, nodes = arrays(grid.GetCellData()), arrays(grid.GetPointData())
    assert cells["flag"].tolist() == [1, 0] and cells["count"].tolist() == [3, 4]
    assert nodes["wave_imag"].tolist() == [0, 3, 1, 4, 2, 5]
    np.testing.assert_array_equal(nodes["wave_real"], 0.0)
    np.testing.assert_array_equal(nodes["drift"], np.tile([1.0, 1.0, 0.0], (6, 1)))
    assert nodes["half"].dtype == np.float64


def test_what_is_left_out(tmp_path):
    ds = xr.Dataset(
        {
            "phi": (("x",), [1.0, 2.0]),
            "energy": (("bin",), [1.0]),
            "name": (("x",), ["a", "b"]),
            "sample_x": (("sample",), [0.5]),
            "charge": ((), 1.0),
        },
        {"x": [0.0, 1.0]},
    )
    with pytest.warns(UserWarning, match=r"\['energy', 'name'\]"):
        path = plasma_data.write_vtk(ds, tmp_path / "line")
    assert set(arrays(opened(path).GetPointData())) == {"phi"}
    path = plasma_data.write_vtk(ds, tmp_path / "line", variables="phi")
    assert set(arrays(opened(path).GetPointData())) == {"phi"}


def test_what_cannot_be_written(tmp_path):
    line = xr.Dataset({"f": (("x",), [1.0, 2.0])}, {"x": [0.0, 1.0]})
    timed = line.expand_dims(t=[0.0, 1.0])
    moving = timed.assign_coords(X=(("t", "x"), np.zeros((2, 2))))
    for data, message in (
        (xr.Dataset({"f": (("a",), [1.0])}), "no positions"),
        ([], "no dataset"),
        ({}, "no dataset"),
        ({0.0: []}, "no dataset at the time"),
        ({0.0: timed}, "no dim t"),
        ([line, timed], "coordinate t"),
        ([timed, timed.assign_coords(t=[0.0, 2.0])], "different times"),
        ({0.0: line.assign_coords(X=(("t", "x"), np.zeros((2, 2))))}, "no dim t"),
        (
            xr.Dataset(coords={"x": (tuple("abcd"), np.zeros((2, 2, 2, 2)))}),
            "at most three",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            plasma_data.write_vtk(data, tmp_path / "no")
    # positions over t are taken at each time
    assert plasma_data.write_vtk(moving, tmp_path / "moving").suffix == ".pvd"
