"""Gridded datasets as files for ParaView, VisIt and PyVista, without VTK.

:func:`write_vtk` takes any dataset whose grid has physical positions:

- the mapped-grid layout (:mod:`plasma_data.mapped_grid`), with ``X``, ``Y`` and ``Z``
  over flux coordinates or a logical cube, so also what is read from Struphy, GVEC, DESC
  and PolarFEEC;
- the output layout (:mod:`plasma_data.output`) and other grids with the axes ``x``,
  ``y``, ``z``;
- the patches of a refined mesh of patchwork, one dataset per patch
  (``mesh.to_xarray(patch=...)``), on straight and on mapped domains.

A dataset is written as a structured grid (``.vts``), several as a multi-block file
(``.vtm``) and several times as a collection (``.pvd``). The files hold plain arrays in the
precision of the dataset, nothing is interpolated.

Examples
--------
>>> import tempfile
>>> import numpy as np
>>> import xarray as xr
>>> import plasma_data
>>> x, y = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 9)
>>> ds = xr.Dataset({"potential": (("x", "y"), np.outer(x, y))}, {"x": x, "y": y})
>>> with tempfile.TemporaryDirectory() as folder:
...     plasma_data.write_vtk(ds, f"{folder}/potential").name
'potential.vts'
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import quoteattr

import numpy as np

from plasma_data._lazy import lazy_module

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["write_vtk"]

_SUFFIXES = (".vts", ".vtm", ".pvd")

#: The names of the node positions, the first set there is counts, and of the cell centres.
_NODES = (
    ("X", "Y", "Z"),
    ("x_node", "y_node", "z_node"),
    ("r_node", None, "z_node"),
    ("x", "y", "z"),
    ("r", None, "z"),
)
_CENTRES = (("x", "y", "z"), ("r", None, "z"))

#: VTK's mark of a cell that a finer block covers (``vtkDataSetAttributes::HIDDENCELL``).
_HIDDEN = 32

_TYPES = {
    "f4": "Float32",
    "f8": "Float64",
    "i1": "Int8",
    "i2": "Int16",
    "i4": "Int32",
    "i8": "Int64",
    "u1": "UInt8",
    "u2": "UInt16",
    "u4": "UInt32",
    "u8": "UInt64",
}


@dataclass
class _Grid:
    """The structured grid of a dataset: its nodes, and the dims of nodes and cells."""

    points: np.ndarray
    node_dims: tuple[str, ...]
    cell_dims: tuple[str, ...] = ()
    #: The dims whose first plane is repeated behind the last, to close a period.
    closed: tuple[str, ...] = ()
    hidden: np.ndarray | None = field(default=None, repr=False)


def _positions(
    ds: xr.Dataset, names: Sequence[str | None]
) -> tuple[tuple[str, ...], list[Any]] | None:
    """Return the dims of the grid that the coordinates ``names`` place, and these coordinates."""
    given = [ds.coords.get(name) if name else None for name in names]
    dims: list[str] = []
    for coordinate in given:
        for dim in () if coordinate is None else coordinate.dims:
            if dim not in dims:
                dims.append(str(dim))
    if not dims or given[0] is None:
        return None
    # the order of the grid is that of the coordinate with the most dims
    longest = max((c for c in given if c is not None), key=lambda c: c.ndim)
    dims.sort(key=lambda d: longest.dims.index(d) if d in longest.dims else 0)
    return tuple(dims), given


def _closing(ds: xr.Dataset, dims: Iterable[str]) -> tuple[str, ...]:
    """Return the angles that go around once without repeating their first value."""
    closed = []
    for dim in dims:
        if dim not in ds.coords or ds.sizes[dim] < 3:
            continue
        period = ds[dim].attrs.get("period")
        # a toroidal field period is a sector of the torus, which stays open
        if period is None or not np.isclose(float(period), 2 * np.pi):
            continue
        values = np.asarray(ds[dim].values, dtype=float)
        gap = values[0] + float(period) - values[-1]
        spacing = float(np.max(np.diff(values)))
        if 1e-9 * float(period) < gap < 1.5 * spacing:
            closed.append(dim)
    return tuple(closed)


def _repeat(array: np.ndarray, axes: Iterable[int]) -> np.ndarray:
    """Repeat the first plane of an array behind its last along ``axes``."""
    for axis in axes:
        array = np.concatenate([array, array.take([0], axis=axis)], axis=axis)
    return array


def _grid(ds: xr.Dataset) -> _Grid:
    """Build the structured grid of a dataset."""
    for names in _NODES:
        found = _positions(ds, names)
        if found is not None:
            break
    else:
        raise ValueError(
            "the dataset has no positions: give it the coordinates X, Y and Z of the "
            "mapped-grid layout, or x, y and z"
        )
    dims, given = found
    if "t" in dims:
        raise ValueError(
            "the positions move in time: give one dataset per time, {time: dataset}"
        )
    if len(dims) > 3:
        raise ValueError(f"a grid has at most three dims, got {dims}")
    shape = tuple(ds.sizes[dim] for dim in dims)
    template = xr.DataArray(np.empty(shape), dims=dims)
    axes = [
        np.zeros(shape)
        if coordinate is None
        else np.asarray(
            coordinate.variable.set_dims(dict(template.sizes)).transpose(*dims).values,
            dtype=float,
        )
        for coordinate in given
    ]
    closed = _closing(ds, dims)
    points = _repeat(np.stack(axes, axis=-1), [dims.index(dim) for dim in closed])
    cell_dims: tuple[str, ...] = ()
    if any(str(name).endswith("_node") for name in names):
        for centres in _CENTRES:
            cells = _positions(ds, centres)
            if cells is not None and len(cells[0]) == len(dims):
                cell_dims = cells[0]
                break
    return _Grid(points, dims, cell_dims, closed)


def _arrays(
    variable: xr.DataArray, name: str, dims: tuple[str, ...]
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield the arrays ``(*grid, components)`` of a variable, one per other label."""
    component = next((d for d in variable.dims if str(d).startswith("component")), None)
    others = [d for d in variable.dims if d not in dims and d != component]
    sizes = variable.sizes
    wanted: list[Hashable] = [*others, *dims]
    for dim in dims:
        if dim not in variable.dims:
            variable = variable.expand_dims({dim: 1})
    if component is not None:
        wanted.append(component)
    values = variable.transpose(*wanted).values
    if component is None:
        values = values[..., None]
    elif values.shape[-1] == 2:  # VTK's vectors have three components
        values = np.concatenate([values, np.zeros_like(values[..., :1])], axis=-1)
    for index in product(*(range(sizes[d]) for d in others)):
        labels = [
            str(variable[d].values[i]) if d in variable.coords else str(i)
            for d, i in zip(others, index, strict=True)
        ]
        part = values[index]
        full = "_".join([name, *labels])
        if part.dtype.kind == "c":
            yield f"{full}_real", part.real
            yield f"{full}_imag", part.imag
        else:
            yield full, part


def _fields(
    ds: xr.Dataset, grid: _Grid, variables: Sequence[str] | None
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the arrays on the nodes and on the cells of the grid."""
    nodes: dict[str, np.ndarray] = {}
    cells: dict[str, np.ndarray] = {}
    left_out = []
    for name in ds.data_vars if variables is None else variables:
        variable = ds[name]
        if variable.dtype.kind not in "fiubc":
            left_out.append(str(name))
            continue
        for dims, target, closed in (
            (grid.node_dims, nodes, grid.closed),
            (grid.cell_dims, cells, ()),
        ):
            on_grid = [dim for dim in variable.dims if dim in dims]
            if not on_grid:
                continue
            shape = tuple(ds.sizes[dim] for dim in dims)
            for full, values in _arrays(variable, str(name), dims):
                values = np.broadcast_to(values, (*shape, values.shape[-1]))
                target[full] = _repeat(values, [dims.index(dim) for dim in closed])
            break
        else:
            if any(str(dim).startswith("sample") for dim in variable.dims):
                continue  # markers, not a field
            if variable.ndim or variables is not None:
                left_out.append(str(name))
    if left_out:
        warnings.warn(
            f"not written, neither on the nodes nor on the cells of the grid: {left_out}",
            stacklevel=4,
        )
    return nodes, cells


def _edges(ds: xr.Dataset, grid: _Grid) -> list[np.ndarray] | None:
    """Return the logical node positions along each dim, or None if a dim has none."""
    if grid.closed or not all(dim in ds.coords for dim in grid.node_dims):
        return None
    return [np.asarray(ds[dim].values, dtype=float) for dim in grid.node_dims]


def _hide_covered(blocks: Sequence[xr.Dataset], grids: Sequence[_Grid]) -> None:
    """Mark the cells of each block whose centre lies in a finer block."""
    edges = [_edges(ds, grid) for ds, grid in zip(blocks, grids, strict=True)]
    sizes = []
    levels = all("level" in ds.attrs for ds in blocks)
    for block, along in zip(blocks, edges, strict=True):
        if levels:
            sizes.append(-float(block.attrs["level"]))
        elif along is None:
            sizes.append(np.inf)
        else:
            sizes.append(
                float(np.prod([np.ptp(e) / max(e.size - 1, 1) for e in along]))
            )
    for n, (along, grid) in enumerate(zip(edges, grids, strict=True)):
        if along is None or any(e.size < 2 for e in along):
            continue
        hidden = np.zeros([e.size - 1 for e in along], dtype=np.uint8)
        for other, finer in enumerate(edges):
            if (
                finer is None
                or grids[other].node_dims != grid.node_dims
                or not sizes[other] < sizes[n] * (1 - 1e-9 * np.sign(sizes[n]))
            ):
                continue
            inside = [
                np.flatnonzero((c > f.min()) & (c < f.max()))
                for c, f in zip(
                    [(e[1:] + e[:-1]) / 2 for e in along], finer, strict=True
                )
            ]
            hidden[np.ix_(*inside)] = _HIDDEN
        if hidden.any():
            grid.hidden = hidden


def _write_grid(
    path: Path, grid: _Grid, nodes: dict[str, Any], cells: dict[str, Any]
) -> None:
    """Write one ``.vts`` file, its arrays appended as raw bytes."""
    lengths = [*grid.points.shape[:-1], 1, 1, 1][:3]
    extent = " ".join(f"0 {length - 1}" for length in lengths)
    appended: list[np.ndarray] = []
    offset = 0

    def array(name: str, values: np.ndarray) -> str:
        nonlocal offset
        if values.dtype.kind == "b":
            values = values.astype(np.uint8)
        kind = f"{values.dtype.kind}{values.dtype.itemsize}"
        if kind not in _TYPES:  # half and extended precision
            values, kind = values.astype(np.float64), "f8"
        components = values.shape[-1]
        # VTK counts the first dim fastest, and the components of a point together
        order = (*reversed(range(values.ndim - 1)), values.ndim - 1)
        flat = np.ascontiguousarray(values.transpose(order), dtype=f"<{kind}")
        appended.append(flat)
        text = (
            f'<DataArray type="{_TYPES[kind]}" Name={quoteattr(name)} '
            f'NumberOfComponents="{components}" format="appended" offset="{offset}"/>'
        )
        offset += 8 + flat.nbytes
        return text

    points = array("Points", grid.points)
    point_data = "".join(array(name, values) for name, values in nodes.items())
    if grid.hidden is not None:
        cells = {**cells, "vtkGhostType": grid.hidden[..., None]}
    cell_data = "".join(array(name, values) for name, values in cells.items())
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="StructuredGrid" version="1.0" byte_order="LittleEndian" '
        'header_type="UInt64">\n'
        f'<StructuredGrid WholeExtent="{extent}"><Piece Extent="{extent}">\n'
        f"<PointData>{point_data}</PointData>\n<CellData>{cell_data}</CellData>\n"
        f"<Points>{points}</Points>\n</Piece></StructuredGrid>\n"
        '<AppendedData encoding="raw">\n_'
    )
    with open(path, "wb") as file:
        file.write(header.encode())
        for values in appended:
            file.write(np.array([values.nbytes], dtype="<u8").tobytes())
            file.write(values.tobytes())
        file.write(b"\n</AppendedData>\n</VTKFile>\n")


def _write_blocks(
    blocks: Sequence[xr.Dataset],
    path: Path,
    variables: Sequence[str] | None,
) -> Path:
    """Write the datasets of one time: a ``.vts``, or a ``.vtm`` with one per block."""
    grids = [_grid(ds) for ds in blocks]
    if len(blocks) == 1:
        target = path.with_name(path.name + ".vts")
        _write_grid(target, grids[0], *_fields(blocks[0], grids[0], variables))
        return target
    _hide_covered(blocks, grids)
    folder = path.with_name(path.name + "_blocks")
    folder.mkdir(exist_ok=True)
    levels: dict[str, list[str]] = {}
    for n, (ds, grid) in enumerate(zip(blocks, grids, strict=True)):
        name = f"block_{n:05d}.vts"
        _write_grid(folder / name, grid, *_fields(ds, grid, variables))
        level = f"level {ds.attrs['level']}" if "level" in ds.attrs else "blocks"
        levels.setdefault(level, []).append(f"{folder.name}/{name}")
    body = ""
    for number, (level, files) in enumerate(levels.items()):
        entries = "".join(
            f'<DataSet index="{n}" file={quoteattr(file)}/>\n'
            for n, file in enumerate(files)
        )
        body += f'<Block index="{number}" name={quoteattr(level)}>\n{entries}</Block>\n'
    target = path.with_name(path.name + ".vtm")
    target.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet" version="1.0" '
        'byte_order="LittleEndian" header_type="UInt64">\n'
        f"<vtkMultiBlockDataSet>\n{body}</vtkMultiBlockDataSet>\n</VTKFile>\n"
    )
    return target


def _steps(data: Any) -> list[tuple[float | None, list[xr.Dataset]]]:
    """Return the times and the datasets of each; one step at None if there is no time."""
    if isinstance(data, Mapping) and not isinstance(data, xr.Dataset):
        steps = []
        for time, given in sorted(data.items()):
            blocks = [given] if isinstance(given, xr.Dataset) else list(given)
            if not blocks:
                raise ValueError(f"there is no dataset at the time {time}")
            if any("t" in ds.dims for ds in blocks):
                raise ValueError("the datasets of one time have no dim t")
            steps.append((float(time), blocks))
        if not steps:
            raise ValueError("there is no dataset to write")
        return steps
    blocks = [data] if isinstance(data, xr.Dataset) else list(data)
    if not blocks:
        raise ValueError("there is no dataset to write")
    if not any("t" in ds.dims for ds in blocks):
        return [(None, blocks)]
    if not all("t" in ds.coords and "t" in ds.dims for ds in blocks):
        raise ValueError("all blocks need the coordinate t, or none")
    times = np.asarray(blocks[0]["t"].values, dtype=float)
    if any(not np.array_equal(ds["t"].values, times) for ds in blocks):
        raise ValueError("the blocks have different times t")
    return [
        (float(time), [ds.isel(t=n) for ds in blocks]) for n, time in enumerate(times)
    ]


def write_vtk(
    data: xr.Dataset
    | Sequence[xr.Dataset]
    | Mapping[float, xr.Dataset | Sequence[xr.Dataset]],
    path: str | Path,
    *,
    variables: str | Sequence[str] | None = None,
) -> Path:
    """Write gridded data as VTK files, which ParaView, VisIt and PyVista open.

    The nodes of the grid are at the physical positions ``X``, ``Y``, ``Z`` or
    ``x_node``, ``y_node``, ``z_node`` or, without these, ``x``, ``y``, ``z`` (over the
    dims of the grid, or the dims themselves). A variable on the nodes is point data and
    one on the cell centres ``x``, ``y``, ``z`` next to ``x_node`` cell data; a dim
    ``component`` makes a vector, and any other dim (``species``) one array per label. A
    dataset with cell centres alone is a grid through the centres. Missing axes are zero.
    An angle around the whole ``period`` is closed. Marker samples are not written.

    Where the blocks of a refined mesh overlap, the coarse cells below a finer block are
    hidden (``vtkGhostType``), so a picture and an integral take every place once. The
    logical coordinates of the blocks and their ``level`` attribute tell which those are.

    Parameters
    ----------
    data : xarray.Dataset, sequence of datasets, or mapping
        One dataset, the blocks of a refined mesh, or either of them by time
        ``{time: ...}`` for a mesh that changes. A dim ``t`` gives the times too.
    path : str or pathlib.Path
        The file without a suffix; a suffix ``.vts``, ``.vtm`` or ``.pvd`` is replaced by
        the one of what is written. Existing files are overwritten.
    variables : str or sequence of str, optional
        The variables to write; all of them by default.

    Returns
    -------
    pathlib.Path
        The file to open: ``.vts`` for one grid, ``.vtm`` for several blocks (their files
        are in ``<name>_blocks``) and ``.pvd`` for several times (in ``<name>_steps``).

    Raises
    ------
    ValueError
        If a dataset has no positions, or the times of the blocks differ.
    """
    path = Path(path)
    if path.suffix in _SUFFIXES:
        path = path.with_suffix("")
    if isinstance(variables, str):
        variables = [variables]
    steps = _steps(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    if steps[0][0] is None:
        return _write_blocks(steps[0][1], path, variables)
    folder = path.with_name(path.name + "_steps")
    folder.mkdir(exist_ok=True)
    entries = ""
    for n, (time, blocks) in enumerate(steps):
        file = _write_blocks(blocks, folder / f"step_{n:06d}", variables)
        entries += (
            f'<DataSet timestep="{time!r}" part="0" '
            f"file={quoteattr(f'{folder.name}/{file.name}')}/>\n"
        )
    target = path.with_name(path.name + ".pvd")
    target.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection" version="1.0" '
        f'byte_order="LittleEndian">\n<Collection>\n{entries}</Collection>\n</VTKFile>\n'
    )
    return target
