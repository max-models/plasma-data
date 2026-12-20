"""GEMPICX full-diagnostics plotfiles and reduced diagnostics in the shared layouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import plasma_data
from plasma_data import FormatError
from plasma_data.gempicx import (
    GempicxOutput,
    GempicxUnits,
    read_gempicx_fields,
    read_gempicx_particles,
    read_gempicx_reduced,
    read_gempicx_run,
)


def _box_text(box: tuple[tuple[int, ...], tuple[int, ...]], dim: int) -> str:
    small, big = box
    small_text = "(" + ",".join(str(v) for v in small) + ")"
    big_text = "(" + ",".join(str(v) for v in big) + ")"
    kind = "(" + ",".join("0" for _ in range(dim)) + ")"
    return f"({small_text} {big_text} {kind})"


def _write_field_plotfile(
    path: Path,
    arrays: dict[str, np.ndarray],
    *,
    prob_lo: tuple[float, ...] = (0.0,),
    prob_hi: tuple[float, ...] = (1.0,),
    time: float = 0.0,
    split: int = 1,
) -> None:
    """Write a single-level AMReX field plotfile like GEMPICX's CellCenter output."""
    names = list(arrays)
    sample = np.asarray(arrays[names[0]])
    dim = sample.ndim
    shape = sample.shape
    if len(prob_lo) != dim:
        prob_lo = (0.0,) * dim
    if len(prob_hi) != dim:
        prob_hi = (1.0,) * dim
    boxes = []
    if split <= 1:
        boundaries = [(tuple(0 for _ in range(dim)), tuple(n - 1 for n in shape))]
    else:
        # split the first dimension into the requested number of boxes
        pieces = np.array_split(np.arange(shape[0]), split)
        boundaries = [
            (
                (int(piece[0]), *(0 for _ in range(dim - 1))),
                (int(piece[-1]), *(n - 1 for n in shape[1:])),
            )
            for piece in pieces
        ]
    boxes.extend(boundaries)
    cell_size = tuple(
        (hi - lo) / n for lo, hi, n in zip(prob_lo, prob_hi, shape, strict=True)
    )
    lines = [
        "HyperCLaw-V1.1",
        str(len(names)),
        *names,
        str(dim),
        repr(time),
        "0",
        " ".join(str(v) for v in prob_lo) + " ",
        " ".join(str(v) for v in prob_hi) + " ",
        "",
        " ".join(_box_text(boxes[0], dim) for _ in range(1)),
        "1 ",
        " ".join(repr(v) for v in cell_size),
        "0",
        "0",
        f"0 {len(boxes)} {time!r}",
        "1",
    ]
    for lo, hi in boxes:
        for d in range(dim):
            lo_phys = prob_lo[d] + lo[d] * cell_size[d]
            hi_phys = prob_lo[d] + (hi[d] + 1) * cell_size[d]
            lines.append(f"{lo_phys!r} {hi_phys!r}")
    lines.append("Level_0/Cell")
    plot = path
    (plot / "Level_0").mkdir(parents=True)
    (plot / "Header").write_text("\n".join(lines) + "\n")
    header_lines = [
        "1",
        "1",
        str(len(names)),
        "0",
        f"({len(boxes)} 0",
    ]
    for box in boxes:
        header_lines.append(_box_text(box, dim))
    header_lines.append(")")
    header_lines.append(str(len(boxes)))
    for k in range(len(boxes)):
        header_lines.append(f"FabOnDisk: Cell_D_{k:05d} 0")
    header_lines += ["", "1,1", "0,", "", "1,1", "0,", ""]
    (plot / "Level_0" / "Cell_H").write_text("\n".join(header_lines) + "\n")
    descriptor = "((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1)))"
    for k, (lo, hi) in enumerate(boxes):
        box = (lo, hi)
        index = tuple(slice(low, high + 1) for low, high in zip(lo, hi, strict=True))
        pieces = [np.asarray(arrays[var])[index] for var in names]
        header = f"FAB {descriptor}{_box_text(box, dim)} {len(names)}\n"
        with (plot / "Level_0" / f"Cell_D_{k:05d}").open("wb") as stream:
            stream.write(header.encode("ascii"))
            for piece in pieces:
                stream.write(np.asarray(piece, dtype="<f8").ravel(order="F").tobytes())


def _write_particle_plotfile(
    path: Path,
    species: dict[str, dict[str, np.ndarray]],
    *,
    time: float = 0.0,
    prob_lo: tuple[float, ...] = (0.0,),
    prob_hi: tuple[float, ...] = (1.0,),
) -> None:
    """Write a particle plotfile with a dummy field and pure-SoA species binaries."""
    dim = len(prob_lo)
    dummy_shape = tuple(2 if d == 0 else 1 for d in range(dim))
    root = path
    _write_field_plotfile(
        root,
        {"dummy": np.zeros(dummy_shape)},
        prob_lo=prob_lo,
        prob_hi=prob_hi,
        time=time,
    )
    for name, data in species.items():
        depth = root / name
        (depth / "Level_0").mkdir(parents=True)
        positions = np.asarray(data["positions"], dtype=float)
        velocities = np.asarray(data["velocities"], dtype=float)
        weights = np.asarray(data["weights"], dtype=float)
        ids = np.asarray(
            data.get("ids", np.arange(1, weights.size + 1)), dtype=np.int64
        )
        count = weights.size
        names = [f"v{axis}" for axis in "xyz"] + ["weight"]
        lines = [
            "Version_Two_Dot_Zero_double",
            str(dim),
            str(len(names)),
            *names,
            "0",
            "1",
            str(count),
            str(count + 1),
            "0",
            "1",
            f"0 {count} 0",
        ]
        (depth / "Header").write_text("\n".join(lines) + "\n")
        (depth / "Level_0" / "Particle_H").write_text(
            f"(1 0\n{_box_text((tuple(0 for _ in range(dim)), tuple(2 if d == 0 else 0 for d in range(dim))), dim)}\n)\n"
        )
        ints = np.column_stack([ids, np.zeros(count, dtype=np.int64)]).astype("<i4")
        reals = np.column_stack([positions.T, velocities.T, weights]).astype("<f8")
        with (depth / "Level_0" / "DATA_00000").open("wb") as stream:
            stream.write(ints.tobytes())
            stream.write(reals.tobytes())


def _write_reduced(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "\n".join(rows) + "\n")


def test_gempicx_units() -> None:
    units = GempicxUnits(length=2.0, time=4.0, potential=6.0)
    assert units.velocity_scale == 0.5
    assert units.electric_field_scale == 3.0
    assert GempicxUnits(velocity=5.0, electric_field=7.0).velocity_scale == 5.0
    assert GempicxUnits(velocity=5.0, electric_field=7.0).electric_field_scale == 7.0
    with pytest.raises(ValueError, match="length"):
        GempicxUnits(length=0.0)
    with pytest.raises(ValueError, match="time"):
        GempicxUnits(time=0.0)


def test_read_gempicx_fields_maps_names_coordinates_and_units(tmp_path: Path) -> None:
    path = tmp_path / "plt_field000001"
    x = np.arange(8.0)
    y = np.arange(6.0)
    X, Y = np.meshgrid(x, y, indexing="ij")
    arrays = {
        "rho": 2.0 + X + 0.5 * Y,
        "Ex": 1.0 + 0.1 * X,
        "Ey": 2.0 + 0.2 * Y,
        "Bz": 3.0 + 0.3 * X * Y,
        "phi": 4.0 + 0.4 * X,
        "custom-field": X - Y,
    }
    _write_field_plotfile(
        path,
        arrays,
        prob_lo=(0.0, -1.0),
        prob_hi=(2.0, 2.0),
        time=0.25,
        split=2,
    )
    (path / "gempic_job_info").write_text(
        'Particle.ions.mass = 1.0\nFunction.Ex = "1.0"\n'
    )
    ds = read_gempicx_fields(path)
    assert plasma_data.validate(ds) == []
    assert list(ds.dims) == ["x", "y"]
    assert list(ds["x"].values) == pytest.approx(np.linspace(0.125, 1.875, 8))
    assert list(ds["y"].values) == pytest.approx(np.linspace(-0.75, 1.75, 6))
    assert ds["potential"].attrs["units"] == "V"
    assert ds["potential"].attrs["gempicx_name"] == "phi"
    assert ds["e_field_x"].attrs["units"] == "V/m"
    assert ds["e_field_y"].attrs["units"] == "V/m"
    assert ds["b_field_z"].attrs["units"] == "T"
    assert ds["charge_density"].attrs["units"] == "C/m^3"
    assert ds["custom_field"].attrs["units"] == "1"
    xr.testing.assert_allclose(
        ds["potential"],
        xr.DataArray(
            arrays["phi"] * 1.0,
            dims=("x", "y"),
            coords={"x": ds["x"], "y": ds["y"]},
            attrs=ds["potential"].attrs,
        ),
    )
    assert ds.attrs["time"] == pytest.approx(0.25)
    assert ds.attrs["code"] == "gempicx"
    assert "Function.Ex" in ds.attrs["parameters"]

    units = GempicxUnits(
        length=2.0,
        time=3.0,
        potential=5.0,
        velocity=7.0,
        weight=11.0,
        charge_density=13.0,
        energy=17.0,
        momentum=19.0,
        mass=23.0,
        charge=29.0,
    )
    scaled = read_gempicx_fields(path, centered="node", units=units)
    assert scaled["x"].values[0] == pytest.approx(0.0)
    assert scaled["x"].values[-1] == pytest.approx(1.75 * 2.0)
    assert scaled["potential"].values[0, 0] == pytest.approx(4.0 * 5.0)
    assert scaled["e_field_x"].values[0, 0] == pytest.approx(1.0 * 5.0 / 2.0)
    assert scaled["charge_density"].values[0, 0] == pytest.approx(2.0 * 13.0)
    assert scaled.attrs["time"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="centered"):
        read_gempicx_fields(path, centered="edges")


def test_read_gempicx_fields_errors(tmp_path: Path) -> None:
    with pytest.raises(FormatError):
        read_gempicx_fields(tmp_path / "missing")
    path = tmp_path / "plt"
    _write_field_plotfile(path, {"phi": np.zeros((2, 2))})
    (path / "Header").write_text("not a plotfile\n")
    with pytest.raises(FormatError, match="not an AMReX plotfile Header"):
        read_gempicx_fields(path)
    (path / "Header").write_text(
        "HyperCLaw-V1.1\n1\nphi\n1\n0\n1\n0\n1\n\n0\n1\n0\n0\n0 1 0\n1\n0 1\nLevel_0/Cell\n"
    )
    with pytest.raises(FormatError, match="single-level"):
        read_gempicx_fields(path)
    # bad VisMF header version
    header_path = path / "Level_0" / "Cell_H"
    original = header_path.read_text()
    header_path.write_text("2\n" + original.split("\n", 1)[1])
    (path / "Header").write_text(
        "HyperCLaw-V1.1\n1\nphi\n1\n0\n0\n0\n1\n\n((0) (1) (0))\n1\n0.5\n0\n0\n0 1 0\n1\n0 1\nLevel_0/Cell\n"
    )
    with pytest.raises(FormatError, match="version 2"):
        read_gempicx_fields(path)
    header_path.write_text(original)
    # particle plotfile rejected by the field reader
    particle = tmp_path / "plt_part000000"
    _write_particle_plotfile(
        particle,
        {
            "ions": {
                "positions": np.array([[0.1]]),
                "velocities": np.zeros((3, 1)),
                "weights": np.ones(1),
            }
        },
    )
    with pytest.raises(FormatError, match="particle plotfile"):
        read_gempicx_fields(particle)


def test_read_gempicx_particles_species_padding_and_units(tmp_path: Path) -> None:
    plotfile = tmp_path / "plt_part000000"
    electrons = {
        "positions": np.array([[0.1, 0.2]]),
        "velocities": np.array([[1.0, 2.0], [0.5, -0.5], [0.0, 0.25]]),
        "weights": np.array([0.01, 0.02]),
        "ids": np.array([10, 20]),
    }
    ions = {
        "positions": np.array([[0.3]]),
        "velocities": np.array([[0.1], [0.2], [0.3]]),
        "weights": np.array([0.5]),
        "ids": np.array([7]),
    }
    _write_particle_plotfile(plotfile, {"electrons": electrons, "ions": ions}, time=0.4)
    (plotfile / "gempic_job_info").write_text(
        "Particle.electrons.mass = 2.0\n"
        "Particle.electrons.charge = -3.0\n"
        "Particle.ions.mass = 4.0\n"
        "Particle.ions.charge = 5.0\n"
    )
    ds = read_gempicx_particles(plotfile)
    assert plasma_data.validate(ds) == []
    assert list(ds["species"].values) == ["electrons", "ions"]
    assert ds.sizes["sample"] == 2
    assert ds.attrs["mass"] == [2.0, 4.0]
    assert ds.attrs["charge"] == [-3.0, 5.0]
    assert ds.attrs["time"] == pytest.approx(0.4)
    assert ds["sample_id"].values[0].tolist() == [10, 20]
    assert ds["sample_id"].values[1].tolist() == [7, -1]
    assert ds["sample_x"].values[0].tolist() == pytest.approx([0.1, 0.2])
    assert ds["sample_x"].values[1, 0] == pytest.approx(0.3)
    assert np.isnan(ds["sample_x"].values[1, 1])
    assert ds["sample_vx"].values[0].tolist() == pytest.approx([1.0, 2.0])
    assert ds["sample_vy"].values[0].tolist() == pytest.approx([0.5, -0.5])
    assert ds["sample_vz"].values[0].tolist() == pytest.approx([0.0, 0.25])
    assert ds["sample_weight"].values[1, 0] == pytest.approx(0.5)
    assert np.isnan(ds["sample_weight"].values[1, 1])

    only_ions = read_gempicx_particles(
        plotfile / "ions",
        units=GempicxUnits(length=2.0, time=4.0, weight=0.5, mass=3.0, charge=7.0),
    )
    assert only_ions["species"].values.tolist() == ["ions"]
    assert only_ions["sample_x"].values[0] == pytest.approx(0.6)
    assert only_ions["sample_vx"].values[0] == pytest.approx(0.05)
    assert only_ions["sample_weight"].values[0] == pytest.approx(0.25)
    assert only_ions.attrs["mass"] == [12.0]
    assert only_ions.attrs["charge"] == [35.0]

    selected = read_gempicx_particles(
        plotfile, species=["ions"], mass={"ions": 9.0}, charge=8.0, num_samples=3
    )
    assert selected["species"].values.tolist() == ["ions"]
    assert selected.sizes["sample"] == 3
    assert selected.attrs["mass"] == [9.0]
    assert selected.attrs["charge"] == [8.0]
    assert selected["sample_id"].values[0].tolist() == [7, -1, -1]
    with pytest.raises(FormatError, match="no particle species"):
        read_gempicx_particles(plotfile, species=["muons"])
    with pytest.raises(ValueError, match="2 values"):
        read_gempicx_particles(plotfile, mass=[1.0, 2.0, 3.0])

    # a plotfile without job info has NaN masses and no time
    bare = tmp_path / "bare"
    _write_particle_plotfile(bare, {"ions": ions})
    (bare / "gempic_job_info").unlink(missing_ok=True)
    no_info = read_gempicx_particles(bare)
    assert np.isnan(no_info.attrs["mass"][0])
    assert no_info.attrs["time"] == 0.0


def test_read_gempicx_particles_errors(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FormatError, match="not a GEMPICX particle plotfile"):
        read_gempicx_particles(empty)
    plot = tmp_path / "bad"
    _write_particle_plotfile(
        plot,
        {
            "ions": {
                "positions": np.array([[0.1]]),
                "velocities": np.zeros((3, 1)),
                "weights": np.ones(1),
            }
        },
    )
    (plot / "ions" / "Header").write_text("bad\n")
    with pytest.raises(FormatError, match="cannot parse the particle header"):
        read_gempicx_particles(plot)
    (plot / "ions" / "Header").write_text(
        "Version_Two_Dot_Zero_double\n9\n0\n0\n1\n1\n1\n2\n0\n1\n0 1 0\n"
    )
    with pytest.raises(FormatError, match="unknown AMReX spacedim"):
        read_gempicx_particles(plot)


def test_read_gempicx_reduced(tmp_path: Path) -> None:
    path = tmp_path / "Part.txt"
    _write_reduced(
        path,
        "#[1]step() [2]time(s) [3]PX(Ns) [4]PY(Ns) [5]PZ(Ns) [6]KE(J) [7]Mystery(kg)",
        ["0 0.0 1.0 2.0 3.0 4.0 5.0", "1 0.5 6.0 7.0 8.0 9.0 10.0"],
    )
    ds = read_gempicx_reduced(path)
    assert plasma_data.validate(ds) == []
    assert list(ds["t"].values) == pytest.approx([0.0, 0.5])
    assert ds["step"].values.tolist() == [0.0, 1.0]
    assert ds["step"].attrs["units"] == "1"
    assert ds["momentum_x"].attrs["units"] == "Ns"
    assert ds["kinetic_energy"].attrs["units"] == "J"
    assert ds["Mystery"].attrs["units"] == "kg"
    assert ds["Mystery"].values.tolist() == [5.0, 10.0]
    units = GempicxUnits(time=2.0, energy=3.0, momentum=4.0)
    scaled = read_gempicx_reduced(path, units=units)
    assert scaled["t"].values.tolist() == pytest.approx([0.0, 1.0])
    assert scaled["momentum_x"].values.tolist() == pytest.approx([4.0, 24.0])
    assert scaled["kinetic_energy"].values.tolist() == pytest.approx([12.0, 27.0])

    # known column names and collisions
    other = tmp_path / "other.txt"
    _write_reduced(
        other,
        "#[1]step() [2]time(s) [3]Ex^2/2(J) [4]Ey^2/2(J) [5]Ex^2/2(J) [6]a/b(m)",
        ["0 0.0 1 2 3 4"],
    )
    names = read_gempicx_reduced(other).data_vars
    assert "electric_field_energy_x" in names
    assert "electric_field_energy_y" in names
    assert "a_b" in names
    assert any(name.startswith("electric_field_energy_x_") for name in names)

    missing = tmp_path / "missing.txt"
    missing.write_text("no header\n")
    with pytest.raises(FormatError, match="no reduced-diagnostics header"):
        read_gempicx_reduced(missing)
    no_data = tmp_path / "no_data.txt"
    no_data.write_text("#[1]step() [2]time(s)\n")
    with pytest.raises(FormatError, match="no data rows"):
        read_gempicx_reduced(no_data)
    bad_header = tmp_path / "bad_header.txt"
    bad_header.write_text("#[1]step() [x]oops\n0 1\n")
    with pytest.raises(FormatError, match="cannot parse"):
        read_gempicx_reduced(bad_header)
    bad_columns = tmp_path / "bad_columns.txt"
    bad_columns.write_text("#[1]step() [2]other(s)\n0 1\n")
    with pytest.raises(FormatError, match="step and time"):
        read_gempicx_reduced(bad_columns)
    bad_row = tmp_path / "bad_row.txt"
    bad_row.write_text("#[1]step() [2]time(s) [3]KE(J)\n0 0\n")
    with pytest.raises(FormatError, match="2 values"):
        read_gempicx_reduced(bad_row)


def test_gempicx_output_and_run(tmp_path: Path) -> None:
    root = tmp_path / "run"
    full = root / "FullDiagnostics"
    fields = {"phi": np.arange(4.0), "Ex": np.ones(4)}
    _write_field_plotfile(full / "plt_field000000", fields, time=0.0)
    _write_field_plotfile(full / "plt_field000001", fields, time=0.5)
    ions = {
        "positions": np.array([[0.1, 0.2, 0.3]]),
        "velocities": np.ones((3, 3)),
        "weights": np.full(3, 0.1),
    }
    _write_particle_plotfile(
        full / "plt_part000000",
        {"ions": ions},
        time=0.0,
        prob_lo=(0.0,),
        prob_hi=(1.0,),
    )
    _write_particle_plotfile(
        full / "plt_part000001",
        {"ions": ions},
        time=0.5,
        prob_lo=(0.0,),
        prob_hi=(1.0,),
    )
    reduced = root / "ReducedDiagnostics"
    _write_reduced(
        reduced / "Elec.txt",
        "#[1]step() [2]time(s) [3]Ex^2/2(J)",
        ["0 0.0 1.0", "1 0.5 2.0"],
    )
    _write_reduced(
        reduced / "Other.txt",
        "#[1]step() [2]time(s) [3]Ex^2/2(J) [4]KE(J)",
        ["0 0.0 3.0 4.0", "1 0.5 6.0 8.0"],
    )
    (reduced / "notes.txt").write_text("not a diagnostic\n")
    (full / "plt_field000001" / "gempic_job_info").write_text(
        "Particle.ions.mass = 1.0\nParticle.ions.charge = 1.0\n"
    )

    out = GempicxOutput(root)
    keys = out.keys()
    assert "potential" in keys and "electric_field_energy_x" in keys
    assert "step" not in keys
    assert out._read("potential").dims == ("t", "x")
    with pytest.raises(KeyError):
        out._read("missing")
    scalars = out.scalars
    assert "kinetic_energy" in scalars
    ds = out.dataset()
    assert plasma_data.validate(ds) == []
    assert list(ds["t"].values) == pytest.approx([0.0, 0.5])
    assert ds["potential"].dims == ("t", "x")
    assert "sample_x" in ds
    assert ds["sample_id"].values.tolist() == [[[1, 2, 3]], [[1, 2, 3]]]
    run = read_gempicx_run(root)
    assert plasma_data.validate(run) == []
    xr.testing.assert_allclose(run["potential"], ds["potential"])
    with pytest.raises(FormatError, match="is not a directory"):
        GempicxOutput(tmp_path / "missing")

    # a snapshot with an extra field is joined with NaN, and a run with reduced only works
    extra = {"phi": np.arange(4.0)}
    _write_field_plotfile(full / "plt_field000002", extra, time=1.0)
    out2 = read_gempicx_run(root)
    assert out2["potential"].shape == (3, 4)
    assert np.isnan(out2["e_field_x"].isel(t=2)).all()

    reduced_only = tmp_path / "reduced_only"
    _write_reduced(
        reduced_only / "ReducedDiagnostics" / "Part.txt",
        "#[1]step() [2]time(s) [3]KE(J)",
        ["0 0.0 1.0"],
    )
    plain = read_gempicx_run(reduced_only)
    assert plasma_data.validate(plain) == []
    assert "kinetic_energy" in plain


def test_gempicx_output_samples_with_missing_id_and_species(tmp_path: Path) -> None:
    root = tmp_path / "run"
    full = root / "FullDiagnostics"
    _write_field_plotfile(full / "plt_field000000", {"phi": np.zeros((2, 2))})
    _write_particle_plotfile(
        full / "plt_part000000",
        {
            "ions": {
                "positions": np.array([[0.1, 0.2]]),
                "velocities": np.zeros((3, 2)),
                "weights": np.ones(2),
            }
        },
        prob_lo=(0.0,),
        prob_hi=(1.0,),
        time=0.0,
    )
    _write_particle_plotfile(
        full / "plt_part000001",
        {
            "electrons": {
                "positions": np.array([[0.3]]),
                "velocities": np.zeros((3, 1)),
                "weights": np.ones(1),
            }
        },
        prob_lo=(0.0,),
        prob_hi=(1.0,),
        time=1.0,
    )
    out = GempicxOutput(root)
    samples = out._format_samples()
    assert samples is not None
    assert set(samples["species"].values.tolist()) == {"ions", "electrons"}
    ids = samples["sample_id"].values
    assert np.any(ids == -1)
    assert set(out.attrs["species"]) == {"ions", "electrons"}
    assert plasma_data.validate(out.dataset()) == []

    # one snapshot without a reduced file still reads its fields
    plain = tmp_path / "plain"
    _write_field_plotfile(plain / "plt_field000000", {"phi": np.zeros((2, 2))})
    assert "potential" in read_gempicx_run(plain)


def test_gempicx_parsing_helpers_and_reduced_units(tmp_path: Path) -> None:
    from plasma_data.gempicx import _real_dtype, _sanitize, _TextReader

    assert _real_dtype(
        ([64, 11, 52, 0, 1, 12, 0, 1023], [1, 2, 3, 4, 5, 6, 7, 8])
    ) == np.dtype(">f8")
    with pytest.raises(FormatError, match="real format"):
        _real_dtype(([16, 5, 10, 0, 1, 4, 0, 31], [1, 2]))
    with pytest.raises(FormatError, match="byte order"):
        _real_dtype(([64, 11, 52, 0, 1, 12, 0, 1023], [1, 2, 3, 4, 5, 6, 7, 9]))
    assert _sanitize("") == "variable"
    assert _sanitize("1a-b") == "v_1a_b"

    reader = _TextReader("")
    with pytest.raises(FormatError, match="expected"):
        reader.expect("(")
    with pytest.raises(FormatError, match="expected a word"):
        reader.word()
    with pytest.raises(FormatError, match="expected an integer"):
        _TextReader("abc").integer()
    with pytest.raises(FormatError, match="integers"):
        _TextReader("(1 2)").int_vector(2)
    reader = _TextReader("(1,2)")
    assert reader.int_vector(2) == (1, 2)
    reader = _TextReader("(1,2)")
    assert reader.peek() == "("
    reader.expect("(")
    assert reader.integer() == 1

    path = tmp_path / "mixed.txt"
    _write_reduced(
        path,
        "#[1]step() [2]time(s) [3]X(s) [4]Y(m) [5]Z(m/s) [6]Ex^2/2(J) [7]Ex^2/2(J) [8]Ex^2/2(J)",
        ["0 0.0 1 2 3 4 5 6"],
    )
    units = GempicxUnits(length=2.0, time=3.0, velocity=5.0, energy=7.0)
    ds = read_gempicx_reduced(path, units=units)
    assert ds["X"].values.tolist() == pytest.approx([3.0])
    assert ds["Y"].values.tolist() == pytest.approx([4.0])
    assert ds["Z"].values.tolist() == pytest.approx([15.0])
    assert ds["electric_field_energy_x"].values.tolist() == pytest.approx([28.0])
    names = [
        name for name in ds.data_vars if name.startswith("electric_field_energy_x_")
    ]
    assert len(names) == 2
    with pytest.raises(FormatError, match="cannot read"):
        read_gempicx_reduced(tmp_path / "absent.txt")
