r"""GEMPICX diagnostics in the shared layouts.

`GEMPICX <https://github.com/NMPPMaxPlanck/GEMPICX>`_ (AMReX and Kokkos, C++20)
writes its diagnostics in two formats of its own: full diagnostics as AMReX
plotfile directories (fields on the grid, or particle species) and reduced
diagnostics as whitespace-separated text tables with a commented header. This
module reads them as the xarray layouts of plasma-data:

- :func:`read_gempicx_fields` reads a field plotfile as one snapshot of the output
  layout (:mod:`plasma_data.output`), mapping GEMPICX's field names to the layout
  names: ``phi`` to ``potential``, ``Ex``, ``Ey``, ``Ez`` to ``e_field_x``,
  ``e_field_y``, ``e_field_z``, ``Bx``, ``By``, ``Bz`` to ``b_field_x``,
  ``b_field_y``, ``b_field_z``. Other GEMPICX fields are kept under their names
  (``rho`` is GEMPICX's charge density, not the layout's number density
  ``density``).
- :func:`read_gempicx_particles` reads the species directories of a particle
  plotfile as the marker samples of the layout (``sample_<x|y|z>``,
  ``sample_v<x|y|z>``, ``sample_weight``, ``sample_id`` over ``species`` and
  ``sample``). GEMPICX stores particle positions, velocities and weights in
  AMReX's pure SoA binary format; the names ``vx``, ``vy``, ``vz`` and
  ``weight`` give the components.
- :func:`read_gempicx_reduced` reads a reduced-diagnostics text file as scalar time
  series over ``t`` (the model's ``step``, ``time(s)`` and columns such as
  ``Ex^2/2(J)`` or ``PX(Ns)``), with units parsed from the header and friendly
  names for the known diagnostics.
- :class:`GempicxOutput` combines a run directory's field plotfiles, particle
  plotfiles and reduced diagnostics as a :class:`~plasma_data.run_output.RunOutput`
  whose :meth:`~plasma_data.run_output.RunOutput.dataset` is a whole run in the
  output layout; :func:`read_gempicx_run` is the one-line shortcut.

**Units.** GEMPICX works in the units written in its input file (often normalised:
``eps_0 = e = m_e = n_0 = 1``) and its output carries no unit labels. The readers
assume SI by default (scale 1). Pass :class:`GempicxUnits` with the SI value of one
code unit of each quantity to convert: e.g. ``GempicxUnits(length=L0, time=1 /
omega_pe, potential=e * n0 * L0**2 / eps_0, ...)``. Derived electric-field and
velocity scales default to ``potential / length`` and ``length / time``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scope_profiler as sp

from plasma_data._common import AXES, FormatError
from plasma_data._lazy import lazy_module
from plasma_data._profiling import PROFILE_TAGS
from plasma_data.output import FORMAT, marker_samples, provenance, validate
from plasma_data.run_output import RunOutput

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "GempicxOutput",
    "GempicxUnits",
    "read_gempicx_fields",
    "read_gempicx_particles",
    "read_gempicx_reduced",
    "read_gempicx_run",
]

#: GEMPICX field names mapped to the output layout's variables, with the SI units and
#: the :class:`GempicxUnits` scale that applies to each.
_FIELD_NAMES = {
    "phi": ("potential", "V", "potential"),
    "Ex": ("e_field_x", "V/m", "electric_field"),
    "Ey": ("e_field_y", "V/m", "electric_field"),
    "Ez": ("e_field_z", "V/m", "electric_field"),
    "Bx": ("b_field_x", "T", "magnetic_field"),
    "By": ("b_field_y", "T", "magnetic_field"),
    "Bz": ("b_field_z", "T", "magnetic_field"),
    "rho": ("rho", "C/m^3", "charge_density"),
    "divD": ("divD", "C/m^3", "charge_density"),
}

#: Known reduced-diagnostic columns mapped to friendly names and units.
_REDUCED_NAMES = {
    "Ex^2/2": ("electric_field_energy_x", "J"),
    "Ey^2/2": ("electric_field_energy_y", "J"),
    "Ez^2/2": ("electric_field_energy_z", "J"),
    "Bx^2/2": ("magnetic_field_energy_x", "J"),
    "By^2/2": ("magnetic_field_energy_y", "J"),
    "Bz^2/2": ("magnetic_field_energy_z", "J"),
    "JFieldTx^2/2": ("current_field_energy_x", "J"),
    "JFieldTy^2/2": ("current_field_energy_y", "J"),
    "JFieldTz^2/2": ("current_field_energy_z", "J"),
    "JFieldx^2/2": ("current_field_energy_x", "J"),
    "JFieldy^2/2": ("current_field_energy_y", "J"),
    "JFieldz^2/2": ("current_field_energy_z", "J"),
    "PX": ("momentum_x", "Ns"),
    "PY": ("momentum_y", "Ns"),
    "PZ": ("momentum_z", "Ns"),
    "KE": ("kinetic_energy", "J"),
    "KEW": ("kinetic_energy_weight", "J"),
    "KEP": ("kinetic_energy_particle", "J"),
    "GaussError": ("gauss_error", "1"),
    "divDNorm": ("div_d_norm", "1"),
    "rhoNorm": ("rho_norm", "1"),
}


@dataclass(frozen=True)
class GempicxUnits:
    """The SI value of one GEMPICX code unit of each quantity.

    GEMPICX's input file fixes its units (often normalised units with
    ``eps_0 = e = m_e = n_0 = 1``); none are stored in its diagnostics. The
    defaults are 1, which reads SI runs as they are. An attribute set to
    ``None`` is derived from the others.

    Parameters
    ----------
    length : float
        Metres per code length.
    time : float
        Seconds per code time.
    velocity : float, optional
        Metres per second per code velocity; default ``length / time``.
    weight : float
        Physical particles per code marker weight.
    potential : float
        Volts per code potential.
    electric_field : float, optional
        Volts per metre per code electric field; default ``potential / length``.
    magnetic_field : float
        Tesla per code magnetic field.
    charge_density : float
        Coulombs per cubic metre per code charge density.
    energy : float
        Joules per code energy (reduced diagnostics in J).
    momentum : float
        Newton-seconds per code momentum (reduced diagnostics in Ns).
    mass : float
        Kilograms per code mass (particle species masses in the job info).
    charge : float
        Coulombs per code charge (particle species charges in the job info).
    """

    length: float = 1.0
    time: float = 1.0
    velocity: float | None = None
    weight: float = 1.0
    potential: float = 1.0
    electric_field: float | None = None
    magnetic_field: float = 1.0
    charge_density: float = 1.0
    energy: float = 1.0
    momentum: float = 1.0
    mass: float = 1.0
    charge: float = 1.0

    def __post_init__(self) -> None:
        """Check that the scales are usable."""
        if self.length == 0.0:
            raise ValueError("length scale must not be zero")
        if self.time == 0.0:
            raise ValueError("time scale must not be zero")

    @property
    def velocity_scale(self) -> float:
        """Return the SI value of one code velocity."""
        return (
            self.length / self.time if self.velocity is None else float(self.velocity)
        )

    @property
    def electric_field_scale(self) -> float:
        """Return the SI value of one code electric field."""
        if self.electric_field is None:
            return self.potential / self.length
        return float(self.electric_field)


# ------------------------------------------------------------------------------- text


class _TextReader:
    """A small reader of the ASCII AMReX writes in its headers."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.index = 0

    def _skip(self) -> None:
        """Move past whitespace."""
        while self.index < len(self.text) and self.text[self.index].isspace():
            self.index += 1

    def peek(self) -> str:
        """Return the next non-whitespace character, or ``""`` at the end."""
        self._skip()
        return self.text[self.index] if self.index < len(self.text) else ""

    def expect(self, char: str) -> None:
        """Consume the character ``char`` or raise."""
        self._skip()
        if self.peek() != char:
            raise FormatError(f"expected {char!r} in AMReX header at {self.index}")
        self.index += 1

    def word(self) -> str:
        """Return the next whitespace-separated word."""
        self._skip()
        start = self.index
        while self.index < len(self.text) and not self.text[self.index].isspace():
            self.index += 1
        if start == self.index:
            raise FormatError(f"expected a word in AMReX header at {self.index}")
        return self.text[start : self.index]

    def integer(self) -> int:
        """Return the next integer, which may touch parentheses or commas."""
        self._skip()
        start = self.index
        if self.index < len(self.text) and self.text[self.index] in "+-":
            self.index += 1
        while self.index < len(self.text) and self.text[self.index].isdigit():
            self.index += 1
        if start == self.index or not self.text[start : self.index].lstrip("+-"):
            raise FormatError(f"expected an integer in AMReX header at {start}")
        return int(self.text[start : self.index])

    def int_vector(self, dim: int) -> tuple[int, ...]:
        """Return an AMReX IntVect ``(a,b,c)`` (or ``(a)`` in 1D)."""
        self.expect("(")
        values = []
        for k in range(dim):
            values.append(self.integer())
            if k + 1 < dim:
                if self.peek() != ",":
                    raise FormatError(f"expected {dim} integers in IntVect")
                self.index += 1
        self.expect(")")
        return tuple(values)

    def box(self, dim: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return ``(small_end, big_end)`` of an AMReX Box."""
        self.expect("(")
        small = self.int_vector(dim)
        big = self.int_vector(dim)
        self.int_vector(dim)  # the IndexType is cell-centred for plotfile boxes
        self.expect(")")
        return small, big


def _read_putarray(reader: _TextReader) -> list[int]:
    """Read ``(n, (values))``, the array format of RealDescriptor."""
    reader.expect("(")
    size = reader.integer()
    reader.expect(",")
    reader.expect("(")
    values = [reader.integer() for _ in range(size)]
    reader.expect(")")
    reader.expect(")")
    return values


def _read_real_descriptor(reader: _TextReader) -> tuple[list[int], list[int]]:
    """Read the real-format and byte-order arrays of a RealDescriptor."""
    reader.expect("(")
    fmt = _read_putarray(reader)
    reader.expect(",")
    order = _read_putarray(reader)
    reader.expect(")")
    return fmt, order


def _read_box_array(
    reader: _TextReader, dim: int
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Read a BoxArray ``(size hash (box) ...)``."""
    reader.expect("(")
    count = reader.integer()
    reader.integer()  # the hash value, unused
    boxes = [reader.box(dim) for _ in range(count)]
    reader.expect(")")
    return boxes


def _real_dtype(descriptor: tuple[list[int], list[int]]) -> np.dtype:
    """Return the numpy dtype of a standard IEEE RealDescriptor."""
    fmt, order = descriptor
    bits = int(fmt[0])
    expected = (bits, 8 if bits == 32 else 11, 23 if bits == 32 else 52)
    if bits not in (32, 64) or fmt[:3] != list(expected):
        raise FormatError(f"unsupported AMReX real format {fmt}")
    if order == list(range(len(order), 0, -1)):
        return np.dtype(f"<f{bits // 8}")
    if order == list(range(1, len(order) + 1)):
        return np.dtype(f">f{bits // 8}")
    raise FormatError(f"unsupported AMReX byte order {order}")


@dataclass(frozen=True)
class _PlotHeader:
    """The parts of an AMReX plotfile ``Header`` needed to read it."""

    varnames: tuple[str, ...]
    spacedim: int
    time: float
    prob_lo: tuple[float, ...]
    prob_hi: tuple[float, ...]
    cell_size: tuple[float, ...]
    level_prefix: str


def _read_plot_header(path: Path) -> _PlotHeader:
    """Read the single-level AMReX plotfile header at ``path``."""
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise FormatError(f"cannot read the plotfile header {path}: {error}") from error
    if len(lines) < 10:
        raise FormatError(f"{path} is not an AMReX plotfile Header (too short)")
    version = lines[0].strip()
    if not version.startswith(("HyperCLaw", "AMReX")):
        raise FormatError(f"{path}: unknown AMReX plotfile version {version!r}")
    try:
        ncomp = int(lines[1])
        varnames = tuple(line.strip() for line in lines[2 : 2 + ncomp])
        if len(varnames) != ncomp:
            raise ValueError("too few variable names")
        index = 2 + ncomp
        spacedim = int(lines[index])
        time = float(lines[index + 1])
        finest = int(lines[index + 2])
        index += 3
        prob_lo = tuple(float(v) for v in lines[index].split())
        prob_hi = tuple(float(v) for v in lines[index + 1].split())
        index += 2
        index += 1  # refinement ratios (an empty line for one level)
        index += 1  # domain boxes
        index += 1  # level steps
        if finest != 0:
            raise ValueError("only single-level plotfiles are supported")
        if not 1 <= spacedim <= 3:
            raise ValueError(f"spacedim is {spacedim}, expected 1, 2 or 3")
        cell_size = tuple(float(v) for v in lines[index].split())
        index += 1
        index += 1  # coordinate system
        index += 1  # the "0" AMReX writes after the coordinate system
        if len(prob_lo) != spacedim or len(prob_hi) != spacedim:
            raise ValueError("prob_lo and prob_hi do not match spacedim")
        if len(cell_size) != spacedim:
            raise ValueError("cell size does not match spacedim")
        # level block: level, number of boxes, time; level steps; one lo/hi line per
        # box and dimension; then the level and field prefix (Level_0/Cell)
        parts = lines[index].split()
        nboxes = int(parts[1])
        index += 2  # skip the level step line
        index += nboxes * spacedim
        level_prefix = lines[index].strip()
    except (IndexError, ValueError) as error:
        raise FormatError(
            f"cannot parse the plotfile Header {path}: {error}"
        ) from error
    return _PlotHeader(
        varnames=varnames,
        spacedim=spacedim,
        time=time,
        prob_lo=prob_lo,
        prob_hi=prob_hi,
        cell_size=cell_size,
        level_prefix=level_prefix,
    )


def _read_vismf_header(
    path: Path, spacedim: int
) -> tuple[list[tuple[tuple[int, ...], tuple[int, ...]]], list[tuple[str, int]]]:
    """Read the BoxArray and FabOnDisk list of an AMReX VisMF ``*_H`` file."""
    try:
        text = path.read_text()
    except OSError as error:
        raise FormatError(f"cannot read the VisMF header {path}: {error}") from error
    reader = _TextReader(text)
    try:
        version = reader.integer()
        if version != 1:
            raise FormatError(
                f"{path}: VisMF header version {version} is not supported (expected 1)"
            )
        reader.integer()  # how (OneFilePerCPU or NFiles)
        reader.integer()  # number of components
        if reader.peek() == "(":
            reader.int_vector(3)
        else:
            reader.integer()  # ghost width
        boxes = _read_box_array(reader, spacedim)
        count = reader.integer()
        fabs = []
        for _ in range(count):
            token = reader.word()
            if token != "FabOnDisk:":
                raise ValueError(f"expected FabOnDisk:, got {token!r}")
            name = reader.word()
            offset = reader.integer()
            fabs.append((name, offset))
    except (ValueError, FormatError) as error:
        raise FormatError(f"cannot parse the VisMF header {path}: {error}") from error
    if len(boxes) != len(fabs):
        raise FormatError(
            f"{path}: {len(boxes)} boxes but {len(fabs)} FabOnDisk entries"
        )
    return boxes, fabs


def _read_fab(
    path: Path,
    offset: int,
    spacedim: int,
    expected: tuple[tuple[int, ...], tuple[int, ...]],
) -> np.ndarray:
    """Read one FArrayBox from ``path`` at ``offset`` as components times box shape."""
    with path.open("rb") as stream:
        stream.seek(offset)
        header = stream.readline().decode("ascii")
        reader = _TextReader(header)
        try:
            if reader.word() != "FAB":
                raise ValueError("missing FAB marker")
            descriptor = _read_real_descriptor(reader)
            box = reader.box(spacedim)
            ncomp = reader.integer()
        except (ValueError, FormatError) as error:
            raise FormatError(
                f"cannot parse the FAB header in {path}: {error}"
            ) from error
        if box != expected:
            raise FormatError(
                f"{path}: FAB box {box} differs from the VisMF box {expected}"
            )
        dtype = _real_dtype(descriptor)
        small, big = box
        shape = tuple(hi - lo + 1 for lo, hi in zip(small, big, strict=True))
        npoints = int(np.prod(shape))
        values = np.fromfile(stream, dtype=dtype, count=ncomp * npoints)
        if values.size != ncomp * npoints:
            raise FormatError(
                f"{path}: the FAB at offset {offset} is shorter than its box"
            )
    return np.stack(
        [
            values[c * npoints : (c + 1) * npoints]
            .astype(float, copy=False)
            .reshape(shape, order="F")
            for c in range(ncomp)
        ]
    )


def _sanitize(name: str) -> str:
    """Return ``name`` as an identifier-like xarray/netCDF variable name."""
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.strip())
    if not cleaned:
        cleaned = "variable"
    if cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    return cleaned


def _job_info(path: Path) -> str:
    """Return the ``gempic_job_info`` text next to ``path`` or in its parents, else ``""``."""
    for directory in (path, *path.parents):
        candidate = directory / "gempic_job_info"
        if candidate.is_file():
            return candidate.read_text()
    return ""


def _parameters(text: str) -> dict[str, str]:
    """Parse ``key = value`` lines of a ``gempic_job_info`` into strings."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(" = ")
        if sep and key and " " not in key:
            result[key.strip()] = value.strip().strip('"')
    return result


def _is_particle_plotfile(path: Path) -> bool:
    """Whether the plotfile directory holds particle species."""
    return any(
        child.is_dir() and (child / "Level_0" / "Particle_H").is_file()
        for child in path.iterdir()
    )


@sp.profile("plasma_data.read_gempicx_fields", tags=PROFILE_TAGS)
def read_gempicx_fields(
    path: str | Path,
    *,
    centered: str = "cell",
    units: GempicxUnits | None = None,
) -> xr.Dataset:
    """Read a GEMPICX field plotfile as one snapshot of the output layout.

    Parameters
    ----------
    path : str or Path
        The plotfile directory, e.g. ``FullDiagnostics/plt_field000000``.
    centered : {"cell", "node"}
        Where the field values live: cell centres (the ``CellCenter`` output
        processor, GEMPICX's usual field diagnostics) or nodes (``Raw`` output).
    units : GempicxUnits, optional
        The SI scales of GEMPICX's code units; default SI, scale 1.

    Returns
    -------
    xarray.Dataset
        The fields on ``(x[, y[, z]])`` with their layout names, SI units, coordinates
        and provenance; ``attrs["time"]`` is the snapshot time in s.

    Raises
    ------
    FormatError
        When the directory is not a field plotfile or its format is not supported.
    """
    units = units or GempicxUnits()
    path = Path(path)
    header = _read_plot_header(path / "Header")
    if _is_particle_plotfile(path):
        raise FormatError(f"{path} is a particle plotfile; use read_gempicx_particles")
    if centered not in ("cell", "node"):
        raise ValueError(f"centered must be 'cell' or 'node', not {centered!r}")
    prefix = Path(header.level_prefix)
    level_path = path / prefix.parent
    header_name = prefix.name + "_H"
    boxes, fabs = _read_vismf_header(level_path / header_name, header.spacedim)
    axes = AXES[: header.spacedim]
    small = tuple(min(box[0][d] for box in boxes) for d in range(header.spacedim))
    big = tuple(max(box[1][d] for box in boxes) for d in range(header.spacedim))
    shape = tuple(hi - lo + 1 for lo, hi in zip(small, big, strict=True))
    fields = np.full((len(header.varnames), *shape), np.nan)
    filled = np.zeros(shape, dtype=np.int16)
    for box, (name, offset) in zip(boxes, fabs, strict=True):
        data = _read_fab(level_path / name, offset, header.spacedim, box)
        if data.shape[0] != len(header.varnames):
            raise FormatError(
                f"{path}: {data.shape[0]} components in a FAB, "
                f"expected {len(header.varnames)}"
            )
        index = tuple(
            slice(lo - origin, hi - origin + 1)
            for lo, hi, origin in zip(box[0], box[1], small, strict=True)
        )
        fields[(slice(None), *index)] = data
        filled[index] += 1
    if np.any(filled != 1):
        raise FormatError(f"{path}: the plotfile boxes do not cover every cell once")
    coordinates = {}
    for d, dim in enumerate(axes):
        indices = np.arange(small[d], big[d] + 1, dtype=float)
        shift = 0.5 if centered == "cell" else 0.0
        values = header.prob_lo[d] + (indices + shift) * header.cell_size[d]
        coordinates[dim] = (dim, values * units.length, {"units": "m"})
    data_vars = {}
    for index, raw_name in enumerate(header.varnames):
        if raw_name in _FIELD_NAMES:
            name, unit, kind = _FIELD_NAMES[raw_name]
            if kind == "electric_field":
                scale = units.electric_field_scale
            else:
                scale = float(getattr(units, kind))
        else:
            name = _sanitize(raw_name)
            unit = "1"
            scale = 1.0
        if name in data_vars:
            name = f"{name}_{index}"
        data_vars[name] = (
            axes,
            fields[index] * scale,
            {"units": unit, "gempicx_name": raw_name},
        )
    job_info = _job_info(path)
    return xr.Dataset(
        data_vars,
        coords=coordinates,
        attrs={
            "Conventions": FORMAT,
            "frame": "cartesian",
            "time": header.time * units.time,
            **provenance("gempicx", parameters=job_info or None),
        },
    )


# ----------------------------------------------------------------------------- particles


@dataclass(frozen=True)
class _ParticleHeader:
    """The parts of an AMReX particle ``Header`` needed to read it."""

    spacedim: int
    real_names: tuple[str, ...]
    int_names: tuple[str, ...]
    precision: np.dtype
    particles: int
    grids: tuple[tuple[int, int, int, int], ...]


def _read_particle_header(path: Path) -> _ParticleHeader:
    """Read an AMReX pure-SoA particle plotfile header at ``path``."""
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise FormatError(f"cannot read the particle header {path}: {error}") from error
    try:
        version = lines[0].strip()
        if "_single" in version:
            precision = np.dtype("<f4")
        elif "_double" in version or "Version_One_Dot_Zero" in version:
            precision = np.dtype("<f8")
        else:
            raise ValueError(f"unknown particle version {version!r}")
        index = 1
        spacedim = int(lines[index])
        if not 1 <= spacedim <= 3:
            raise ValueError(f"unknown AMReX spacedim {spacedim}")
        index += 1
        n_real = int(lines[index])
        index += 1
        real_names = tuple(name.strip() for name in lines[index : index + n_real])
        index += n_real
        n_int = int(lines[index])
        index += 1
        int_names = tuple(name.strip() for name in lines[index : index + n_int])
        index += n_int
        index += 1  # checkpoint legacy flag
        particles = int(lines[index])
        index += 1
        index += 1  # maxnextid
        finest = int(lines[index])
        index += 1
        ngrids = [int(lines[index + lev]) for lev in range(finest + 1)]
        index += finest + 1
        grids = []
        for lev in range(finest + 1):
            for _ in range(ngrids[lev]):
                which, count, where = (int(v) for v in lines[index].split())
                index += 1
                if count > 0:
                    grids.append((lev, which, count, where))
    except (IndexError, ValueError) as error:
        raise FormatError(
            f"cannot parse the particle header {path}: {error}"
        ) from error
    return _ParticleHeader(
        spacedim=spacedim,
        real_names=real_names,
        int_names=int_names,
        precision=precision,
        particles=particles,
        grids=tuple(grids),
    )


def _read_species_particles(
    directory: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ids, positions, velocities and weights of one particle species."""
    header = _read_particle_header(directory / "Header")
    spacedim = header.spacedim
    int_chunk = 2 + len(header.int_names)
    real_chunk = spacedim + len(header.real_names)
    ids, positions, velocities, weights = [], [], [], []
    has_velocity = any(
        f"v{axis}" in {name.lower() for name in header.real_names} for axis in "xyz"
    )
    for lev, which, count, where in header.grids:
        data_path = directory / f"Level_{lev}" / f"DATA_{which:05d}"
        with data_path.open("rb") as stream:
            stream.seek(where)
            ints = np.fromfile(stream, dtype="<i4", count=count * int_chunk)
            reals = np.fromfile(
                stream, dtype=header.precision, count=count * real_chunk
            )
        if ints.size != count * int_chunk or reals.size != count * real_chunk:
            raise FormatError(
                f"{data_path}: a particle grid block is shorter than its count"
            )
        ints = ints.reshape(count, int_chunk)
        reals = reals.reshape(count, real_chunk).astype(float, copy=False)
        ids.append(ints[:, 0].astype(np.int64))
        positions.append(reals[:, :spacedim].T)
        extras = {
            name.lower(): reals[:, spacedim + k]
            for k, name in enumerate(header.real_names)
        }
        velocity = np.zeros((3 if has_velocity else 0, count))
        for k, axis in enumerate("xyz"):
            if f"v{axis}" in extras:
                velocity[k] = extras[f"v{axis}"]
        velocities.append(velocity)
        weights.append(extras.get("weight", np.ones(count)))
    if not ids:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((spacedim, 0)),
            np.zeros((3 if has_velocity else 0, 0)),
            np.zeros(0),
        )
    return (
        np.concatenate(ids),
        np.concatenate(positions, axis=1),
        np.concatenate(velocities, axis=1),
        np.concatenate(weights),
    )


def _particle_species_directories(path: Path) -> list[Path]:
    """Return the species directories of a particle plotfile or species directory."""
    if (path / "Level_0" / "Particle_H").is_file():
        return [path]
    return sorted(
        child
        for child in path.iterdir()
        if child.is_dir() and (child / "Level_0" / "Particle_H").is_file()
    )


def _species_values(
    value: Mapping[str, float] | float | Sequence[float] | None,
    names: Sequence[str],
    default: np.ndarray,
) -> np.ndarray:
    """Return one value per species from a scalar, sequence or mapping."""
    if value is None:
        return default
    if isinstance(value, Mapping):
        return np.array([float(value.get(name, np.nan)) for name in names])
    array = np.atleast_1d(np.asarray(value, dtype=float))
    if array.size == 1:
        return np.full(len(names), float(array[0]))
    if array.size != len(names):
        raise ValueError(
            f"expected {len(names)} values for the species, got {array.size}"
        )
    return array


@sp.profile("plasma_data.read_gempicx_particles", tags=PROFILE_TAGS)
def read_gempicx_particles(
    path: str | Path,
    *,
    species: Sequence[str] | None = None,
    units: GempicxUnits | None = None,
    mass: Mapping[str, float] | float | Sequence[float] | None = None,
    charge: Mapping[str, float] | float | Sequence[float] | None = None,
    num_samples: int | None = None,
) -> xr.Dataset:
    """Read GEMPICX particle plotfile species as marker samples of the layout.

    Parameters
    ----------
    path : str or Path
        A particle plotfile directory (e.g. ``FullDiagnostics/plt_part000000``) or
        one of its species directories.
    species : sequence of str, optional
        The species to read; default all in the plotfile.
    units : GempicxUnits, optional
        The SI scales of GEMPICX's code units; default SI, scale 1.
    mass, charge : mapping, float or sequence of float, optional
        SI mass (kg) and charge (C) per species, overriding the values of the
        plotfile's ``gempic_job_info`` scaled by ``units.mass`` and ``units.charge``.
    num_samples : int, optional
        The length of the ``sample`` dim (default the most markers of a species);
        shorter species are padded with ``sample_id = -1`` and NaN.

    Returns
    -------
    xarray.Dataset
        The marker samples on ``(species, sample)`` with ``mass`` and ``charge`` in
        the attributes, ``Conventions``, ``frame`` and provenance; when the parent
        plotfile has a ``Header``, ``attrs["time"]`` is its time in s.

    Raises
    ------
    FormatError
        When the directory has no particle species or its header is unsupported.
    """
    units = units or GempicxUnits()
    path = Path(path)
    directories = _particle_species_directories(path)
    if not directories:
        raise FormatError(f"{path} is not a GEMPICX particle plotfile")
    job_info = _job_info(path)
    params = _parameters(job_info)
    available = {directory.name for directory in directories}
    if species is not None:
        wanted = [str(name) for name in species]
        missing = [name for name in wanted if name not in available]
        if missing:
            raise FormatError(f"{path} has no particle species {missing}")
        directories = sorted(
            (directory for directory in directories if directory.name in wanted),
            key=lambda directory: wanted.index(directory.name),
        )
    names = [directory.name for directory in directories]
    raw = [_read_species_particles(directory) for directory in directories]
    size = max((weights.size for _, _, _, weights in raw), default=0)
    if num_samples is not None:
        size = int(num_samples)
    frames = []
    for name, (ids, positions, velocities, weights) in zip(names, raw, strict=True):
        frame = marker_samples(
            ids,
            positions * units.length,
            velocities * units.velocity_scale,
            weights * units.weight,
            num_samples=size,
        )
        frames.append(frame.expand_dims(species=[name]))
    dataset: Any = xr.concat(frames, dim="species", join="outer")
    defaults = np.full(len(names), np.nan)
    stored_mass = np.array(
        [
            float(params.get(f"Particle.{name}.mass", np.nan)) * units.mass
            for name in names
        ]
    )
    stored_charge = np.array(
        [
            float(params.get(f"Particle.{name}.charge", np.nan)) * units.charge
            for name in names
        ]
    )
    dataset.attrs.update(
        {
            "Conventions": FORMAT,
            "frame": "cartesian",
            "mass": _species_values(
                mass, names, stored_mass if job_info else defaults
            ).tolist(),
            "charge": _species_values(
                charge, names, stored_charge if job_info else defaults
            ).tolist(),
            **provenance("gempicx", parameters=job_info or None),
        }
    )
    root = path.parent if (path / "Level_0" / "Particle_H").is_file() else path
    header_path = root / "Header"
    if header_path.is_file():
        dataset.attrs["time"] = _read_plot_header(header_path).time * units.time
    return dataset


# ------------------------------------------------------------------------ reduced diagnostics


def _parse_reduced_header(line: str, path: Path) -> list[tuple[str, str]]:
    """Parse ``#[1]step() [2]time(s) ...`` into ``(name, unit)`` pairs."""
    columns = []
    for token in line.lstrip("#").split():
        match = re.fullmatch(r"\[(\d+)\](.+?)(?:\(([^()]*)\))?$", token)
        if match is None:
            raise FormatError(
                f"{path}: cannot parse the reduced-diagnostic column {token!r}"
            )
        name, unit = match.group(2), match.group(3)
        columns.append((name, unit or "1"))
    return columns


@sp.profile("plasma_data.read_gempicx_reduced", tags=PROFILE_TAGS)
def read_gempicx_reduced(
    path: str | Path, *, units: GempicxUnits | None = None
) -> xr.Dataset:
    """Read a GEMPICX reduced-diagnostics text file as scalar time series.

    Parameters
    ----------
    path : str or Path
        A reduced-diagnostics file, e.g. ``ReducedDiagnostics/Part.txt``.
    units : GempicxUnits, optional
        The SI scales of GEMPICX's code units; default SI, scale 1.

    Returns
    -------
    xarray.Dataset
        A ``t`` coordinate in s and one variable per column, named after the
        known GEMPICX diagnostics (``electric_field_energy_x``, ``momentum_x``,
        ``kinetic_energy``, ...) or the sanitized header name, over ``(t,)``.
        ``step`` is kept as a variable (units ``1``). The dataset carries
        ``Conventions``, ``frame`` and provenance.

    Raises
    ------
    FormatError
        When the file has no header, no ``step`` and ``time`` columns, or rows
        that do not match the header.
    """
    units = units or GempicxUnits()
    path = Path(path)
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise FormatError(
            f"cannot read the reduced-diagnostics file {path}: {error}"
        ) from error
    header_line = next((line for line in lines if line.startswith("#")), None)
    if header_line is None:
        raise FormatError(f"{path} has no reduced-diagnostics header")
    columns = _parse_reduced_header(header_line, path)
    names = [name for name, _ in columns]
    if len(names) < 2 or names[0] != "step" or names[1] != "time":
        raise FormatError(
            f"{path}: expected step and time columns first, got {names[:2]}"
        )
    rows = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values = [float(value) for value in stripped.split()]
        if len(values) != len(columns):
            raise FormatError(
                f"{path}: a row has {len(values)} values for {len(columns)} columns"
            )
        rows.append(values)
    if not rows:
        raise FormatError(f"{path} has no data rows")
    table = np.asarray(rows, dtype=float)
    times = table[:, 1] * units.time
    variables: dict[str, Any] = {
        "step": (("t",), table[:, 0], {"units": "1"}),
    }
    seen = {"step"}
    for k in range(2, len(columns)):
        raw_name, header_unit = columns[k]
        if raw_name in _REDUCED_NAMES:
            name, unit = _REDUCED_NAMES[raw_name]
        else:
            name = _sanitize(raw_name)
            unit = header_unit
        if name in seen:
            name = _sanitize(f"{name}_{raw_name}")
            suffix = 2
            while name in seen:
                name = _sanitize(f"{name}_{suffix}")
                suffix += 1
        seen.add(name)
        if unit == "J":
            scale = units.energy
        elif unit == "Ns":
            scale = units.momentum
        elif unit == "s":
            scale = units.time
        elif unit == "m":
            scale = units.length
        elif unit == "m/s":
            scale = units.velocity_scale
        else:
            scale = 1.0
        variables[name] = (
            ("t",),
            table[:, k] * scale,
            {"units": unit, "gempicx_name": raw_name},
        )
    return xr.Dataset(
        variables,
        coords={"t": ("t", times, {"units": "s"})},
        attrs={
            "Conventions": FORMAT,
            "frame": "cartesian",
            **provenance("gempicx", parameters=str(path)),
        },
    )


# ---------------------------------------------------------------------------------- runs


def _plotfile_time(path: Path, units: GempicxUnits) -> float:
    """Return the time of a plotfile directory in s."""
    return _read_plot_header(path / "Header").time * units.time


def _find_plotfiles(directory: Path) -> tuple[list[Path], list[Path]]:
    """Return the field and particle plotfile directories under ``directory``."""
    fields, particles = [], []
    for header in sorted(directory.rglob("Header")):
        path = header.parent
        if not (path / "Level_0" / "Cell_H").is_file():
            continue
        if _is_particle_plotfile(path):
            particles.append(path)
        else:
            fields.append(path)
    return fields, particles


def _pad_sample_dimension(dataset: xr.Dataset, size: int) -> xr.Dataset:
    """Return ``dataset`` with its ``sample`` dimension padded to ``size``."""
    if dataset.sizes["sample"] == size:
        return dataset
    data_vars = {}
    for name, variable in dataset.data_vars.items():
        dims = tuple(str(dim) for dim in variable.dims)
        values = np.asarray(variable.values)
        if "sample" in dims:
            axis = dims.index("sample")
            padding = [(0, 0)] * values.ndim
            padding[axis] = (0, size - values.shape[axis])
            if name == "sample_id":
                values = np.pad(values, padding, mode="constant", constant_values=-1)
            else:
                values = np.pad(
                    values.astype(float, copy=False),
                    padding,
                    mode="constant",
                    constant_values=np.nan,
                )
        data_vars[name] = (dims, values, dict(variable.attrs))
    return xr.Dataset(data_vars, coords=dataset.coords, attrs=dict(dataset.attrs))


class GempicxOutput(RunOutput):
    """The diagnostics of one GEMPICX run directory in the shared output format.

    Parameters
    ----------
    directory : str or Path
        The run directory (the folder holding ``FullDiagnostics`` and
        ``ReducedDiagnostics``, or their parent wherever the plotfiles are).
    units : GempicxUnits, optional
        The SI scales of GEMPICX's code units; default SI, scale 1.

    Attributes
    ----------
    directory : Path
        The run directory.
    units : GempicxUnits
        The unit scales.
    """

    def __init__(
        self, directory: str | Path, *, units: GempicxUnits | None = None
    ) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FormatError(f"{self.directory} is not a directory")
        self.units = units or GempicxUnits()
        self._fields: dict[Path, xr.Dataset] | None = None
        self._particles: dict[Path, xr.Dataset] | None = None
        self._reduced: dict[str, xr.DataArray] | None = None
        self._field_paths, self._particle_paths = _find_plotfiles(self.directory)

    def _load_fields(self) -> dict[Path, xr.Dataset]:
        """Read every field plotfile once, sorted by time."""
        if self._fields is None:
            self._fields = {}
            for path in sorted(
                self._field_paths, key=lambda item: _plotfile_time(item, self.units)
            ):
                self._fields[path] = read_gempicx_fields(path, units=self.units)
        return self._fields

    def _load_particles(self) -> dict[Path, xr.Dataset]:
        """Read every particle plotfile once, sorted by time."""
        if self._particles is None:
            self._particles = {}
            for path in sorted(
                self._particle_paths, key=lambda item: _plotfile_time(item, self.units)
            ):
                self._particles[path] = read_gempicx_particles(path, units=self.units)
        return self._particles

    def _load_reduced(self) -> dict[str, xr.DataArray]:
        """Read every reduced-diagnostics text file once, resolving name clashes."""
        if self._reduced is None:
            self._reduced = {}
            for path in sorted(self.directory.rglob("*.txt")):
                try:
                    dataset = read_gempicx_reduced(path, units=self.units)
                except FormatError:
                    continue
                for name, variable in dataset.data_vars.items():
                    if name == "step":
                        continue
                    key = str(name)
                    if key in self._reduced:
                        key = _sanitize(f"{key}_{path.stem}")
                        suffix = 2
                        while key in self._reduced:
                            key = _sanitize(f"{key}_{suffix}")
                            suffix += 1
                    self._reduced[key] = variable.rename(key)
        return self._reduced

    def keys(self) -> tuple[str, ...]:
        """Return the products: the field variables and the reduced scalars."""
        names = set()
        for dataset in self._load_fields().values():
            names.update(str(name) for name in dataset.data_vars)
        names.update(self._load_reduced())
        return tuple(sorted(names))

    def _read(self, name: str) -> xr.DataArray:
        """Return the product ``name`` over time."""
        datasets = self._load_fields()
        if datasets:
            containing = [
                dataset[name]
                for dataset in datasets.values()
                if name in dataset.data_vars
            ]
            if containing:
                template = containing[0]
                times = np.array(
                    [dataset.attrs["time"] for dataset in datasets.values()]
                )
                coordinate = xr.DataArray(times, dims="t", name="t")
                arrays = []
                for dataset in datasets.values():
                    array = (
                        dataset[name]
                        if name in dataset.data_vars
                        else template * np.nan
                    )
                    arrays.append(array.expand_dims(t=[dataset.attrs["time"]]))
                result = xr.concat(arrays, dim=coordinate, join="outer")
                result = result.assign_coords(t=("t", times, {"units": "s"}))
                result.attrs = dict(template.attrs)
                return result
        reduced = self._load_reduced()
        if name in reduced:
            return reduced[name]
        raise KeyError(name)

    def _format_samples(self) -> xr.Dataset | None:
        """Return the particle snapshots over ``t``, ``species`` and ``sample``."""
        datasets = self._load_particles()
        if not datasets:
            return None
        times = np.array(
            [dataset.attrs.get("time", 0.0) for dataset in datasets.values()]
        )
        coordinate = xr.DataArray(times, dims="t", name="t")
        max_sample = max(dataset.sizes["sample"] for dataset in datasets.values())
        mass_map: dict[str, float] = {}
        charge_map: dict[str, float] = {}
        frames = []
        for dataset in datasets.values():
            names = [str(name) for name in dataset["species"].values]
            mass_map.update(
                zip(
                    names,
                    np.atleast_1d(dataset.attrs.get("mass", []))[: len(names)],
                    strict=False,
                )
            )
            charge_map.update(
                zip(
                    names,
                    np.atleast_1d(dataset.attrs.get("charge", []))[: len(names)],
                    strict=False,
                )
            )
            dataset = _pad_sample_dimension(dataset, max_sample)
            frame = dataset.expand_dims(t=[dataset.attrs.get("time", 0.0)])
            frame.attrs = {}
            frames.append(frame)
        combined = xr.concat(frames, dim=coordinate, join="outer")
        combined = combined.assign_coords(t=("t", times, {"units": "s"}))
        if "sample_id" in combined:
            ids = combined["sample_id"]
            combined["sample_id"] = ids.fillna(-1).astype(np.int64)
            combined["sample_id"].attrs = {"units": "1"}
        combined.attrs["mass"] = [
            float(mass_map.get(str(name), np.nan))
            for name in combined["species"].values
        ]
        combined.attrs["charge"] = [
            float(charge_map.get(str(name), np.nan))
            for name in combined["species"].values
        ]
        return combined

    @property
    def attrs(self) -> dict[str, Any]:
        """Return the run's frame, species masses and charges and provenance."""
        job_info = _job_info(self.directory)
        attrs: dict[str, Any] = {
            "frame": "cartesian",
            **provenance("gempicx", parameters=job_info or None),
        }
        samples = self._format_samples()
        if samples is not None:
            attrs["species"] = [str(name) for name in samples["species"].values]
            attrs["mass"] = np.atleast_1d(samples.attrs.get("mass", [])).tolist()
            attrs["charge"] = np.atleast_1d(samples.attrs.get("charge", [])).tolist()
        return attrs


@sp.profile("plasma_data.read_gempicx_run", tags=PROFILE_TAGS)
def read_gempicx_run(
    directory: str | Path, *, units: GempicxUnits | None = None
) -> xr.Dataset:
    """Read a GEMPICX run directory as one dataset in the output layout.

    Parameters
    ----------
    directory : str or Path
        The run directory holding the ``FullDiagnostics`` plotfiles and the
        ``ReducedDiagnostics`` text files.
    units : GempicxUnits, optional
        The SI scales of GEMPICX's code units; default SI, scale 1.

    Returns
    -------
    xarray.Dataset
        Fields and reduced scalars over ``t`` and the marker samples over
        ``(t, species, sample)``, with provenance.

    Raises
    ------
    FormatError
        When the directory does not exist or the run does not follow the format.
    """
    output = GempicxOutput(directory, units=units)
    dataset = output.dataset()
    problems = validate(dataset)
    if problems:
        raise FormatError(
            "the GEMPICX run does not follow the output format:\n- "
            + "\n- ".join(problems)
        )
    return dataset
