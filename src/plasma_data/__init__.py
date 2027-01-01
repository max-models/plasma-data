"""plasma-data: the output format and the field maps shared by the max-models codes.

- :mod:`plasma_data.output`: one ``xarray.Dataset`` layout for model output (fields,
  moments, marker samples, provenance), its validator and netCDF files;
- :mod:`plasma_data.compression`: fields, moments and marker trajectories stored with a
  largest error (``write(ds, path, compress=1e-3)``, :class:`~plasma_data.compression.Tolerance`);
- :mod:`plasma_data.stream`: :class:`~plasma_data.stream.OutputWriter`, output compressed and
  appended in blocks while a run goes;
- :mod:`plasma_data.run_output`: :class:`~plasma_data.run_output.RunOutput`, the output a code's run
  returns (``evaluate``, ``scalars``, ``dataset``, ``to_netcdf``), read the same way from
  every code, and :func:`~plasma_data.run_output.open_run`, which opens the folder of a run again;
- :mod:`plasma_data.units`: times and lengths with their unit when a run is read (``t="20 ns"``),
  and the accessor ``unit`` that gives a result in another one (the ``units`` extra);
- :mod:`plasma_data.scan`: parameter scans with any of these codes, one run at a time or several,
  as one Dataset over the parameters (:func:`~plasma_data.scan.run_scan`);
- :mod:`plasma_data.mapped_grid`: fields and markers on structured mapped grids such as
  flux coordinates or Struphy's logical unit cube (``max-models-mapped-grid-1.0``), with a
  builder, validator and netCDF files;
- :mod:`plasma_data.struphy`: convert Struphy's xarray products to and from the mapped-grid
  layout, accepted also through :func:`from_struphy` and :func:`to_struphy`;
- :mod:`plasma_data.gvec`: GVEC's evaluation Datasets read into the mapped-grid layout
  (:func:`~plasma_data.gvec.from_gvec`);
- :mod:`plasma_data.polarfeec`: PolarFEEC's evaluation Datasets read into the mapped-grid
  layout (:func:`~plasma_data.polarfeec.from_polarfeec`);
- :mod:`plasma_data.desc`: DESC's evaluation Datasets read into the mapped-grid layout
  (:func:`~plasma_data.desc.from_desc`);
- :mod:`plasma_data.field_map`: gridded external fields in the same coordinates and units,
  read, written and interpolated (:class:`~plasma_data.field_map.FieldMap`);
- :mod:`plasma_data.vtk`: gridded datasets, also mapped and refined ones, as files for ParaView
  (:func:`~plasma_data.vtk.write_vtk`);
- :mod:`plasma_data.beam_markers`: the markers one beam code hands to the next (positions,
  velocities, particles per second, charge states, beamlets) and the placement of a
  beamline in a machine (:class:`~plasma_data.beam_markers.Placement`);
- :mod:`plasma_data.openpmd`: the beam markers and the marker samples as openPMD files, for
  the codes that read openPMD (ImpactX, WarpX), and WarpX's openPMD diagnostics read as the
  output layout (``output_from_openpmd``), imported as a submodule;
- :mod:`plasma_data.gempicx`: GEMPICX's full-diagnostics plotfiles (fields and particles) and
  reduced-diagnostics text files read as the output layout, with the units of its input file;
- :mod:`plasma_data.analysis`: analyses of model output (instabilities, waves, rotating
  frames), imported by submodule;
- :mod:`plasma_data.live`: the panel that a run draws in a terminal
  (:class:`~plasma_data.live.LivePanel`), imported as a submodule;
- :mod:`plasma_data.command`: what the commands that run a YAML file share (settings as flags,
  time limits, stop signals, progress lines), imported as a submodule;
- :mod:`plasma_data.catalog`: a catalogue of simulation runs (records in git, files in a
  bucket read with rclone and a local mirror), imported as a submodule.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

import scope_profiler as sp

from plasma_data._profiling import PROFILE_TAGS

# `beam_markers` and `mapped_grid` are also the names of their modules, which would take the
# place of the functions on a later import: these two are not lazy
from plasma_data.beam_markers import (
    BEAM_MARKERS_FORMAT,
    ENERGY_COMPONENTS,
    Placement,
    beam_markers,
    check_beam_markers,
    kinetic_energy,
    marker_mass,
    read_beam_markers,
    state_mass,
    validate_beam_markers,
    write_beam_markers,
)
from plasma_data.mapped_grid import (
    MAPPED_GRID_FORMAT,
    MAPPED_LOGICAL,
    MAPPED_SPATIAL,
    check_mapped_grid,
    mapped_grid,
    mapped_marker_samples,
    read_mapped_grid,
    validate_mapped_grid,
    write_mapped_grid,
)

if TYPE_CHECKING:
    from plasma_data.compression import Tolerance
    from plasma_data.desc import DESC_DIMS, DESC_POLOIDAL, from_desc, is_desc
    from plasma_data.field_map import FIELD_MAP_FORMAT, FieldMap, validate_field_map
    from plasma_data.gempicx import (
        GempicxOutput,
        GempicxUnits,
        read_gempicx_fields,
        read_gempicx_particles,
        read_gempicx_reduced,
        read_gempicx_run,
    )
    from plasma_data.gvec import GVEC_DIMS, from_gvec, is_gvec
    from plasma_data.output import (
        AXES,
        FORMAT,
        FRAMES,
        PROVENANCE,
        FormatError,
        check,
        marker_samples,
        moment_units,
        parse_frame_axes,
        provenance,
        read,
        validate,
        write,
    )
    from plasma_data.polarfeec import from_polarfeec, is_polarfeec
    from plasma_data.run_output import RunOutput, open_run
    from plasma_data.scan import (
        ScanCode,
        ScanPoints,
        collect_scan,
        prepare_scan,
        run_scan,
    )
    from plasma_data.stream import OutputWriter
    from plasma_data.struphy import from_struphy, is_struphy, to_struphy
    from plasma_data.vtk import write_vtk

#: The module of each public name, imported when the name is first read.
_MODULES = {
    "AXES": "plasma_data.output",
    "DESC_DIMS": "plasma_data.desc",
    "DESC_POLOIDAL": "plasma_data.desc",
    "FIELD_MAP_FORMAT": "plasma_data.field_map",
    "FORMAT": "plasma_data.output",
    "FRAMES": "plasma_data.output",
    "FieldMap": "plasma_data.field_map",
    "FormatError": "plasma_data.output",
    "GVEC_DIMS": "plasma_data.gvec",
    "GempicxOutput": "plasma_data.gempicx",
    "GempicxUnits": "plasma_data.gempicx",
    "OutputWriter": "plasma_data.stream",
    "PROVENANCE": "plasma_data.output",
    "RunOutput": "plasma_data.run_output",
    "ScanCode": "plasma_data.scan",
    "ScanPoints": "plasma_data.scan",
    "Tolerance": "plasma_data.compression",
    "check": "plasma_data.output",
    "collect_scan": "plasma_data.scan",
    "prepare_scan": "plasma_data.scan",
    "from_desc": "plasma_data.desc",
    "from_gvec": "plasma_data.gvec",
    "from_polarfeec": "plasma_data.polarfeec",
    "from_struphy": "plasma_data.struphy",
    "is_desc": "plasma_data.desc",
    "is_gvec": "plasma_data.gvec",
    "is_polarfeec": "plasma_data.polarfeec",
    "is_struphy": "plasma_data.struphy",
    "marker_samples": "plasma_data.output",
    "moment_units": "plasma_data.output",
    "open_run": "plasma_data.run_output",
    "parse_frame_axes": "plasma_data.output",
    "provenance": "plasma_data.output",
    "read": "plasma_data.output",
    "read_gempicx_fields": "plasma_data.gempicx",
    "read_gempicx_particles": "plasma_data.gempicx",
    "read_gempicx_reduced": "plasma_data.gempicx",
    "read_gempicx_run": "plasma_data.gempicx",
    "run_scan": "plasma_data.scan",
    "to_struphy": "plasma_data.struphy",
    "validate": "plasma_data.output",
    "validate_field_map": "plasma_data.field_map",
    "write": "plasma_data.output",
    "write_vtk": "plasma_data.vtk",
}

__all__ = [
    "AXES",
    "BEAM_MARKERS_FORMAT",
    "DESC_DIMS",
    "DESC_POLOIDAL",
    "ENERGY_COMPONENTS",
    "FIELD_MAP_FORMAT",
    "FORMAT",
    "FRAMES",
    "GVEC_DIMS",
    "PROVENANCE",
    "FieldMap",
    "OutputWriter",
    "FormatError",
    "GempicxOutput",
    "GempicxUnits",
    "MAPPED_GRID_FORMAT",
    "MAPPED_LOGICAL",
    "MAPPED_SPATIAL",
    "Placement",
    "RunOutput",
    "ScanCode",
    "ScanPoints",
    "Tolerance",
    "beam_markers",
    "check",
    "check_beam_markers",
    "check_mapped_grid",
    "collect_scan",
    "prepare_scan",
    "from_gvec",
    "from_polarfeec",
    "from_struphy",
    "is_gvec",
    "is_polarfeec",
    "is_struphy",
    "from_desc",
    "is_desc",
    "kinetic_energy",
    "mapped_grid",
    "mapped_marker_samples",
    "marker_mass",
    "marker_samples",
    "moment_units",
    "open_run",
    "parse_frame_axes",
    "provenance",
    "read",
    "read_beam_markers",
    "read_gempicx_fields",
    "read_gempicx_particles",
    "read_gempicx_reduced",
    "read_gempicx_run",
    "read_mapped_grid",
    "run_scan",
    "state_mass",
    "to_struphy",
    "validate",
    "validate_beam_markers",
    "validate_field_map",
    "validate_mapped_grid",
    "write",
    "write_beam_markers",
    "write_mapped_grid",
    "write_vtk",
]

try:
    __version__ = version("plasma-data")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

# The decorated functions pick the tag up when they run, so it does not matter which are loaded.
sp.register_opt_in_tag(*PROFILE_TAGS)


def __getattr__(name: str) -> Any:
    """Import a public name on first use, so that importing the package stays fast."""
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})
