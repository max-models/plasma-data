"""plasma-data: the output format and the field maps shared by the max-models codes.

- :mod:`plasma_data.output`: one ``xarray.Dataset`` layout for model output (fields,
  moments, marker samples, provenance), its validator and netCDF files;
- :mod:`plasma_data.compression`: fields, moments and marker trajectories stored with a
  largest error (``write(ds, path, compress=1e-3)``, :class:`~plasma_data.compression.Tolerance`);
- :mod:`plasma_data.stream`: :class:`~plasma_data.stream.OutputWriter`, output compressed and
  appended in blocks while a run goes;
- :mod:`plasma_data.run_output`: :class:`~plasma_data.run_output.RunOutput`, the output a code's run
  returns (``evaluate``, ``scalars``, ``dataset``, ``to_netcdf``), read the same way from
  every code;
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
- :mod:`plasma_data.catalog`: a catalogue of simulation runs (records in git, files in a
  bucket read with rclone and a local mirror), imported as a submodule.
"""

from importlib.metadata import PackageNotFoundError, version

import scope_profiler as sp

from plasma_data._profiling import PROFILE_TAGS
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
from plasma_data.run_output import RunOutput
from plasma_data.stream import OutputWriter
from plasma_data.struphy import from_struphy, is_struphy, to_struphy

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
    "Tolerance",
    "beam_markers",
    "check",
    "check_beam_markers",
    "check_mapped_grid",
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
    "parse_frame_axes",
    "provenance",
    "read",
    "read_beam_markers",
    "read_gempicx_fields",
    "read_gempicx_particles",
    "read_gempicx_reduced",
    "read_gempicx_run",
    "read_mapped_grid",
    "state_mass",
    "to_struphy",
    "validate",
    "validate_beam_markers",
    "validate_field_map",
    "validate_mapped_grid",
    "write",
    "write_beam_markers",
    "write_mapped_grid",
]

try:
    __version__ = version("plasma-data")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

# The decorated functions pick the tag up, so registering after the imports is in time.
sp.register_opt_in_tag(*PROFILE_TAGS)
