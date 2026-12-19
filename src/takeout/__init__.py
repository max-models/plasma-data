"""takeout: the output format and the field maps shared by the max-models codes.

- :mod:`takeout.output`: one ``xarray.Dataset`` layout for model output (fields,
  moments, marker samples, provenance), its validator and netCDF files;
- :mod:`takeout.run_output`: :class:`~takeout.run_output.RunOutput`, the output a code's run
  returns (``evaluate``, ``scalars``, ``dataset``, ``to_netcdf``), read the same way from
  every code;
- :mod:`takeout.field_map`: gridded external fields in the same coordinates and units,
  read, written and interpolated (:class:`~takeout.field_map.FieldMap`);
- :mod:`takeout.beam_markers`: the markers one beam code hands to the next (positions,
  velocities, particles per second, charge states, beamlets) and the placement of a
  beamline in a machine (:class:`~takeout.beam_markers.Placement`);
- :mod:`takeout.openpmd`: the beam markers and the marker samples as openPMD files, for
  the codes that read openPMD (ImpactX, WarpX), imported as a submodule;
- :mod:`takeout.analysis`: analyses of model output (instabilities, waves, rotating
  frames), imported by submodule;
- :mod:`takeout.catalog`: a catalogue of simulation runs (records in git, files in a
  bucket read with rclone and a local mirror), imported as a submodule.
"""

from importlib.metadata import PackageNotFoundError, version

import scope_profiler as sp

from takeout._profiling import PROFILE_TAGS
from takeout.beam_markers import (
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
from takeout.field_map import FIELD_MAP_FORMAT, FieldMap, validate_field_map
from takeout.output import (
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
from takeout.run_output import RunOutput

__all__ = [
    "AXES",
    "BEAM_MARKERS_FORMAT",
    "ENERGY_COMPONENTS",
    "FIELD_MAP_FORMAT",
    "FORMAT",
    "FRAMES",
    "PROVENANCE",
    "FieldMap",
    "FormatError",
    "Placement",
    "RunOutput",
    "beam_markers",
    "check",
    "check_beam_markers",
    "kinetic_energy",
    "marker_mass",
    "marker_samples",
    "moment_units",
    "parse_frame_axes",
    "provenance",
    "read",
    "read_beam_markers",
    "state_mass",
    "validate",
    "validate_beam_markers",
    "validate_field_map",
    "write",
    "write_beam_markers",
]

try:
    __version__ = version("takeout")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

# The decorated functions pick the tag up, so registering after the imports is in time.
sp.register_opt_in_tag(*PROFILE_TAGS)
