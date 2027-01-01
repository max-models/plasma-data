# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- `RunOutput.format_names` is gone: a code gives its products the names of the shared format, so `evaluate`, `dataset` and a scan
  have one name for each.
- The lines and folder names of a scan show one value for each dimension, not every parameter of a zip. A product with the name of a
  scanned parameter is refused before the first run, and points with the same setup are one run with a folder.
- `import plasma_data` loads its modules on first use, and `FieldMap` SciPy at the first interpolation.
- CI: a pull request into `devel` runs the tests not marked `slow` on Python 3.13, and only the notebooks it changes. All of
  them run every night on `devel` and on pull requests into `main`. A failure of the nightly run opens an issue.

### Added

- Units when a run is read (the `units` extra, `plasma_data.units`): `out.evaluate("potential", t="20 ns", x="0.5 cm")` takes strings
  and astropy quantities, `t=slice("5 ns", "10 ns")` the records between two times. Results have the accessor `unit`:
  `phi.unit.to("kV", x="cm", t="ns")`, `markers.unit.to(vx="km/s")` and `phi.unit.quantity`. Plain arrays in SI stay the default.
  `RunOutput.scalars` keeps the units of its products.
- `RunOutput.plot`: the figures of a run of any code, drawn by plasma-plots. `out.plot` lists them, `out.plot("potential", t=0)` draws
  one. A code adds its electrodes and its own figures with `plot_overlays` and `plot_extras`.
- `plasma_data.open_run(path)` opens the folder of a run with the `RunOutput` of the code that wrote it. A code takes part with an
  entry point in the group `plasma_data.runs`.
- `plasma_data.command` (the `command` extra): what the commands of the codes that run a YAML file share. Settings of the file as
  flags (`--timing.dt "0.05 ns"`), time limits such as `23h30m`, the signals that stop a run, the settings that a restart changes
  and the lines about the progress.
- `run_scan(..., workers=4)`: several points of a scan at the same time, each in a process of its own. The workers share the
  threads of one run, and a run that ends its process is the failure of its point alone.
- `plasma_data.prepare_scan`: a folder with an input file for every point of a scan, for runs in a SLURM job array (`RunSet` of
  slurm-script-generator) that `collect_scan` reads. `ScanCode` has `write` for it.
- `plasma_data.analysis.waves`: `growth_rate(mode=2)`, `frequency(mode=2)` and `amplitude(mode=2)` measure one Fourier mode of
  a field in the output of any code, for `measure` and `products` of a scan or one run. The growth rate finds the time of its
  fit itself, and is NaN where nothing grows.
- `plasma_data.run_scan`: parameter scans with every code whose output is a `RunOutput`, one run after the other, as an
  `xarray.Dataset` over the parameters. A `ScanCode` describes the code; the scan is a `plasma_params.Scan` or a
  `ScanPoints.product` of lists. With a folder a stopped scan goes on, and `collect_scan` reads the runs that are there. A run
  that fails is NaN with its error.
- `plasma_data.live.LivePanel`: a panel in the terminal while a run goes, with its progress, speed, time left, markers,
  checks and a curve of the field energy. A code gives a function that returns a `State`. Needs the `live` extra. `LiveView` is the same without the
  terminal, for a view somewhere else, such as a card in a notebook.
- `plasma_data.write_vtk`: gridded datasets as files for ParaView, VisIt and PyVista, without VTK as a dependency. It takes
  the mapped-grid layout, the output format and the patches of a refined mesh of patchwork (`mesh.to_xarray(patch=...)`), on
  straight and mapped domains, at one time or several. Coarse cells below a finer patch are hidden, and angles around a whole
  period are closed.
- `plasma_data.compression`: fields, moments and marker trajectories stored with a largest error
  at every value, with `plasma_data.write(ds, path, compress=1e-3)` (a share of each variable's
  range, with species of each one's own), a mapping from variable names or from the species of a
  variable, or a `Tolerance` (relative or absolute, and the method); also in
  `RunOutput.to_netcdf`. SZ3, knots in time or a prediction in time, whichever is the smallest;
  `plasma_data.read` decodes them and records the method and error in the attributes
  `compression_method`, `compression_error` (one per species) and `compression_species`,
  `catalog.open` too. Needs the `compression` extra.
- `plasma_data.OutputWriter`: output written while a run goes. Records are buffered, compressed
  and appended in blocks (`records=256`), so the memory is that of one block and a run that is
  killed keeps every complete block; `plasma_data.read` joins them. `check_format=False` takes
  datasets over `t` that are not in the output format.
- Compressed files: faster to write (the prediction is fitted to 50 000 values and the variables
  stored exactly use zlib level 1), a few per cent larger.

## [0.2.0] - 2026-12-22

The mapped-grid layout for equilibria and fields on flux coordinates, and readers for the output
of DESC, GVEC, PolarFEEC, Struphy, WarpX and GEMPICX.

### Added

- Struphy conventions in the mapped-grid layout: `max-models-mapped-grid-1.0` also accepts
  Struphy's logical unit-cube dimensions `eta1`, `eta2`, `eta3` (each in `[0, 1]`,
  dimensionless) alongside the flux coordinates `(rho, theta, zeta)`, integer component
  labels `0, 1, 2` alongside `x, y, z`, and marker sample logic positions `sample_eta1`,
  `sample_eta2`, `sample_eta3` (`MAPPED_LOGICAL`, `mapped_grid(eta1=..., ...)`,
  `mapped_marker_samples(..., coordinates=("eta1", "eta2", "eta3"))`). The two coordinate
  families are never mixed.
- `plasma_data.struphy`: `from_struphy` converts Struphy's xarray products (fields,
  scalar series, orbit datasets, mappings and `Output`-like objects) into the mapped-grid
  layout, filling missing units as `"1"`; `to_struphy` converts mapped-grid datasets back
  to Struphy's logical cube, component indices and `(t, marker)` orbit variables (scaling
  flux angles to `[0, 1]`); `is_struphy` recognises native Struphy-like arrays. Exported
  as `plasma_data.from_struphy`, `plasma_data.to_struphy` and `plasma_data.is_struphy`.
- `plasma_data.gvec`: `from_gvec` converts GVEC's evaluation Datasets
  (`state.evaluate(...)`, `evaluate_sfl(...)`) into the mapped-grid layout, with logical or
  Boozer/PEST angles as `theta` and `zeta` (the originals in `gvec_angle`), `pos` as `X`,
  `Y`, `Z`, the quadrature weights, labels from the `symbol` attributes, units on every
  variable and the provenance attributes; `is_gvec` recognises GVEC's layout.
- `plasma_data.polarfeec`: `from_polarfeec` reads PolarFEEC's evaluation Datasets
  (`Equilibrium.evaluate(...)` and `polarfeec.evaluate(...)`) into the mapped-grid layout:
  it adds the `Conventions` attribute and `polarfeec` provenance, units on the coordinates
  and quantities (`B`/`mod_B` in T, `iota` dimensionless, `p` in Pa, `Phi`/`chi` in Wb),
  the angle periods and `nfp`, and checks the result; `is_polarfeec` recognises
  PolarFEEC's evaluation data. Datasets already in the mapped-grid layout pass through
  unchanged.
- `plasma_data.output` knows `charge_density` (C/m^3) on `(t, species, x, y, z)` (the
  non-spatial dims optional), beamtracer's beam charge density.
- `plasma_data.RunOutput` reads steady runs whose products have no `t` dimension, such as
  beamtracer's `BeamOptics`: `evaluate` refuses `t` on them, `scalars` returns the products
  with dims `()` or `("t",)`, and `dataset` and `to_netcdf` write the steady grid products
  without `t`.
- `plasma_data.gempicx`: GEMPICX's diagnostics in the shared layouts. `read_gempicx_fields`
  reads a full-diagnostics AMReX field plotfile as a snapshot of the output layout, mapping
  `phi` to `potential`, `Ex`/`Ey`/`Ez` to `e_field_x`/`e_field_y`/`e_field_z` and
  `Bx`/`By`/`Bz` to `b_field_x`/`b_field_y`/`b_field_z`, and `rho` to `charge_density` (other
  fields keep their names or a sanitized one). `read_gempicx_particles` reads the
  pure-SoA species binaries of a particle plotfile as `sample_*` marker samples over
  `(species, sample)`, padded per species, with species masses and charges from the job info
  or the caller. `read_gempicx_reduced` reads reduced-diagnostics text files as scalar time
  series over `t` with units parsed from the header and friendly names for the known columns.
  `GempicxOutput` (a `RunOutput`) and `read_gempicx_run` combine a run's field and particle
  plotfiles and reduced diagnostics into one dataset; `GempicxUnits` gives the SI scale of
  each code unit, with the derived velocity and electric-field scales.
- `plasma_data.desc`: `from_desc` converts DESC's evaluation Datasets
  (`plasma_plots.from_desc`, with `rho`, `theta` or `theta_P`, `zeta` and the mapped
  `X`, `Y`, `Z` coordinates) into the mapped-grid layout, keeping DESC's names,
  labels and descriptions, converting LaTeX units to plain SI (`"1"` when
  dimensionless), filling the coordinate units, angle periods, `nfp`, `Conventions`
  and provenance; `is_desc` recognises DESC's layout. Exported as
  `plasma_data.from_desc` and `plasma_data.is_desc`. The mapped-grid layout also
  accepts the PEST poloidal dimension `theta_P` and netCDF escapes unsafe variable
  names such as `|B|`.

- `max-models-mapped-grid-1.0` (`plasma_data.mapped_grid`): fields and markers on structured
  mapped grids such as PolarFEEC's `(rho, theta, zeta)` flux coordinates, with mapped `X`, `Y`,
  `Z` coordinates, angle `period`s and `nfp`, Cartesian vector components, quadrature weights
  and logical or Cartesian marker samples. `mapped_grid(...)`, `mapped_marker_samples(...)`,
  `validate_mapped_grid`, `check_mapped_grid`, `write_mapped_grid` and `read_mapped_grid`.
- Flux-surface profiles and fast-ion distributions in the output layout (`plasma_data.output`):
  a dimensionless `rho` in `[0, 1]` as the spatial dimension of profiles (instead of `x, y, z`,
  with no `frame` needed), optional `energy` (eV) and `pitch` (`v_parallel/v` in `[-1, 1]`) bin
  dimensions with `rho_edge`, `energy_edge` and `pitch_edge` coordinates, categorical
  `source`, `component`, `reaction` and `beamlet` dimensions, the fixed units of profile
  variables (power density, birth rate, fast-ion density, pressure and current density, shell
  volume, ...) and the distribution variable `f` on `(rho, energy, pitch)` [1/(m^3 eV)].
  `validate` checks the new coordinates, ranges, units and the shared spatial grid.

- WarpX compatibility in `plasma_data.openpmd`: `output_from_openpmd` reads WarpX's
  openPMD field and particle diagnostics into the shared output layout (`phi` as
  `potential`, `E`, `B` and `j` as the layout's fields, grids and particle components
  mapped to the layout's axes, RZ `thetaMode` fields summed at an angle, provenance,
  masses and charges). The particle readers accept group-based and file-based HDF5 series,
  folders and `%T` patterns, and ADIOS2 series through `openpmd-pipe` with the new
  `adios2` extra (`openpmd-api`); they unpack AMReX's idcpu particle ids (WarpX and
  ImpactX), so WarpX's samples keep their marker ids. `samples_from_openpmd` takes
  `iterations=` to select a subset.

### Fixed

- `RunOutput.dataset` leaves out products with dims outside `(t, species, x, y, z)` also
  when they have no leading `t` (steady products used to slip through the check).

## [0.1.0] - 2026-12-19

First release, as `plasma-data` (`import plasma_data`, the command `plasma-data`, the variables
`PLASMA_DATA_*`); the package was called takeout before.

### Added

- `plasma_data.RunOutput`: the output a code's `run()` returns, read the same way from every
  code. A subclass implements `keys` and `_read` (one product as a `DataArray` with a leading
  `t`); the base class gives `evaluate` (records by index or nearest time, points by label or
  linear interpolation), `scalars`, `dataset` (the run in the shared format, with
  `format_names`, `format_units`, `attrs` and the `_format_samples` hook) and `to_netcdf`.
  Moved out of picnic's `Output`, which subclasses it; SAPIC's output is the second subclass.
- `plasma_data.analysis.spokes`, moved from picnic's `post_processing.spokes`: `detect_spoke`
  finds the dominant azimuthal mode of a field over time and follows its phase (spoke
  count, phase velocity, frequency, amplitude); `conditional_average` and
  `spoke_modulation` average any quantity over the spoke phase (modulation depth, phase
  shift, the share of the flux the spoke carries). They work on the output of any code,
  SAPIC's included. The "Instabilities and waves" example has a section on them.

- Optional variables of the beam markers: `energy_component` (the full-, half- or
  third-energy component of a positive-ion beam, `ENERGY_COMPONENTS`), and `rho` and
  `pitch`, the flux label and pitch of fast ions in a plasma (freeofcharge's births,
  handed to an orbit or hybrid code), in the machine frame without a placement
  (`beam_markers(frame="machine")`). The "Beam markers" example shows both.

- `plasma_data.openpmd`: the markers as openPMD 1.1.0 files in HDF5, for the codes that read
  openPMD (ImpactX, WarpX, PIConGPU), written with h5py (the `openpmd` extra).
  `beam_markers_to_openpmd` writes beam markers as one species per charge state (named by
  its charge, the state's name in `chargeState`), the `weighting` the particles that pass
  in `duration` and the record `rate` their number per second; `samples_to_openpmd`
  writes the marker samples of the output layout, one iteration per record of `t`.
  `beam_markers_from_openpmd` and `samples_from_openpmd` read them back to the datasets
  written, and other codes' particles as beam markers or marker samples. The momentum
  is the physical one, $\gamma m \mathbf v$; the files pass the openPMD validator and
  read in openPMD-api and plasma-plots' `from_openpmd`. `beam_markers_to_impactx` and
  `beam_markers_from_impactx` write beam markers in the layout ImpactX loads a beam from
  (`elements.Source("openPMD", path)`: the phase space relative to a reference particle
  at a plane, normalised momenta, the reference in the species' attributes) and read
  ImpactX's beam monitors back as beam markers; checked against ImpactX 26.11, whose
  monitor file before and after an exact drift is test data. One charge state per file:
  ImpactX gives every loaded particle the reference particle's charge over mass. A
  section of the "Beam markers" example.
- `plasma_data.beam_markers`: the layout of the markers one beam code hands to the next
  (beamtracer's and picnic's neutrals at the port, read by freeofcharge): `beam_markers`
  builds the dataset (positions, velocities, particles per second, power, charge states,
  optional beamlet indices; the particle mass and the classical or relativistic energy in
  the attributes), `validate_beam_markers` and `check_beam_markers` check it,
  `write_beam_markers` and `read_beam_markers` store it as netCDF. `Placement` maps the
  beamline frame to a machine's and back, travels with placed markers as attributes and
  samples a field of the machine along the beamline (`field_in_beamline`, for a
  `FieldMap`). The "Beam markers" example.
- `plasma_data.analysis`: the analyses of picnic's post-processing, moved here as functions of
  datasets without picnic: `instabilities` (`instability_report`, `populations` and the
  report's classes, reading an instability record), `exb` (`dominant_mode`),
  `rotating_frame` (`rotate`, `to_rotating_frame`) and `ion_acoustic`
  (`plasma_dispersion`, `dielectric`, `ion_acoustic_root` with explicit plasma
  parameters, `measure`).
- The `analysis` extra (plasma-plots, for `plasma_data.analysis.instabilities`) and the
  "Instabilities and waves" example.
- `plasma_data.catalog`: a catalogue of simulation runs, one JSON record per run (`RunRecord`:
  study, preset, parameters, code versions and commits from the files' provenance, date,
  host, command, files with sizes and SHA-256, scalars, access and DOI). `register` writes
  a run's `manifest.json` and record and uploads it; `search` and `build_table` (Parquet)
  query the records; `fetch` copies a run into a local mirror with rclone (or from a local
  directory) and checks its checksums; `open` returns its datasets; `publish` records a
  DOI. The catalogue, mirror and remote default to `PLASMA_DATA_CATALOG`, `PLASMA_DATA_MIRROR` and
  `PLASMA_DATA_REMOTE`. The `catalog` extra (pandas, pyarrow), the `plasma-data runs` command and
  the "Run catalogue" example.
- `plasma_data.output`: the output format of the max-models codes (moved from picnic's
  `picnic.input_output.output_format`): the layout, `validate` and `check`, `write` and
  `read` (netCDF, checked both ways), `marker_samples`, `moment_units`, `parse_frame_axes`
  and `provenance`, which now takes the code first and finds its checkout itself.
- `plasma_data.field_map`: field maps (`FieldMap`, `validate_field_map`, `FIELD_MAP_FORMAT`),
  merged from picnic's `picnic.parameters.field_map` and beamtracer's copy
  `beamtracer.field_map`, with beamtracer's method card of the interpolation and its
  `points_function` and `plane_function`.
- One error class, `FormatError`, for both layouts; opt-in scope-profiler regions on the
  file input and output; the "Output format" and "Field maps" examples.
- `AXES`, the order of the spatial dims.

### Changed

- The ion-acoustic theory is plasma-plots': `plasma_data.analysis.ion_acoustic` keeps `measure`
  and a thin `ion_acoustic_root` on `plasma_plots.theory.kinetic.solve_dispersion` (with the
  drifting Maxwellians there); its own `plasma_dispersion` and `dielectric` are removed.
  `plasma_data.analysis.exb` is removed: the dominant azimuthal wave is
  `plasma_plots.analysis.dominant_mode`, and picnic wraps it for the E x B benchmarks.

- `instability_report` ranks a mode that grows more than twice as fast as the dispersion
  relation of the measured populations allows after the modes the theory confirms, as it
  ranks the modes the theory calls stable: a short fit of noise at a long wavelength no
  longer comes first as the fastest instability.

- The beam-marker layout is version 2.0 (`max-models-beam-markers-2.0`): the `mass`
  attribute holds one particle mass per state, in the order of `states`, so that one
  dataset carries a positive-ion beam (H⁺, H₂⁺, H₃⁺) and the atoms it leaves.
  `beam_markers` takes one mass for every state or a mapping of state names to masses;
  `marker_mass` and `state_mass` read them back. Readers of version 1.0 (one mass) are
  updated in freeofcharge, beamtracer and picnic.

- `import plasma_data` no longer loads xarray (and pandas, some 70 MB and half a second per
  process): its modules import it on first use (`plasma_data._lazy.lazy_module`), so a code
  that never writes or reads a dataset, or an MPI rank that does not, does not pay for it.

### Fixed

- `git_hash` (and so `provenance`) reports `"unknown"` for a package installed in a
  virtual environment that a checkout ignores, instead of the checkout's commit.
