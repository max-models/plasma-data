# plasma-data


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/plasma-data/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/plasma-data/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/plasma-data/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/plasma-data/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/plasma-data/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/plasma-data/)
[![codecov](https://codecov.io/gh/max-models/plasma-data/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/plasma-data)
[![PyPI](https://img.shields.io/pypi/v/plasma-data.png)](https://pypi.org/project/plasma-data/)
[![Python](https://img.shields.io/pypi/pyversions/plasma-data.png)](https://pypi.org/project/plasma-data/)

Gridded data that crosses between the max-models codes, as xarray
datasets with fixed names, dims and units:

- **the output format** (`plasma_data.output`): one layout for the
  output of any model, with the grid moments of each species, the
  fields, marker samples and the run’s provenance; the flux-surface
  profiles over `rho` (power, density, temperature, pressure and
  current) and fast-ion distributions `f(rho, E, xi)` over
  `(rho, energy, pitch)`; a validator that lists what a dataset gets
  wrong, and netCDF files that are checked on writing and on reading;
- **compression** (`plasma_data.compression`, with the `compression`
  extra): fields, moments and marker trajectories stored with a largest
  error at every value
  (`plasma_data.write(ds, "run.nc", compress=1e-3)`), decoded by
  `plasma_data.read`, also written in blocks while a run goes
  (`plasma_data.OutputWriter`);
- **mapped grids** (`plasma_data.mapped_grid`, and `plasma_data.struphy`
  for Struphy): fields and markers on structured mapped grids in flux
  coordinates or Struphy’s logical unit cube (`eta1`, `eta2`, `eta3`),
  with a builder, validator and netCDF files, and conversion of
  Struphy’s xarray products to and from the layout (`from_struphy`,
  `to_struphy`);
- **ParaView files** (`plasma_data.write_vtk`): any of these grids, and
  the patches of a refined mesh on a straight or a mapped domain,
  written as VTK files without needing VTK;
- **field maps** (`plasma_data.field_map`): external fields on a grid
  (magnet and coil maps, fields computed offline), read, written and
  interpolated multilinearly to any position;
- **beam markers** (`plasma_data.beam_markers`): the markers one beam
  code hands to the next (positions, velocities, particles per second,
  charge states, beamlets), their validator and the placement of a
  beamline in a machine (`Placement`), which also samples a field of the
  machine along the beamline;
- **openPMD files** (`plasma_data.openpmd`, with the `openpmd` extra):
  the beam markers and the marker samples as openPMD particle files for
  the codes that read openPMD (WarpX, ImpactX’s own layout for its beam
  source and monitors), other codes’ particles read back as these
  layouts, and WarpX’s openPMD diagnostics (fields and particles,
  group-based or file-based HDF5, ADIOS2 with the `adios2` extra) read
  as the output layout with `output_from_openpmd`, its grids and
  particle components mapped to the layout’s axes;
- **analyses** (`plasma_data.analysis`): functions of these datasets
  that do not need the code that ran: the detection and naming of
  instabilities (with the `analysis` extra), the ion-acoustic dispersion
  relation, the dominant wave of E x B runs and rotating frames;
- **a live panel** (`plasma_data.live`, with the `live` extra): how far
  a run is, its speed, the time left and a curve of the field energy,
  drawn in the terminal by any code that says how to read them;
- **the parts of a run command** (`plasma_data.command`, with the
  `command` extra): settings of a YAML file as flags, time limits, stop
  signals and progress lines, for `sapic run case.yaml` and its like;
- **a run catalogue** (`plasma_data.catalog`, with the `catalog` extra):
  one JSON record per simulation run in git (parameters, code commits,
  files and checksums, key numbers), a Parquet table to search, and the
  run’s files fetched with rclone into a local mirror and opened as
  datasets; also on the command line, `plasma-data runs ...`.

picnic and beamtracer write and read these layouts, and other codes’
readers (SAPIC’s) produce them, so plots, diagnostics and code-to-code
comparisons do not depend on which code made a run.

Documentation: <https://max-models.github.io/plasma-data/>

## Install

``` bash
uv pip install plasma-data
```

or from a checkout, with the test, docs and development tools:

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
pip install -e ".[dev]"   # the same with pip
```

## Example

``` python
import numpy as np
import plasma_data

field_map = plasma_data.FieldMap.from_function(
    lambda p: np.stack([0.05 + 0 * p[:, 0], 0 * p[:, 0], 0 * p[:, 0]], axis=1),
    {"x": np.linspace(0.0, 0.1, 11)},
    kind="magnetic",
    source="uniform 50 mT",
)
field_map.write("uniform.nc")
plasma_data.FieldMap.read("uniform.nc").magnetic_field(np.array([[0.03, 0.0, 0.0]]))
```

A run is checked against the output format with
`plasma_data.validate(ds)` (a list of problems, empty when it follows
the format), stored with `plasma_data.write(ds, "run.nc")` and loaded
with `plasma_data.read("run.nc")`.

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/) and
[ssort](https://github.com/bwhmather/ssort), type checking
[pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # the pre-commit hooks on every file, and pyright
make test     # pytest with coverage
```

## Build docs

The documentation in `docs/` is an Astro + Starlight site: hand-written
pages, the notebooks in `tutorials/` executed and published as pages,
complete Python scripts in `examples/` published with their plots, and
the API reference generated from the docstrings with
[starlight-pydocs](https://ewels.github.io/starlight-pydocs/). It needs
Node 22 or newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-examples    # run examples/*.py and publish their plots
make docs-dev         # live preview at http://localhost:4321/plasma-data/
make docs-build       # the static site in docs/dist
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/):

``` bash
make readme
```

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml` and add the release notes to `CHANGELOG.md`. The push
to `main` creates a GitHub release with a `vX.Y.Z` tag and publishes the
package to PyPI with trusted publishing (OIDC). The one-time PyPI and
GitHub configuration is described in the [publishing
tutorial](https://max-models.github.io/plasma-data/development/publishing/).
