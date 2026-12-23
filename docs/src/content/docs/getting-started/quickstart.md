---
title: Quickstart
description: Check a dataset against the output format, store it, and interpolate a field map.
---

First, ensure that `plasma-data` is [installed](/plasma-data/getting-started/installation/).

## The output format

A dataset in the output format has the dims `t`, `species` and `x` (then `y`, `z`) in that
order (`t` is absent for a steady run, and `species` only where there is one), a `units`
attribute on every coordinate and variable, and global attributes saying which layout it is,
its frame, the species' mass and charge and its provenance:

```python
import numpy as np
import xarray as xr

import plasma_data

x = np.linspace(0.0, 0.02, 33)
run = xr.Dataset(
    {"potential": (("x",), np.sin(np.pi * x / 0.02), {"units": "V"})},
    coords={"x": ("x", x, {"units": "m"})},
    attrs={
        "Conventions": plasma_data.FORMAT,
        "frame": "cartesian",
        **plasma_data.provenance("plasma-data"),
    },
)
assert plasma_data.validate(run) == []
plasma_data.write(run, "run.nc")
back = plasma_data.read("run.nc")
```

`validate` returns one message per problem (an empty list when the dataset follows the
format), `check` raises a `FormatError` listing them, and `write` and `read` check the
dataset on the way to and from the file. The [Output format](/plasma-data/examples/output-format/)
example builds a run with two species and marker samples.

Flux-surface profiles use the same layout with `rho` alone as their spatial dimension
(`[0, 1]`, dimensionless, and no `frame` needed) and their shell `volume` [m^3] so totals can
be checked. Fast-ion distributions are written on `(rho, energy, pitch)`: the variable `f` in
`1/(m^3 eV)` with optional `rho_edge`, `energy_edge` and `pitch_edge` coordinates. The units
of the profile variables (`power_density` in `W/m^3`, `fast_ion_density` in `1/m^3`,
`fast_ion_pressure` in `Pa`, `current_density` in `A/m^2`, ...) are checked by `validate`.


## WarpX output

WarpX writes fields and particles as openPMD diagnostics. `output_from_openpmd` reads them
as the same output layout as the max-models codes, so plots, diagnostics and code-to-code
comparisons use one interface; pass a WarpX field diagnostic and its particle diagnostic
(each is a group-based or file-based HDF5 folder, a `.h5` file or a `%T` pattern; ADIOS2
needs the `adios2` extra):

```python
import plasma_data
from plasma_data.openpmd import output_from_openpmd

run = output_from_openpmd("warpx/diag_fields", particles="warpx/diag_particles")
assert plasma_data.validate(run) == []
run.potential.isel(t=-1)
```

The fields keep the layout's names and units (`phi` becomes `potential`, `E` and `B` become
`e_field_*` and `b_field_*`), the grids and particle components are mapped to the layout's
axes (WarpX's 1D `z` to `x`, its 2D `x-z` plane to `x, y`, and its RZ `thetaMode` to the
cylindrical layout), and the particles become the layout's marker samples with their
species' masses and charges.

## Mapped grids

Fields and markers on flux coordinates use the mapped-grid layout
(`max-models-mapped-grid-1.0`): logical `rho`, `theta` (or the PEST angle `theta_P`),
`zeta` dimensions (a subset), mapped `X`, `Y`, `Z` coordinates in metres, angle
`period`s and `nfp`, vectors along `component`, and marker samples in logical or
Cartesian positions. DESC evaluations (`plasma-plots.from_desc`) use the same layout:
they validate with `validate_mapped_grid` and store with `write_mapped_grid`:

```python
import numpy as np
import plasma_data

rho = np.linspace(0.0, 1.0, 5)
theta = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
r, t = np.meshgrid(rho, theta, indexing="ij")
ds = plasma_data.mapped_grid(
    {
        "mod_B": (
            ("rho", "theta"),
            1.0 + 0.2 * r * np.cos(t),
            {"label": r"$|B|$", "long_name": "magnetic field strength", "units": "T"},
        )
    },
    rho=rho,
    theta=theta,
    position=(r * np.cos(t), r * np.sin(t), 0.0 * r),
    attrs=plasma_data.provenance("plasma-data"),
)
assert plasma_data.validate_mapped_grid(ds) == []
plasma_data.write_mapped_grid(ds, "grid.nc")
back = plasma_data.read_mapped_grid("grid.nc")
```

`validate_mapped_grid` lists what a dataset gets wrong against the layout (dimension
order, missing or malformed `X`, `Y`, `Z`, `rho` outside `[0, 1]`, angle periods,
`nfp`, units and marker groups); `mapped_marker_samples` builds logical or Cartesian
marker samples. The layout is documented in `plasma_data.mapped_grid` and plotted by
`plasma-plots` (`.plasma.plot.slice(coords="physical", plane="RZ", ...)`).
The PEST angle `theta_P` can take the place of `theta`.

### DESC equilibria

DESC evaluation Datasets (`plasma_plots.from_desc`, and their netCDF files) are read
into the mapped-grid layout with `plasma_data.from_desc`: the coordinates `X`, `Y`,
`Z`, angle periods, `nfp`, labels, plain SI units, `Conventions` and provenance are
filled in, keeping DESC's quantity names such as `"|B|"` and `"sqrt(g)"`:

```python
import plasma_data

ev = plasma_data.from_desc(
    plasma_plots.from_desc(eq, ["|B|", "iota", "sqrt(g)"], rho=11, theta=32, zeta=24)
)
assert plasma_data.validate_mapped_grid(ev) == []
```

### GVEC equilibria

GVEC's evaluation Datasets are read into the same mapped-grid layout with
`plasma_data.from_gvec`: its `rad`, `pol`, `tor` dimensions become `rho`, `theta`,
`zeta` (logical, Boozer or PEST angles; the original names stay in the `gvec_angle`
attributes), `pos` becomes the coordinates `X`, `Y`, `Z`, and its weights, labels,
units, angle periods and `nfp` follow the layout:

```python
import plasma_data

ev = plasma_data.from_gvec(
    state.evaluate("mod_B", "pos", "iota", "N_FP", rho=11, theta=32, zeta=24)
)
assert plasma_data.validate_mapped_grid(ev) == []
```

### Struphy products

The mapped-grid layout also accepts Struphy's logical unit-cube dimensions `eta1`,
`eta2`, `eta3` in `[0, 1]`, integer component indices `0, 1, 2` and marker positions
`sample_eta1`, `sample_eta2`, `sample_eta3`. `plasma_data.struphy` converts Struphy's
xarray products to and from the layout without importing Struphy:

```python
from plasma_data import from_struphy, to_struphy

ds = from_struphy(struphy_output.evaluate("em_fields/phi"))
plasma_data.write_mapped_grid(ds, "phi.nc")
back = to_struphy(ds)  # eta1, eta2, eta3, component 0..2, Struphy orbit datasets
```

`from_struphy` accepts a field or scalar `DataArray`, a `Dataset`, an orbit dataset on
`(t, marker)` with `x`, `y`, `z`, `v1`, `v2`, `v3` and `weight`, a mapping of products or
an `Output`-like object; `to_struphy` returns Struphy's conventions (flux angles are
scaled to `[0, 1]`). Variables without `units` metadata get dimensionless code units
`"1"`.

### PolarFEEC equilibria

PolarFEEC's Python wrapper evaluates equilibria and FEEC elements into Datasets with the
logical dimensions `rho`, `theta` and `zeta`, the mapped coordinates `X`, `Y`, `Z` and
vectors along `component`. `plasma_data.from_polarfeec` brings such a Dataset into the
mapped-grid layout: it adds the `Conventions` attribute and `polarfeec` provenance, the
coordinate and quantity units, the angle periods and `nfp`, and checks the result:

```python
import plasma_data

ds = plasma_data.from_polarfeec(eq.evaluate(rho=11, theta=32, zeta=24))
assert plasma_data.validate_mapped_grid(ds) == []
plasma_data.write_mapped_grid(ds, "equilibrium.nc")
```

Datasets that already follow the mapped-grid layout come back unchanged.

## Field maps

```python
from plasma_data import FieldMap

field_map = FieldMap.from_arrays(
    {"x": [0.0, 0.05, 0.1]}, {"b_field_x": [0.15, 0.05, 0.15]}, source="three nodes"
)
field_map.write("mirror.nc")
FieldMap.read("mirror.nc").magnetic_field(np.array([[0.025, 0.0, 0.0]]))  # (1, 3), T
```

A map with fewer dims than the positions is uniform along the others; outside the grid the
field is clipped to the boundary nodes (`outside="clip"`), zero (`"zero"`) or an error
(`"error"`). See the [Field maps](/plasma-data/examples/field-maps/) example.

See the [API reference](/plasma-data/api/plasma_data/) for every module and function.

## Profiling

plasma-data's file input and output are [scope-profiler](https://github.com/max-models/scope-profiler)
regions (`plasma_data.write`, `plasma_data.read`, `plasma_data.field_map_read`, `plasma_data.field_map_write`),
tagged with the opt-in tag `plasma_data`: they are off by default and cost a fraction of a
microsecond per call. A code that profiles itself with scope-profiler turns them on with the
tag:

```python
import scope_profiler as sp

sp.setup(enable_tags=["plasma_data"])
```

or without editing the code, with `SCOPE_PROFILER_ENABLE_TAGS=plasma_data` or
`scope-profiler run --enable-tag plasma_data`.
