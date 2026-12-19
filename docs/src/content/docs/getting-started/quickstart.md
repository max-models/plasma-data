---
title: Quickstart
description: Check a dataset against the output format, store it, and interpolate a field map.
---

First, ensure that `plasma-data` is [installed](/plasma-data/getting-started/installation/).

## The output format

A dataset in the output format has the dims `t`, `species` and `x` (then `y`, `z`) in that
order, a `units` attribute on every coordinate and variable, and global attributes saying
which layout it is, its frame, the species' mass and charge and its provenance:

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
