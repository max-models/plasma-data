---
title: Installation
description: Create a Python environment and install plasma-data.
---

From PyPI:

```bash
uv pip install plasma-data
```

From a checkout, create and activate a Python environment (3.10 or newer):

```bash
python -m venv env
source env/bin/activate
pip install --upgrade pip
```

and install the package and its requirements with pip:

```bash
pip install -e .
```

It needs NumPy, SciPy, xarray, methodcard (the method card of the interpolation) and
scope-profiler.

## Optional extras

| Extra  | Installs                                                |
| ------ | ------------------------------------------------------- |
| `compression` | SZ3 (`hdf5plugin`), `pcodec` and `h5netcdf`, to write and read compressed files |
| `live` | rich, for the panel of a run in the terminal (`plasma_data.live`) |
| `command` | `live` and PyYAML, for the commands that run a YAML file (`plasma_data.command`) |
| `test` | `pytest` and `coverage`                                 |
| `docs` | the notebook runner, griffe for the API reference, plasma-plots for the figures |
| `dev`  | formatters and linters, plus the `test` and `docs` extras |

```bash
pip install -e ".[dev]"
```
