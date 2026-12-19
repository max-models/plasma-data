"""Modules imported on first use, so that ``import plasma_data`` does not load xarray.

xarray (with pandas) is some 70 MB and half a second per process; a code that only
reads a field map or never writes output should not pay for it on every MPI rank.
"""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType


def lazy_module(name: str) -> ModuleType:
    """Return the module ``name``, imported when one of its attributes is first read.

    A module already imported is returned as it is.

    Parameters
    ----------
    name : str
        The module's name, such as ``"xarray"``.

    Returns
    -------
    ModuleType
        The module, loaded on first use.

    Raises
    ------
    ModuleNotFoundError
        If there is no module ``name``.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    spec = importlib.util.find_spec(name)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)
    loader = importlib.util.LazyLoader(spec.loader)
    spec.loader = loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module
