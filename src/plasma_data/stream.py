"""Output written while a run goes: records are buffered, compressed and appended.

A run that records often neither has to hold its records in memory nor wait for its end to
compress them::

    with plasma_data.OutputWriter("run.nc", compress=1e-3, records=256) as writer:
        for ... in run:
            writer.append(ds)  # one or more times of the output format

    ds = plasma_data.read("run.nc")

Every ``records`` times the buffer is compressed as one block (each variable with the
method that suits the block, :mod:`plasma_data.compression`) and appended, and the file is
closed. So the memory is that of one block, and a run that is killed between two blocks
leaves a file with all blocks before; at most ``records`` times are lost.

In the file the root group holds the attributes, the coordinates and the variables without
``t``; each block is a group of its own, and the root attribute ``plasma_data_blocks``
counts the complete ones. :func:`plasma_data.read` and
:func:`plasma_data.compression.open_dataset` join them again.

Under MPI one rank writes: the others send it their records or do nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

import numpy as np
import scope_profiler as sp

from plasma_data import compression
from plasma_data._lazy import lazy_module
from plasma_data._profiling import PROFILE_TAGS
from plasma_data.compression import BLOCKS, Tolerance, block_name
from plasma_data.output import FormatError, _encodable, check

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = ["OutputWriter"]

#: With the method "auto" every block of this many tries all methods; those between use the
#: one that was the smallest then, which takes a third of the time.
_TRY_EVERY = 16


class OutputWriter:
    """Append records to one compressed netCDF file (:mod:`plasma_data.stream`).

    Parameters
    ----------
    path : str or Path
        The file; one that exists is replaced at the first :meth:`append`.
    compress : float, Tolerance or mapping, optional
        The largest error, as in :func:`plasma_data.write`. A relative one is a share of the
        range of the variable up to the block, so never more than that share of its range
        over the whole run. By default the blocks are stored exactly.
    records : int
        The times per block. More of them compress better and need more memory.
    max_bytes : int
        A block is also written when the buffer reaches this size.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        compress: float | Tolerance | Mapping[str, float | Tolerance] | None = None,
        records: int = 256,
        max_bytes: int = 2**28,
    ) -> None:
        if int(records) < 1 or int(max_bytes) < 1:
            raise ValueError("records and max_bytes must be at least 1")
        # a missing extra is an error here, not after the first block
        compression.check_installed()
        self.path = Path(path)
        self.compress = compress
        self.records = int(records)
        self.max_bytes = int(max_bytes)
        #: the number of blocks and of times in the file
        self.blocks = 0
        self.times = 0
        self._buffer: list[xr.Dataset] = []
        self._last = -math.inf
        self._layout: dict[str, tuple[Any, ...]] = {}
        self._attrs: dict[str, Any] = {}
        self._tolerances: dict[str, Tolerance] = {}
        self._ranges: dict[str, np.ndarray] = {}
        self._methods: dict[str, str] = {}

    @property
    def pending(self) -> int:
        """The number of times in the buffer, not in the file yet."""
        return sum(ds.sizes["t"] for ds in self._buffer)

    def _start(self, static: xr.Dataset) -> None:
        """Make the file, with what does not depend on the time."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        static = static.copy()
        static.attrs = {**_encodable(static.attrs), BLOCKS: 0}
        static.to_netcdf(self.path, engine="h5netcdf")

    def append(self, ds: xr.Dataset) -> None:
        """Add records, and write a block when the buffer is full.

        Parameters
        ----------
        ds : xarray.Dataset
            One or more times in the output format, with the variables, dims and units of
            the first call and later times. The variables without ``t`` are stored once, from the first.
        """
        if "t" not in ds.dims:
            raise FormatError("records need the dim 't'")
        check(ds)
        recorded = [name for name in ds.data_vars if "t" in ds[name].dims]
        new = ds[recorded].drop_vars([name for name in ds.coords if name != "t"])
        layout = {
            str(name): (
                variable.dims,
                tuple(n for d, n in variable.sizes.items() if d != "t"),
                variable.attrs.get("units"),
            )
            for name, variable in new.data_vars.items()
        }
        if not self._layout:
            if self.compress is not None:
                self._tolerances = compression.chosen_tolerances(new, self.compress)
            self._start(ds.drop_vars([*recorded, "t"], errors="ignore"))
            self._layout = layout
        elif layout != self._layout:
            changed = sorted(
                name
                for name in {*layout, *self._layout}
                if layout.get(name) != self._layout.get(name)
            )
            raise FormatError(f"{changed} differ from the first records")
        if not float(ds["t"].values[0]) > self._last:
            raise FormatError(
                f"the time {float(ds['t'].values[0])} is not after the last record, "
                f"{self._last}"
            )
        self._last = float(ds["t"].values[-1])
        self._attrs = dict(ds.attrs)
        self._buffer.append(new.copy(deep=True))
        size = sum(record.nbytes for record in self._buffer)
        if self.pending >= self.records or size >= self.max_bytes:
            self.flush()

    def _block_tolerances(self, block: xr.Dataset) -> dict[str, Tolerance]:
        """Return the absolute error of each variable, from its range up to this block."""
        tolerances = {}
        for name, tolerance in self._tolerances.items():
            if tolerance.absolute is not None:
                tolerances[name] = tolerance
                continue
            ranges = compression.ranges(block[name])
            before = self._ranges.get(name)
            if before is not None:
                ranges[:, 0] = np.fmin(ranges[:, 0], before[:, 0])
                ranges[:, 1] = np.fmax(ranges[:, 1], before[:, 1])
            self._ranges[name] = ranges
            error = tolerance.error_of(ranges)
            if 0.0 < error < math.inf:  # otherwise the block is stored exactly
                tolerances[name] = Tolerance(absolute=error, method=tolerance.method)
        return tolerances

    @sp.profile("plasma_data.OutputWriter.flush", tags=PROFILE_TAGS)
    def flush(self) -> None:
        """Write the buffer as a block, also when it is not full."""
        if not self._buffer:
            return
        import h5netcdf
        import h5py

        joined: dict[Any, Any] = {
            name: (
                self._buffer[0][name].dims,
                np.concatenate(
                    [record[name].values for record in self._buffer],
                    axis=self._buffer[0][name].dims.index("t"),
                ),
                self._buffer[0][name].attrs,
            )
            for name in ["t", *self._layout]
        }
        block = xr.Dataset(joined).set_coords("t")
        tolerances = self._block_tolerances(block)
        if self.blocks % _TRY_EVERY:
            tolerances = {
                key: replace(tolerance, method=self._methods[key])
                if tolerance.method == "auto" and key in self._methods
                else tolerance
                for key, tolerance in tolerances.items()
            }
        out, encoding = compression.compress(block, tolerances)
        # a variable that this block stored exactly tries all methods in the next
        self._methods = compression.methods_of(out)
        name = block_name(self.blocks)
        with h5py.File(self.path, "a") as file:
            if name in file:  # left by a write that failed
                del file[name]
        out.to_netcdf(
            self.path, engine="h5netcdf", mode="a", group=name, encoding=encoding
        )
        # counted last: a block that is not complete is not read
        with h5netcdf.File(self.path, "a") as file:
            for key, value in _encodable(self._attrs).items():
                if key not in file.attrs or np.any(file.attrs[key] != value):
                    file.attrs[key] = value
            file.attrs[BLOCKS] = self.blocks + 1
        self.blocks += 1
        self.times += block.sizes["t"]
        self._buffer = []

    def close(self) -> None:
        """Write what is left in the buffer. More records can still be appended."""
        self.flush()

    def __enter__(self) -> OutputWriter:
        """Return the writer."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Write what is left, also after an error in the ``with`` block."""
        self.close()
