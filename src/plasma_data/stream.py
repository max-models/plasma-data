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

In the file the root group holds the attributes and what does not depend on ``t``, as
netCDF; each block is an HDF5 group of its own, so that adding one takes the same time in a
long file, and the root attribute ``plasma_data_blocks``
counts the complete ones. :func:`plasma_data.read` and
:func:`plasma_data.compression.open_dataset` join them again.

Under MPI one rank writes: the others send it their records or do nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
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
        range up to the block, so never more than that share of the range over the whole
        run. By default the blocks are stored exactly.
    records : int
        The times per block. More of them compress better and need more memory.
    max_bytes : int
        A block is also written when the buffer reaches this size.
    check_format : bool
        Whether the records must follow the output format. Without it any dataset over ``t``
        can be written, and :func:`plasma_data.compression.open_dataset` reads it.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        compress: float | Tolerance | Mapping[str, Any] | None = None,
        records: int = 256,
        max_bytes: int = 2**28,
        check_format: bool = True,
    ) -> None:
        if int(records) < 1 or int(max_bytes) < 1:
            raise ValueError("records and max_bytes must be at least 1")
        # a missing extra is an error here, not after the first block
        compression.check_installed()
        self.path = Path(path)
        self.compress = compress
        self.records = int(records)
        self.max_bytes = int(max_bytes)
        self.check_format = check_format
        #: the number of blocks and of times in the file
        self.blocks = 0
        self.times = 0
        self._buffer: list[xr.Dataset] = []
        self._last = -math.inf
        self._started = False
        #: what does not depend on the time, and the variables that do, of the first records
        self._static: xr.Dataset | None = None
        self._layout: dict[str, tuple[Any, ...]] = {}
        self._attrs: dict[str, Any] = {}
        #: per variable a tolerance for each species; the ranges and methods of each of these
        self._tolerances: dict[str, list[Tolerance | None]] = {}
        self._ranges: dict[tuple[str, int], tuple[float, float]] = {}
        self._methods: dict[tuple[str, int], str] = {}

    @property
    def pending(self) -> int:
        """The number of times in the buffer, not in the file yet."""
        return sum(ds.sizes["t"] for ds in self._buffer)

    def _start(self) -> None:
        """Make the file, with what does not depend on the time, unless it is there."""
        if self._started:
            return
        assert self._static is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        static = self._static.copy()
        static.attrs = {**_encodable(static.attrs), BLOCKS: 0}
        static.to_netcdf(self.path, engine="h5netcdf")
        self._started = True

    def append(self, ds: xr.Dataset) -> None:
        """Add records, and write a block when the buffer is full.

        Parameters
        ----------
        ds : xarray.Dataset
            One or more times in the output format, later than those before, with the
            variables, dims, units and coordinates of the first call; others are a
            ``FormatError``. The variables without ``t`` are stored once, from the first
            call. When writing fails, the records stay in the buffer for the next
            :meth:`flush`.
        """
        if not ds.sizes.get("t"):
            raise FormatError("records need the dim 't', with at least one time")
        if self.check_format:
            check(ds)
        fixed = [name for name in ds.variables if "t" not in ds[name].dims]
        new = ds.drop_vars(fixed)
        static = ds[fixed]
        layout = {
            str(name): (
                variable.dims,
                tuple(n for d, n in variable.sizes.items() if d != "t"),
                variable.attrs.get("units"),
                name in ds.coords,
            )
            for name, variable in new.variables.items()
        }
        if self._static is None:
            others = [
                name for name in new.variables if new[name].dtype.kind not in "biuf"
            ]
            if others:
                raise FormatError(f"{others} over 't' are not numbers")
            if self.compress is not None:
                self._tolerances = compression.chosen_tolerances(
                    ds.drop_vars([n for n in ds.data_vars if n in fixed]), self.compress
                )
        else:
            changed = {
                name
                for name in {*layout, *self._layout}
                if layout.get(name) != self._layout.get(name)
            }
            for name in {*static.coords, *self._static.coords}:
                if name not in static.coords or name not in self._static.coords:
                    changed.add(str(name))
                elif not static[name].variable.equals(self._static[name].variable):
                    changed.add(str(name))
            if changed:
                raise FormatError(f"{sorted(changed)} differ from the first records")
        if not float(ds["t"].values[0]) > self._last:
            raise FormatError(
                f"the time {float(ds['t'].values[0])} is not after the last record, "
                f"{self._last}"
            )
        # from here on the records are the writer's: they stay in the buffer until written
        if self._static is None:
            self._static, self._layout = static.copy(deep=True), layout
        self._last = float(ds["t"].values[-1])
        self._attrs = dict(ds.attrs)
        self._buffer.append(new.copy(deep=True))
        self._start()
        size = sum(record.nbytes for record in self._buffer)
        if self.pending >= self.records or size >= self.max_bytes:
            self.flush()

    def _block_tolerance(
        self,
        key: tuple[str, int],
        part: xr.DataArray,
        tolerance: Tolerance,
        again: bool,
    ) -> Tolerance | None:
        """Return the absolute error of one part; None to keep it exactly in this block."""
        smallest, largest = compression.value_range(part)
        before = self._ranges.get(key, (math.nan, math.nan))
        self._ranges[key] = (
            float(np.fmin(smallest, before[0])),
            float(np.fmax(largest, before[1])),
        )
        error = tolerance.error(*self._ranges[key])
        if not 0.0 < error < math.inf:
            return None
        method = tolerance.method
        if method == "auto" and not again:
            method = self._methods.get(key, method)
        return Tolerance(absolute=error, method=method)

    def _block_tolerances(self, block: xr.Dataset) -> dict[str, list[Tolerance | None]]:
        """Return the absolute errors of the parts, from their ranges up to this block."""
        again = self.blocks % _TRY_EVERY == 0
        return {
            name: [
                None
                if tolerance is None
                else self._block_tolerance((name, index), part, tolerance, again)
                for index, (part, tolerance) in enumerate(
                    zip(compression.split_species(block[name]), tolerances, strict=True)
                )
            ]
            for name, tolerances in self._tolerances.items()
        }

    @sp.profile("plasma_data.OutputWriter.flush", tags=PROFILE_TAGS)
    def flush(self) -> None:
        """Write the buffer as a block, also when it is not full."""
        if not self._buffer:
            return
        import h5py

        self._start()
        block = xr.Dataset(
            {
                name: (
                    first.dims,
                    np.concatenate(
                        [record[name].values for record in self._buffer],
                        axis=first.dims.index("t"),
                    ),
                    first.attrs,
                )
                for name, first in self._buffer[0].variables.items()
            }
        ).set_coords(list(self._buffer[0].coords))
        out, encoding = compression.compress_parts(block, self._block_tolerances(block))
        # a part that this block stored exactly tries all methods in the next
        self._methods = compression.methods_of(out)
        name = block_name(self.blocks)
        with h5py.File(self.path, "a") as file:
            if name in file:  # left by a write that failed
                del file[name]
            compression.write_block(file.create_group(name), out, encoding)
            for key, value in _encodable(self._attrs).items():
                if isinstance(value, np.ndarray) and value.dtype.kind == "U":
                    value = value.astype(h5py.string_dtype())
                if key not in file.attrs or not np.array_equal(file.attrs[key], value):
                    file.attrs[key] = value
            # counted last: a block that is not complete is not read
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
