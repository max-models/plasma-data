"""A catalogue of simulation runs: what produced each run and where its files are.

The raw output of a run (its netCDF files) lives in a private bucket, read with
`rclone <https://rclone.org>`_, under ``raw/<run id>/``, and in a local mirror with the same
layout; the catalogue, in git, has one JSON record per run (:class:`RunRecord`) and a
Parquet table built from them, so the runs can be searched without the files.

=========================  ===========================================================
:func:`register`           hash a run's files, write ``manifest.json`` into the run and
                           its record into the catalogue; optionally upload the run
:func:`search`             the records as a ``pandas.DataFrame``, filtered
:func:`build_table`        write the Parquet table ``runs.parquet`` from the records
:func:`fetch`              copy a run into the mirror and check its checksums
:func:`open`               the run's netCDF files as xarray datasets
:func:`publish`            mark a run as published, with its DOI
=========================  ===========================================================

**Locations.** Each is a parameter, with an environment variable as its default:

- the catalogue (``PLASMA_DATA_CATALOG``), a directory with ``runs/<run id>.json`` and
  ``runs.parquet``;
- the mirror (``PLASMA_DATA_MIRROR``), a directory with ``raw/<run id>/``;
- the remote (``PLASMA_DATA_REMOTE``), where the runs are stored: an rclone remote and prefix
  such as ``"bucket:max-models"``, or a plain local directory (no rclone needed).

A run id is ``<study>/<date>-<hash>``: the date the run was made and the start of the
SHA-256 of its file list, so registering the same files again gives the same id.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from plasma_data._lazy import lazy_module
from plasma_data.compression import open_dataset
from plasma_data.output import _code_version, _source, git_hash

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "ACCESS",
    "CatalogError",
    "RunRecord",
    "build_table",
    "code_versions",
    "fetch",
    "load",
    "open",
    "publish",
    "records",
    "register",
    "search",
]

#: The access levels of a run.
ACCESS = ("private", "published")

#: The name of the manifest written into each run directory.
MANIFEST = "manifest.json"

#: The name of the Parquet table in the catalogue.
TABLE = "runs.parquet"

#: A function running an rclone command line (the default calls ``subprocess.run``).
Runner = Callable[[Sequence[str]], Any]


class CatalogError(ValueError):
    """A run is not in the catalogue, cannot be found, or its files do not match."""


@dataclass
class RunRecord:
    """What produced a run and what it holds: one record of the catalogue.

    Attributes
    ----------
    run_id : str
        ``<study>/<date>-<hash>``, the path of the run in the bucket and the mirror.
    study : str
        The study (or campaign) the run belongs to.
    preset : str
        The preset or case of the study.
    parameters : dict
        The run's parameters (JSON values).
    codes : dict
        ``{code: {"version": ..., "commit": ...}}``, the codes that made the run.
    date : str
        When the run was made, ISO 8601 (UTC).
    host : str
        The machine or cluster it ran on.
    command : str
        The command line that made it.
    files : list of dict
        ``{"name", "size", "sha256"}`` of each file, ``name`` relative to the run.
    scalars : dict
        A few key numbers of the result.
    access : str
        ``"private"`` or ``"published"``.
    doi : str or None
        The DOI of the published copy.
    notes : str
        Free text.
    """

    run_id: str
    study: str
    preset: str
    parameters: dict[str, Any] = field(default_factory=dict)
    codes: dict[str, dict[str, str]] = field(default_factory=dict)
    date: str = ""
    host: str = ""
    command: str = ""
    files: list[dict[str, Any]] = field(default_factory=list)
    scalars: dict[str, Any] = field(default_factory=dict)
    access: str = "private"
    doi: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        """Check the access level."""
        if self.access not in ACCESS:
            raise CatalogError(f"access is {self.access!r}, expected one of {ACCESS}")

    @classmethod
    def from_json(cls, text: str) -> RunRecord:
        """Read a record from its JSON text, ignoring unknown keys.

        Parameters
        ----------
        text : str
            The JSON of a record (a catalogue file or a ``manifest.json``).

        Returns
        -------
        RunRecord
            The record.
        """
        data = json.loads(text)
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})

    def to_json(self) -> str:
        """Return the record as indented JSON, keys in field order.

        Returns
        -------
        str
            The JSON text, ending with a newline.
        """
        return json.dumps(asdict(self), indent=2) + "\n"


def _location(value: str | Path | None, variable: str, what: str) -> str | Path:
    """Return ``value``, or the environment variable ``variable`` when it is None."""
    if value is not None:
        return value
    if os.environ.get(variable):
        return os.environ[variable]
    raise CatalogError(f"no {what}: pass it or set the environment variable {variable}")


def _catalog(catalog: str | Path | None) -> Path:
    """Return the catalogue directory."""
    return Path(_location(catalog, "PLASMA_DATA_CATALOG", "catalogue")).expanduser()


def _mirror(mirror: str | Path | None) -> Path:
    """Return the mirror directory."""
    return Path(_location(mirror, "PLASMA_DATA_MIRROR", "mirror")).expanduser()


def _is_rclone(remote: str | Path) -> bool:
    """Whether ``remote`` names an rclone remote (``name:path``) rather than a directory."""
    if isinstance(remote, Path):
        return False
    match = re.match(r"^(:?[\w.\- ]*):", remote)
    # a single letter before the colon is a Windows drive
    return match is not None and len(match.group(1)) != 1


def _join(remote: str | Path, *parts: str) -> str | Path:
    """Join path parts to a remote, rclone or local."""
    if not _is_rclone(remote):
        return Path(remote).expanduser().joinpath(*parts)
    text = str(remote)
    sep = "" if text.endswith((":", "/")) else "/"
    return text + sep + "/".join(parts)


def _rclone(command: Sequence[str]) -> None:
    """Run an rclone command line, raising on failure."""
    subprocess.run(list(command), check=True)


def _copy(source: str | Path, target: str | Path, runner: Runner | None) -> None:
    """Copy the directory ``source`` into ``target``, with rclone if either is remote."""
    if _is_rclone(source) or _is_rclone(target):
        (runner or _rclone)(["rclone", "copy", str(source), str(target)])
        return
    if not Path(source).is_dir():
        raise CatalogError(f"{source} does not exist")
    shutil.copytree(source, target, dirs_exist_ok=True)


def _sha256(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files(run_dir: Path) -> list[dict[str, Any]]:
    """Return name, size and SHA-256 of the files of a run, the manifest left out."""
    entries = []
    for path in sorted(run_dir.rglob("*")):
        name = path.relative_to(run_dir).as_posix()
        if path.is_file() and name != MANIFEST:
            entries.append(
                {"name": name, "size": path.stat().st_size, "sha256": _sha256(path)}
            )
    return entries


def _attributes(run_dir: Path, files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the global attributes of the run's netCDF files that can be read."""
    attributes = []
    for entry in files:
        if not entry["name"].endswith(".nc"):
            continue
        try:
            with xr.open_dataset(run_dir / entry["name"]) as ds:
                attributes.append(dict(ds.attrs))
        except Exception:  # a file xarray cannot read has no provenance
            continue
    return attributes


def code_versions(codes: Iterable[str]) -> dict[str, dict[str, str]]:
    """Return the version and git commit of each code, as installed or imported.

    The commit is that of the checkout the package imports from (an imported module
    counts as it is, so a worktree first on ``PYTHONPATH`` is the one read), as in
    :func:`plasma_data.output.provenance`.

    Parameters
    ----------
    codes : iterable of str
        Distribution names, e.g. ``["picnic", "plasma-data"]``.

    Returns
    -------
    dict of str to dict
        ``{code: {"version": ..., "commit": ...}}``; ``"unknown"`` where not found.
    """
    versions = {}
    for code in codes:
        source = _source(code)
        versions[code] = {
            "version": _code_version(code),
            "commit": "unknown" if source is None else git_hash(source),
        }
    return versions


def _provenance(attributes: list[dict[str, Any]]) -> tuple[dict[str, dict], str]:
    """Return the codes and the earliest ``created`` date in the files' provenance."""
    codes: dict[str, dict[str, str]] = {}
    dates = []
    for attrs in attributes:
        if "code" in attrs:
            codes[str(attrs["code"])] = {
                "version": str(attrs.get("code_version", "unknown")),
                "commit": str(attrs.get("git_hash", "unknown")),
            }
        if "created" in attrs:
            dates.append(str(attrs["created"]))
    return codes, min(dates, default="")


def _run_id(study: str, date: str, files: list[dict[str, Any]]) -> str:
    """Return ``<study>/<date>-<hash>`` from the date and the file list."""
    listing = "\n".join(f"{entry['name']} {entry['sha256']}" for entry in files)
    digest = hashlib.sha256(listing.encode()).hexdigest()[:8]
    return f"{study}/{date[:10]}-{digest}"


def _record_path(catalog: Path, run_id: str) -> Path:
    """Return the JSON file of a run in the catalogue."""
    return catalog / "runs" / f"{run_id}.json"


def _save(record: RunRecord, catalog: Path) -> Path:
    """Write a record into the catalogue."""
    path = _record_path(catalog, record.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.to_json())
    return path


def load(run_id: str, *, catalog: str | Path | None = None) -> RunRecord:
    """Return the record of a run.

    Parameters
    ----------
    run_id : str
        The run id.
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).

    Returns
    -------
    RunRecord
        The record.

    Raises
    ------
    CatalogError
        When the run is not in the catalogue.
    """
    path = _record_path(_catalog(catalog), run_id)
    if not path.is_file():
        raise CatalogError(f"run {run_id!r} is not in the catalogue {path.parents[1]}")
    return RunRecord.from_json(path.read_text())


def records(catalog: str | Path | None = None) -> list[RunRecord]:
    """Return all records of a catalogue, sorted by run id.

    Parameters
    ----------
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).

    Returns
    -------
    list of RunRecord
        The records.
    """
    root = _catalog(catalog) / "runs"
    found = [RunRecord.from_json(path.read_text()) for path in root.rglob("*.json")]
    return sorted(found, key=lambda record: record.run_id)


def register(
    run_dir: str | Path,
    *,
    study: str,
    preset: str,
    parameters: Mapping[str, Any] | None = None,
    scalars: Mapping[str, Any] | None = None,
    codes: Iterable[str] = (),
    command: str | None = None,
    host: str | None = None,
    notes: str = "",
    catalog: str | Path | None = None,
    remote: str | Path | None = None,
    upload: bool = False,
    runner: Runner | None = None,
) -> RunRecord:
    """Register a run: hash its files, write its manifest and its catalogue record.

    The codes and the date come from the provenance attributes of the run's netCDF
    files (:func:`plasma_data.output.provenance`) where they have them; ``codes`` adds the
    codes looked up now (:func:`code_versions`), and the date falls back to the newest
    file's modification time. Registering a run again rewrites its record, keeping the
    access level and DOI.

    Parameters
    ----------
    run_dir : str or Path
        The directory with the run's files.
    study : str
        The study the run belongs to.
    preset : str
        The preset or case.
    parameters : mapping, optional
        The run's parameters (JSON values).
    scalars : mapping, optional
        A few key numbers of the result (JSON values).
    codes : iterable of str, optional
        More codes to record, by distribution name.
    command : str, optional
        The command line that made the run (default this process's).
    host : str, optional
        The machine or cluster (default the host name).
    notes : str, optional
        Free text.
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).
    remote : str or Path, optional
        Where to upload the run (default ``PLASMA_DATA_REMOTE`` when ``upload``).
    upload : bool, optional
        Whether to copy the run (with its manifest) to ``<remote>/raw/<run id>/``.
    runner : callable, optional
        Runs the rclone command line (default ``subprocess.run``); for tests.

    Returns
    -------
    RunRecord
        The record written.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise CatalogError(f"{run_dir} is not a directory")
    files = _files(run_dir)
    if not files:
        raise CatalogError(f"{run_dir} has no files")
    found, date = _provenance(_attributes(run_dir, files))
    if not date:
        newest = max((run_dir / entry["name"]).stat().st_mtime for entry in files)
        date = datetime.fromtimestamp(newest, timezone.utc).isoformat(
            timespec="seconds"
        )
    root = _catalog(catalog)
    record = RunRecord(
        run_id=_run_id(study, date, files),
        study=study,
        preset=preset,
        parameters=dict(parameters or {}),
        codes={**code_versions(name for name in codes if name not in found), **found},
        date=date,
        host=socket.gethostname() if host is None else host,
        command=shlex.join(sys.argv) if command is None else command,
        files=files,
        scalars=dict(scalars or {}),
        notes=notes,
    )
    if _record_path(root, record.run_id).is_file():
        previous = load(record.run_id, catalog=root)
        record.access, record.doi = previous.access, previous.doi
    (run_dir / MANIFEST).write_text(record.to_json())
    _save(record, root)
    if upload:
        target = _location(remote, "PLASMA_DATA_REMOTE", "remote")
        _copy(run_dir, _join(target, "raw", *record.run_id.split("/")), runner)
    return record


def _flatten(value: Any) -> Any:
    """Return a table cell: lists and dicts as JSON text, other values as they are."""
    return json.dumps(value) if isinstance(value, list | dict) else value


def search(catalog: str | Path | None = None, **filters: Any) -> pd.DataFrame:
    """Return the runs of a catalogue as a table, one row per run.

    The columns are ``run_id``, ``study``, ``preset``, ``date``, ``host``,
    ``command``, ``access``, ``doi``, ``notes``, ``num_files`` and ``size`` (bytes),
    then ``parameters.<name>``, ``scalars.<name>`` and ``codes.<code>.version`` /
    ``codes.<code>.commit``.

    Parameters
    ----------
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).
    **filters
        ``column=value`` keeps the rows with that value; the value may also be a list,
        tuple or set (any of them) or a function of the column returning booleans. A
        name that is not a column is looked up as ``parameters.<name>``, then
        ``scalars.<name>``.

    Returns
    -------
    pandas.DataFrame
        The matching runs, sorted by run id.

    Raises
    ------
    CatalogError
        When a filter names no column.
    """
    import pandas as pd

    rows = []
    for record in records(catalog):
        row = asdict(record)
        files = row.pop("files")
        row["num_files"] = len(files)
        row["size"] = sum(entry["size"] for entry in files)
        rows.append(row)
    table = pd.json_normalize(rows) if rows else pd.DataFrame(columns=["run_id"])
    for name, wanted in filters.items():
        column = next(
            (c for c in (name, f"parameters.{name}", f"scalars.{name}") if c in table),
            None,
        )
        if column is None:
            if table.empty:
                continue
            raise CatalogError(f"no column {name!r} to filter on")
        values = pd.Series(table[column])
        if callable(wanted):
            keep = wanted(values)
        elif isinstance(wanted, list | tuple | set):
            keep = values.isin(list(wanted))
        else:
            keep = values == wanted
        table = pd.DataFrame(table.loc[keep])
    return table.reset_index(drop=True)


def build_table(catalog: str | Path | None = None) -> Path:
    """Write the Parquet table of a catalogue, ``runs.parquet``, from its records.

    Needs pyarrow (the ``catalog`` extra). Columns whose values have mixed types are
    written as text, lists and dicts as JSON text.

    Parameters
    ----------
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).

    Returns
    -------
    Path
        The table written.
    """
    table = search(catalog)
    for column in table.columns:
        values = table[column].map(_flatten)
        kinds = {type(v) for v in values if v is not None and v == v}
        table[column] = values.astype(str) if len(kinds) > 1 else values
    path = _catalog(catalog) / TABLE
    table.to_parquet(path, index=False)
    return path


def _valid(run_dir: Path, record: RunRecord) -> list[str]:
    """Return the files of a record that are missing in ``run_dir`` or do not match."""
    bad = []
    for entry in record.files:
        path = run_dir / entry["name"]
        if (
            not path.is_file()
            or path.stat().st_size != entry["size"]
            or _sha256(path) != entry["sha256"]
        ):
            bad.append(entry["name"])
    return bad


def fetch(
    run_id: str,
    *,
    catalog: str | Path | None = None,
    remote: str | Path | None = None,
    mirror: str | Path | None = None,
    runner: Runner | None = None,
) -> Path:
    """Copy a run into the mirror and check its files against the record.

    Nothing is copied when the mirror already holds the run with the right checksums.

    Parameters
    ----------
    run_id : str
        The run id.
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).
    remote : str or Path, optional
        Where the run is stored (default ``PLASMA_DATA_REMOTE``).
    mirror : str or Path, optional
        The local mirror (default ``PLASMA_DATA_MIRROR``).
    runner : callable, optional
        Runs the rclone command line (default ``subprocess.run``); for tests.

    Returns
    -------
    Path
        The run's directory in the mirror, ``<mirror>/raw/<run id>``.

    Raises
    ------
    CatalogError
        When the copied files do not match the record.
    """
    record = load(run_id, catalog=catalog)
    local = _mirror(mirror) / "raw" / Path(*run_id.split("/"))
    if not _valid(local, record):
        return local
    source = _join(
        _location(remote, "PLASMA_DATA_REMOTE", "remote"), "raw", *run_id.split("/")
    )
    local.mkdir(parents=True, exist_ok=True)
    _copy(source, local, runner)
    bad = _valid(local, record)
    if bad:
        raise CatalogError(f"run {run_id!r}: {', '.join(bad)} missing or corrupt")
    return local


def open(  # read as catalog.open, next to xarray.open_dataset
    run_id: str,
    name: str | None = None,
    *,
    catalog: str | Path | None = None,
    remote: str | Path | None = None,
    mirror: str | Path | None = None,
    runner: Runner | None = None,
    **kwargs: Any,
) -> dict[str, xr.Dataset] | xr.Dataset:
    """Open the netCDF files of a run, fetching it into the mirror first if needed.

    Parameters
    ----------
    run_id : str
        The run id.
    name : str, optional
        One file, by its name without ``.nc`` (e.g. ``"target"``); default all.
    catalog, remote, mirror, runner
        As for :func:`fetch`; the remote is needed only when the mirror lacks the run.
    **kwargs
        Passed to ``xarray.open_dataset``.

    Returns
    -------
    dict of str to xarray.Dataset, or xarray.Dataset
        ``{name: dataset}`` for every ``.nc`` file (opened lazily), or the one named, with
        compressed variables decoded (:func:`plasma_data.compression.open_dataset`).
    """
    record = load(run_id, catalog=catalog)
    local = _mirror(mirror) / "raw" / Path(*run_id.split("/"))
    if _valid(local, record):
        local = fetch(
            run_id, catalog=catalog, remote=remote, mirror=mirror, runner=runner
        )
    names = [e["name"][:-3] for e in record.files if e["name"].endswith(".nc")]
    if name is not None:
        if name not in names:
            raise CatalogError(f"run {run_id!r} has no file {name}.nc: {names}")
        return open_dataset(local / f"{name}.nc", **kwargs)
    return {stem: open_dataset(local / f"{stem}.nc", **kwargs) for stem in names}


def publish(run_id: str, doi: str, *, catalog: str | Path | None = None) -> RunRecord:
    """Mark a run as published, with the DOI of its public copy.

    The upload to the public repository (Zenodo, Recherche Data Gouv) is not done here.

    Parameters
    ----------
    run_id : str
        The run id.
    doi : str
        The DOI, e.g. ``"10.5281/zenodo.1234567"``.
    catalog : str or Path, optional
        The catalogue (default ``PLASMA_DATA_CATALOG``).

    Returns
    -------
    RunRecord
        The updated record.
    """
    root = _catalog(catalog)
    record = load(run_id, catalog=root)
    record.access, record.doi = "published", doi
    _save(record, root)
    return record
