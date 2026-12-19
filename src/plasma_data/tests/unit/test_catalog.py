import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from plasma_data import catalog, provenance
from plasma_data.catalog import CatalogError, RunRecord


def _run(directory, value=1.0, created="2026-12-01T10:00:00+00:00"):
    """A run directory with a dataset carrying provenance and a log file."""
    directory.mkdir(parents=True)
    ds = xr.Dataset({"potential": ("x", np.full(4, value), {"units": "V"})})
    ds.attrs.update(provenance("plasma-data", "nx: 4"), created=created)
    ds.attrs["git_hash"] = "abc123"
    ds.to_netcdf(directory / "target.nc")
    (directory / "logs").mkdir()
    (directory / "logs" / "run.log").write_text("done\n")
    return directory


@pytest.fixture
def places(tmp_path, monkeypatch):
    """The catalogue, mirror and remote as environment variables, all local."""
    paths = {name: tmp_path / name for name in ("catalog", "mirror", "remote")}
    for name, path in paths.items():
        monkeypatch.setenv(f"PLASMA_DATA_{name.upper()}", str(path))
    return paths


def _register(run_dir, **kwargs):
    options = {
        "study": "sputtering",
        "preset": "base",
        "parameters": {"nx": 4, "voltage": -400.0},
        "scalars": {"current": 1.5},
        "command": "python run.py",
        "host": "laptop",
    }
    return catalog.register(run_dir, **{**options, **kwargs})


def test_register_writes_manifest_and_record(tmp_path, places):
    run_dir = _run(tmp_path / "run")
    record = _register(run_dir, codes=["numpy"])
    assert record.run_id.startswith("sputtering/2026-12-01-")
    assert record.date == "2026-12-01T10:00:00+00:00"
    assert record.codes["plasma-data"]["commit"] == "abc123"
    assert record.codes["numpy"]["version"] != "unknown"
    assert [entry["name"] for entry in record.files] == ["logs/run.log", "target.nc"]
    assert record.files[0]["size"] == 5
    manifest = RunRecord.from_json((run_dir / "manifest.json").read_text())
    assert manifest == record
    assert catalog.load(record.run_id) == record
    # registering again gives the same id, and does not hash the manifest
    assert _register(run_dir).run_id == record.run_id


def test_register_without_provenance_uses_the_file_dates(tmp_path, places):
    run_dir = tmp_path / "plain"
    run_dir.mkdir()
    (run_dir / "broken.nc").write_text("not netcdf")
    record = _register(run_dir, command=None, host=None)
    assert record.codes == {}
    assert record.date[:4].isdigit()
    assert record.command and record.host


def test_register_rejects_missing_or_empty_dirs(tmp_path, places):
    with pytest.raises(CatalogError, match="not a directory"):
        _register(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(CatalogError, match="no files"):
        _register(tmp_path / "empty")


def test_locations_must_be_given(tmp_path, monkeypatch):
    monkeypatch.delenv("PLASMA_DATA_CATALOG", raising=False)
    with pytest.raises(CatalogError, match="PLASMA_DATA_CATALOG"):
        catalog.records()


def test_record_checks_access_and_ignores_unknown_keys():
    with pytest.raises(CatalogError, match="access"):
        RunRecord("s/x", "s", "p", access="secret")
    text = json.dumps({"run_id": "s/x", "study": "s", "preset": "p", "extra": 1})
    assert RunRecord.from_json(text).preset == "p"


def test_upload_fetch_and_open_with_a_local_remote(tmp_path, places):
    run_dir = _run(tmp_path / "run")
    record = _register(run_dir, upload=True)
    stored = places["remote"] / "raw" / record.run_id
    assert (stored / "manifest.json").is_file()
    assert (stored / "logs" / "run.log").is_file()

    local = catalog.fetch(record.run_id)
    assert (
        local == places["mirror"] / "raw" / "sputtering" / record.run_id.split("/")[1]
    )
    assert (local / "target.nc").is_file()
    # already there and valid: nothing is copied, even without a remote
    shutil.rmtree(places["remote"])
    assert catalog.fetch(record.run_id) == local

    datasets = catalog.open(record.run_id)
    assert list(datasets) == ["target"]
    single = catalog.open(record.run_id, "target")
    assert float(single["potential"][0]) == 1.0
    single.close()
    datasets["target"].close()
    with pytest.raises(CatalogError, match="no file"):
        catalog.open(record.run_id, "fates")


def test_fetch_detects_corrupt_files_and_missing_runs(tmp_path, places):
    run_dir = _run(tmp_path / "run")
    record = _register(run_dir, upload=True)
    (places["remote"] / "raw" / record.run_id / "logs" / "run.log").write_text("bad\n")
    with pytest.raises(CatalogError, match="logs/run.log"):
        catalog.fetch(record.run_id)
    shutil.rmtree(places["remote"])
    shutil.rmtree(places["mirror"])
    with pytest.raises(CatalogError, match="does not exist"):
        catalog.open(record.run_id)
    with pytest.raises(CatalogError, match="not in the catalogue"):
        catalog.fetch("sputtering/1999-01-01-00000000")


def test_rclone_remote_goes_through_the_runner(tmp_path, places):
    calls = []

    def runner(command):
        calls.append(list(command))
        if command[2].startswith("bucket:"):  # a download: copy from the local stand-in
            shutil.copytree(run_dir, command[3], dirs_exist_ok=True)

    run_dir = _run(tmp_path / "run")
    record = _register(run_dir, remote="bucket:max-models", upload=True, runner=runner)
    assert calls[0] == [
        "rclone",
        "copy",
        str(run_dir),
        f"bucket:max-models/raw/{record.run_id}",
    ]
    local = catalog.fetch(record.run_id, remote="bucket:", runner=runner)
    assert calls[1][2] == f"bucket:raw/{record.run_id}"
    assert (local / "target.nc").is_file()


def test_default_runner_calls_rclone(monkeypatch):
    seen = {}

    def run(command, check):
        seen.update(command=command, check=check)

    monkeypatch.setattr(catalog.subprocess, "run", run)
    catalog._copy("remote:a", Path("b"), None)
    assert seen == {"command": ["rclone", "copy", "remote:a", "b"], "check": True}


@pytest.mark.parametrize(
    ("remote", "rclone"),
    [
        ("r2:bucket/raw", True),
        (":s3:bucket", True),
        ("C:/data", False),
        ("/tmp/remote", False),
        (Path("x:y"), False),
    ],
)
def test_rclone_remotes_are_told_from_directories(remote, rclone):
    assert catalog._is_rclone(remote) is rclone


def test_search_filters_and_table(tmp_path, places):
    first = _register(_run(tmp_path / "a"))
    second = _register(
        _run(tmp_path / "b", value=2.0),
        preset="high",
        parameters={"nx": 8, "voltage": -500.0, "gas": "argon", "grid": [8, 8]},
        scalars={"current": 3.0},
    )
    table = catalog.search()
    assert list(table["run_id"]) == sorted([first.run_id, second.run_id])
    assert {"parameters.nx", "scalars.current", "codes.plasma-data.commit"} <= set(
        table
    )
    assert table["num_files"].tolist() == [2, 2]
    assert list(catalog.search(preset="high")["run_id"]) == [second.run_id]
    assert len(catalog.search(nx=[4, 8])) == 2
    assert len(catalog.search(current=lambda column: column > 2)) == 1
    with pytest.raises(CatalogError, match="no column"):
        catalog.search(colour="red")

    catalog.publish(first.run_id, "10.5281/zenodo.1")
    assert catalog.load(first.run_id).access == "published"
    # registering again keeps the publication
    assert _register(tmp_path / "a").doi == "10.5281/zenodo.1"

    path = catalog.build_table()
    stored = pd.read_parquet(path)
    assert len(stored) == 2
    assert stored["doi"].tolist()[0] == "10.5281/zenodo.1"


def test_search_of_an_empty_catalogue(places):
    assert catalog.search(study="none").empty
