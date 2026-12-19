import numpy as np
import pytest
import xarray as xr

from plasma_data.cli import main


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    for name in ("catalog", "mirror", "remote"):
        monkeypatch.setenv(f"PLASMA_DATA_{name.upper()}", str(tmp_path / name))
    directory = tmp_path / "run"
    directory.mkdir()
    ds = xr.Dataset({"potential": ("x", np.zeros(3), {"units": "V"})})
    ds.to_netcdf(directory / "target.nc")
    return directory


def test_runs_commands(run_dir, capsys):
    args = ["runs", "register", str(run_dir), "--study", "demo", "--preset", "base"]
    args += ["--param", "nx=3", "gas=argon", "--scalar", "current=1.5", "--upload"]
    assert main(args) == 0
    run_id = capsys.readouterr().out.strip()
    assert run_id.startswith("demo/")

    assert main(["runs", "search", "nx=3"]) == 0
    assert run_id in capsys.readouterr().out
    assert main(["runs", "fetch", run_id]) == 0
    assert capsys.readouterr().out.strip().endswith(run_id.split("/")[1])
    assert main(["runs", "open", run_id]) == 0
    assert "potential" in capsys.readouterr().out
    assert main(["runs", "open", run_id, "target"]) == 0
    assert capsys.readouterr().out.startswith("target:")
    assert main(["runs", "table"]) == 0
    assert capsys.readouterr().out.strip().endswith("runs.parquet")
    assert main(["runs", "publish", run_id, "10.1/x"]) == 0
    assert "published" in capsys.readouterr().out


def test_errors(run_dir, capsys):
    assert main(["runs", "fetch", "demo/none"]) == 1
    assert "not in the catalogue" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="key=value"):
        main(["runs", "search", "nx"])
