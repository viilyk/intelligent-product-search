import sys
from datetime import datetime, timedelta
from importlib.metadata import version

from intelligent_product_search.benchmarking import environment


def test_environment_records_required_metadata_and_git_status(monkeypatch, tmp_path):
    commands = {
        ("git", "rev-parse", "HEAD"): "example-commit\n",
        ("git", "status", "--porcelain"): " M example.py\n",
    }

    def run(args, *, cwd, capture_output, text, check, timeout):
        assert cwd == tmp_path
        return environment.subprocess.CompletedProcess(args, 0, stdout=commands[tuple(args)])

    monkeypatch.setattr(environment.subprocess, "run", run)
    monkeypatch.setattr(environment, "_get_cpu_model", lambda: "example CPU")
    monkeypatch.setattr(environment, "_get_total_ram_bytes", lambda: 1024)
    monkeypatch.setattr(environment.os, "cpu_count", lambda: 4)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)

    metadata = environment.collect_environment(tmp_path)
    assert set(metadata) == {"timestamp_utc", "system", "hardware", "software", "threading", "git"}
    assert datetime.fromisoformat(metadata["timestamp_utc"]).utcoffset() == timedelta(0)
    assert set(metadata["system"]) == {"os", "os_release", "os_version", "architecture"}
    assert metadata["hardware"] == {
        "cpu_model": "example CPU", "logical_cpu_count": 4, "total_ram_bytes": 1024,
    }
    assert metadata["software"] == {
        "python": environment.platform.python_version(),
        "python_implementation": environment.platform.python_implementation(),
        "python_executable": sys.executable,
        "numpy": version("numpy"),
        "pandas": version("pandas"),
    }
    assert set(metadata["threading"]) == {
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    }
    assert metadata["threading"]["OMP_NUM_THREADS"] == "2"
    assert metadata["threading"]["MKL_NUM_THREADS"] is None
    assert metadata["git"] == {"commit": "example-commit", "dirty": True}


def test_environment_uses_null_for_unavailable_hardware_and_git(monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        raise OSError("information unavailable")

    monkeypatch.setattr(environment.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(environment.platform, "processor", lambda: "")
    monkeypatch.setattr(environment.os, "cpu_count", lambda: None)
    monkeypatch.setattr(environment.os, "sysconf", unavailable, raising=False)
    monkeypatch.setattr(environment.subprocess, "run", unavailable)

    metadata = environment.collect_environment(tmp_path)
    assert metadata["hardware"] == {
        "cpu_model": None, "logical_cpu_count": None, "total_ram_bytes": None,
    }
    assert metadata["git"] == {"commit": None, "dirty": None}
