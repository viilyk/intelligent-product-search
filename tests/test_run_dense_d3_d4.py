import json
import subprocess
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]
PRIORITY = ["d3_e5_f5", "d3_minilm_f5", "d4_e5_f4", "d4_e5_f7", "d4_e5_f6"]


def test_queue_resumes_and_continues_after_failures(tmp_path, monkeypatch, capsys):
    main = run_path(str(ROOT / "scripts/run_dense_d3_d4.py"))["main"]
    monkeypatch.setitem(main.__globals__, "PROJECT_ROOT", tmp_path)
    artifacts = main.__globals__["ARTIFACTS"]
    configs = tmp_path / "configs/dense"
    configs.mkdir(parents=True)
    for name in PRIORITY:
        (configs / f"{name}.json").write_text(json.dumps({"config_id": name}))

    def publish(name):
        output = tmp_path / "results/dense" / name
        output.mkdir(parents=True)
        for artifact in artifacts:
            (output / artifact).write_text(
                (configs / f"{name}.json").read_text() if artifact == "config.json" else "data"
            )
        return output

    already_completed = publish(PRIORITY[0])
    calls = []
    failures = {(PRIORITY[1], "encode_catalog.py"), (PRIORITY[2], "run_dense.py")}

    def run(command, *, cwd, check):
        assert cwd == tmp_path and check
        script = Path(command[2]).name
        name = Path(command[-1]).stem
        calls.append((name, script))
        if (name, script) in failures:
            raise subprocess.CalledProcessError(1, command)
        if script == "run_dense.py":
            publish(name)

    monkeypatch.setattr(subprocess, "run", run)
    assert main() == 1
    assert calls == [
        (PRIORITY[1], "encode_catalog.py"),
        (PRIORITY[2], "encode_catalog.py"),
        (PRIORITY[2], "run_dense.py"),
        (PRIORITY[3], "encode_catalog.py"),
        (PRIORITY[3], "run_dense.py"),
        (PRIORITY[4], "encode_catalog.py"),
        (PRIORITY[4], "run_dense.py"),
    ]
    assert (already_completed / "predictions.csv").read_text() == "data"
    assert f"Failed configurations: {PRIORITY[1]}, {PRIORITY[2]}" in capsys.readouterr().err

    calls.clear()
    failures.clear()
    assert main() == 0
    assert calls == [
        (PRIORITY[1], "encode_catalog.py"),
        (PRIORITY[1], "run_dense.py"),
        (PRIORITY[2], "encode_catalog.py"),
        (PRIORITY[2], "run_dense.py"),
    ]

    incomplete = already_completed / "latency.csv"
    incomplete.write_text("")
    calls.clear()
    assert main() == 1
    assert not calls and incomplete.read_text() == ""
    assert "Incomplete existing result" in capsys.readouterr().err
