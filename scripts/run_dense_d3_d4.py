"""Run the prioritized D3/D4 encoding and validation queue on CPU."""

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_IDS = (
    "d3_e5_f5",
    "d3_minilm_f5",
    "d4_e5_f4",
    "d4_e5_f7",
    "d4_e5_f6",
)
ARTIFACTS = (
    "config.json",
    "dataset.json",
    "environment.json",
    "predictions.csv",
    "query_metrics.csv",
    "aggregate_metrics.csv",
    "retrieval_summary.json",
    "benchmark.json",
    "latency.csv",
)


def main() -> int:
    failed = []
    for config_id in CONFIG_IDS:
        config_path = PROJECT_ROOT / "configs/dense" / f"{config_id}.json"
        output = PROJECT_ROOT / "results/dense" / config_id
        stage = "checking result directory"
        try:
            if output.exists():
                for name in ARTIFACTS:
                    artifact = output / name
                    if not artifact.is_file() or artifact.stat().st_size == 0:
                        raise ValueError(f"Incomplete existing result: {artifact}")
                saved_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if saved_config != config:
                    raise ValueError(f"Existing result configuration differs: {output}")
                print(f"{config_id}: keeping completed results", flush=True)
                continue

            for script, stage in (
                ("encode_catalog.py", "catalog encoding"),
                ("run_dense.py", "validation evaluation"),
            ):
                print(f"{config_id}: {stage}", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(PROJECT_ROOT / "scripts" / script),
                        "--config",
                        str(config_path),
                    ],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            failed.append(config_id)
            print(f"{config_id}: {stage} failed: {error}", file=sys.stderr, flush=True)

    if failed:
        print(f"Failed configurations: {', '.join(failed)}", file=sys.stderr, flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
