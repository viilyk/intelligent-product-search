"""Run isolated CPU benchmarks for the saved validation retrieval shortlist."""

import argparse
import csv
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
SHORTLIST = (
    "h2_l500_a50_rrf_k60",
    "h2_l200_a50_rrf_k60",
    "h2_l100_a50_rrf_k30",
    "h1_l50_a75_score",
    "h2_l200_a50_score",
    "h1_l500_a50_rrf_k30",
    "h5_l200_a50_rrf_k60",
    "s3_bm25_f6_v_p5b_l50",
    "s3_bm25_f4_p5b_l50",
    "d4_e5_f6_l50",
    "d1_minilm_f1_l50",
)
R5_SHORTLIST = (
    "r5-free-d3_l500_a50_score",
    "r5-free-d3_l100_a50_rrf_k60",
    "r5-free-b3_l200_a50_rrf_k30",
    "r5-aware-d3_l200_a75_score",
    "r5-aware-d3_l100_a50_rrf_k60",
    "r5-aware-d3_l200_a50_rrf_k30",
    "r5-aware-d3_l500_a50_score",
    "h2_l500_a50_rrf_k60",
    "h2_l100_a50_rrf_k30",
    "h1_l200_a50_rrf_k30",
    "s4_f5_v_k1.5_b0.25_l500",
    "s4_f5-c_v_k1.5_b0.25_l500",
    "s3_bm25_f6_v_p5b_l500",
)
THREAD_ENV = {
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
}
TORCH_THREADS = {"intra_op": 2, "inter_op": 1}
PHASES = ("parity", "end_to_end", "components", "rss")
RSS_MARKERS = ("initialization_start", "initialized", "online_start", "online_end")
RSS_INTERVAL_SECONDS = 0.010


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def _rss_report(samples):
    boundaries = {marker: rss for _, _, marker, rss in samples if marker}
    if set(boundaries) != set(RSS_MARKERS):
        raise ValueError("Incomplete RSS phase boundaries.")
    return {
        "sampler": "psutil.Process.memory_info().rss",
        "target_interval_ms": RSS_INTERVAL_SECONDS * 1000,
        "baseline_rss_bytes": boundaries["initialization_start"],
        "initialized_rss_bytes": boundaries["initialized"],
        "initialization_peak_rss_bytes": max(
            rss for _, phase, _, rss in samples if phase == "initialization"
        ),
        "online_peak_rss_bytes": max(rss for _, phase, _, rss in samples if phase == "online"),
        "n_samples": len(samples),
    }


def _watch_rss(process, directory):
    import psutil

    worker = psutil.Process(process.pid)
    samples = []
    errors = []
    stop = Event()
    lock = Lock()
    phase = None

    def sample(current, marker=None):
        rss = worker.memory_info().rss
        samples.append((perf_counter_ns(), current, marker, rss))

    def poll():
        while not stop.wait(RSS_INTERVAL_SECONDS):
            with lock:
                if phase is not None:
                    try:
                        sample(phase)
                    except (psutil.Error, OSError) as exc:
                        errors.append(str(exc))
                        return

    thread = Thread(target=poll, daemon=True)
    thread.start()
    markers = []
    try:
        for response in process.stdout:
            marker = response.strip()
            if len(markers) >= len(RSS_MARKERS) or marker != RSS_MARKERS[len(markers)]:
                raise ValueError(f"Unexpected RSS phase marker: {marker!r}")
            markers.append(marker)
            with lock:
                current = "initialization" if len(markers) <= 2 else "online"
                sample(current, marker)
                phase = current if len(markers) in (1, 3) else None
            process.stdin.write("ok\n")
            process.stdin.flush()
    finally:
        stop.set()
        thread.join()
    if errors:
        raise RuntimeError(f"RSS sampling failed: {errors[0]}")
    if process.wait():
        raise RuntimeError(f"RSS worker exited with status {process.returncode}.")
    stats = _rss_report(samples)
    with (directory / "rss_samples.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("monotonic_ns", "phase", "boundary", "rss_bytes"))
        writer.writerows(samples)
    _write_json(directory / "rss_summary.json", stats)


def _worker_command(args, config_id, phase, directory):
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker-phase",
        phase,
        "--config-id",
        config_id,
        "--output-dir",
        str(directory),
    ]
    for name in ("configs_dir", "results_dir", "data_dir", "splits_dir", "indexes_dir"):
        command.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    if getattr(args, "r5", False):
        command.extend(("--r5", "--output-budget", str(args.output_budget)))
        if args.sparse_results_dir is not None:
            command.extend(("--sparse-results-dir", str(args.sparse_results_dir)))
    if args.smoke:
        command.append("--smoke")
    return command


def _run_isolated(args, config_id, phase, directory):
    env = {**os.environ, **THREAD_ENV, "HF_HUB_OFFLINE": "1"}
    command = _worker_command(args, config_id, phase, directory)
    is_rss = phase == "rss"
    log = directory / f"{phase}.log"
    try:
        with (
            log.open("x", encoding="utf-8") as file,
            subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.PIPE if is_rss else subprocess.DEVNULL,
                stdout=subprocess.PIPE if is_rss else file,
                stderr=file,
                text=True,
            ) as process,
        ):
            try:
                if is_rss:
                    _watch_rss(process, directory)
                elif process.wait():
                    raise RuntimeError(f"Worker exited with status {process.returncode}.")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        report = json.loads((directory / f"{phase}.json").read_text(encoding="utf-8"))
        if report["threads"]["inconsistencies"]:
            raise ValueError(
                f"Observable thread settings differ: {report['threads']['inconsistencies']}"
            )
        return report
    except Exception as exc:
        raise RuntimeError(f"{config_id} {phase}: {exc} See {log}.") from exc


def _frontier(records, metric="strict_rcap50"):
    return [
        row["config_id"]
        for row in records
        if not any(
            other[metric] >= row[metric]
            and other["p95_ms"] <= row["p95_ms"]
            and (other[metric] > row[metric] or other["p95_ms"] < row["p95_ms"])
            for other in records
        )
    ]


def _run_shortlist(args):
    r5 = getattr(args, "r5", False)
    shortlist = R5_SHORTLIST if r5 else SHORTLIST
    chosen = set(args.config_id or shortlist)
    configs = [config_id for config_id in shortlist if config_id in chosen]
    metric = f"strict_rcap{args.output_budget}" if r5 else "strict_rcap50"
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for config_id in configs:
        directory = output / config_id
        directory.mkdir()
        record = {"config_id": config_id, "status": "failed", "completed_phases": []}
        try:
            for phase in PHASES:
                print(f"{config_id}: {phase}", flush=True)
                report = _run_isolated(args, config_id, phase, directory)
                record["completed_phases"].append(phase)
                if phase == "parity":
                    if not report["passed"]:
                        raise ValueError(f"Ranking parity failed. See {directory / 'parity.json'}.")
                    record[metric] = report[metric]
                if phase == "end_to_end":
                    summary = report["latency"]["end_to_end"]
                    record.update(p50_ms=summary["p50_ms"], p95_ms=summary["p95_ms"])
            rss = json.loads((directory / "rss_summary.json").read_text(encoding="utf-8"))
            record.update(
                initialized_rss_bytes=rss["initialized_rss_bytes"],
                online_peak_rss_bytes=rss["online_peak_rss_bytes"],
                status="ok",
            )
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            record["error"] = str(exc)
            print(record["error"], file=sys.stderr, flush=True)
        results.append(record)
    eligible = [r for r in results if r["status"] == "ok"] if not args.smoke else []
    _write_json(
        output / "benchmark_summary.json",
        {
            "schema_version": 1,
            "mode": "smoke" if args.smoke else "full",
            "requested_thread_environment": THREAD_ENV,
            "requested_pytorch_threads": TORCH_THREADS,
            "target_machine": {"physical_cores": 2, "logical_cores": 4},
            "configurations": results,
            "pareto_frontier_config_ids": _frontier(eligible, metric),
            **({"output_budget": args.output_budget, "frontier_metric": metric} if r5 else {}),
            "frontier_scope": "successfully measured selected configurations"
            if not args.smoke
            else None,
        },
    )
    return 0 if all(row["status"] == "ok" for row in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-id", action="append")
    parser.add_argument("--r5", action="store_true", help="Benchmark the approved R5 shortlist.")
    parser.add_argument("--output-budget", type=int, choices=(50, 100),
                        help="Measure one R5 budget. The R5 default measures both.")
    parser.add_argument("--sparse-results-dir", type=Path, help="Override the archived R5 S4 source root.")
    parser.add_argument(
        "--smoke", action="store_true", help="Use three queries and one measured pass."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--configs-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/wands")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--indexes-dir", type=Path)
    parser.add_argument("--worker-phase", choices=PHASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.indexes_dir = args.indexes_dir or args.results_dir / "dense/catalog_indexes"
    shortlist = R5_SHORTLIST if args.r5 else SHORTLIST
    if unknown := set(args.config_id or ()) - set(shortlist):
        parser.error(f"Unknown configuration IDs: {sorted(unknown)}")
    if not args.r5 and (args.output_budget is not None or args.sparse_results_dir is not None):
        parser.error("--output-budget and --sparse-results-dir require --r5.")
    if args.worker_phase is None:
        if not args.r5 or args.output_budget is not None:
            return _run_shortlist(args)
        root = args.output_dir
        root.mkdir(parents=True, exist_ok=False)
        status = 0
        for budget in (50, 100):
            args.output_budget = budget
            args.output_dir = root / f"top{budget}"
            status |= _run_shortlist(args)
        return status
    if args.r5 and args.output_budget is None:
        parser.error("An R5 worker requires an output budget.")
    if len(args.config_id or ()) != 1:
        parser.error("A worker requires exactly one configuration.")
    if any(os.environ.get(key) != value for key, value in THREAD_ENV.items()):
        raise RuntimeError("The parent must set thread controls before worker imports.")

    channel = sys.stdout

    def marker(name):
        print(name, file=channel, flush=True)
        if sys.stdin.readline().strip() != "ok":
            raise RuntimeError("RSS sampler failed to acknowledge phase boundary.")

    with redirect_stdout(sys.stderr):
        from retrieval_benchmark_worker import run_worker

        run_worker(args, marker, THREAD_ENV, TORCH_THREADS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
