"""Regenerate the retrieval closeout figures from saved validation artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "h2_l500_a50_rrf_k60": "H2 L500 RRF 60",
    "h2_l200_a50_rrf_k60": "H2 L200 RRF 60",
    "h2_l100_a50_rrf_k30": "H2 L100 RRF 30",
    "h1_l50_a75_score": "H1 L50 score",
    "h2_l200_a50_score": "H2 L200 score",
    "h1_l500_a50_rrf_k30": "H1 L500 RRF 30",
    "h5_l200_a50_rrf_k60": "H5 L200 RRF 60",
    "s3_bm25_f6_v_p5b_l50": "BM25 F6-V P5b",
    "s3_bm25_f4_p5b_l50": "BM25 F4 P5b",
    "d4_e5_f6_l50": "E5 F6",
    "d1_minilm_f1_l50": "MiniLM F1",
}
COLORS = ("#0072B2", "#B24C00", "#007A59", "#8B549E")
DEPTHS = [50, 100, 200, 500]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def quality_latency(summary, records, output):
    fig, ax = plt.subplots(figsize=(10.5, 5))
    frontier = [records[key] for key in summary["pareto_frontier_config_ids"]]
    frontier.sort(key=lambda row: row["p95_ms"])
    ax.plot(
        [row["p95_ms"] for row in frontier],
        [row["strict_rcap50"] for row in frontier],
        color="#586578",
        linestyle="--",
        label="Measured Pareto frontier",
    )
    styles = {"Hybrid": ("o", COLORS[0]), "Sparse": ("s", COLORS[1]), "Dense": ("^", COLORS[2])}
    for family, (marker, color) in styles.items():
        rows = [
            row
            for key, row in records.items()
            if ("Hybrid" if key.startswith("h") else "Sparse" if key.startswith("s") else "Dense")
            == family
        ]
        ax.scatter(
            [row["p95_ms"] for row in rows],
            [row["strict_rcap50"] for row in rows],
            marker=marker,
            color=color,
            label=family,
            zorder=3,
        )
    offsets = {
        "s3_bm25_f4_p5b_l50": (8, -2),
        "s3_bm25_f6_v_p5b_l50": (8, 6),
        "h5_l200_a50_rrf_k60": (-8, -2),
        "d1_minilm_f1_l50": (-8, -8),
        "d4_e5_f6_l50": (-8, -4),
        "h2_l500_a50_rrf_k60": (-10, 11),
    }
    for key, (x, y) in offsets.items():
        row = records[key]
        ax.annotate(
            LABELS[key],
            (row["p95_ms"], row["strict_rcap50"]),
            xytext=(x, y),
            textcoords="offset points",
            ha="left" if x > 0 else "right",
            fontsize=9,
        )
    ax.set(
        xscale="log",
        xlabel="End-to-end p95 latency (ms, log scale)",
        ylabel="Validation Strict R-cap@50",
        title="Retrieval quality and CPU latency",
    )
    ax.set_ylim(0.546, 0.683)
    ax.legend(loc="upper left", ncol=2)
    save(fig, output / "quality_latency.png")


def component_latency(bench, keys, output):
    scopes = {
        "sparse_retrieval": "Sparse retrieval",
        "query_encoding": "Query encoding",
        "dense_index_search": "Dense index search",
        "fusion": "Fusion",
    }
    fig, axes = plt.subplots(1, 4, figsize=(13, 5.3), sharey=True, layout="constrained")
    components = [read_json(bench / key / "components.json")["latency"] for key in keys]
    for ax, (scope, title), color in zip(axes, scopes.items(), COLORS, strict=True):
        for y, series in enumerate(components):
            if scope in series:
                p50, p95 = (series[scope][f"{p}_ms"] for p in ("p50", "p95"))
                ax.hlines(y, p50, p95, color=color, linewidth=1.2)
                ax.scatter(p50, y, color=color, s=22, zorder=3)
                ax.scatter(p95, y, facecolors="white", edgecolors=color, s=22, zorder=3)
        ax.set(title=title, xlabel="Latency (ms)", xlim=(0, None))
    axes[0].set_yticks(range(len(keys)), [LABELS[key] for key in keys])
    axes[0].invert_yaxis()
    fig.suptitle("Independently measured components  •  filled p50, open p95")
    save(fig, output / "component_latency.png")


def memory_initialization(bench, keys, output):
    fig, (ax, startup) = plt.subplots(
        1, 2, figsize=(11, 5.3), width_ratios=(2, 1), sharey=True, layout="constrained"
    )
    fields = {
        "baseline_rss_bytes": "Baseline",
        "initialized_rss_bytes": "Initialized",
        "initialization_peak_rss_bytes": "Initialization peak",
        "online_peak_rss_bytes": "Online peak",
    }
    measures = [read_json(bench / key / "rss_summary.json") for key in keys]
    y = np.arange(len(keys))
    for (field, label), color, marker, offset in zip(
        fields.items(), COLORS, ("o", "s", "^", "D"), (-0.24, -0.08, 0.08, 0.24), strict=True
    ):
        ax.scatter(
            [row[field] / 2**20 for row in measures],
            y + offset,
            label=label,
            color=color,
            marker=marker,
            s=23,
        )
    ax.set(xlabel="Sampled worker RSS (MiB)", title="Memory")
    ax.legend(loc="lower right", fontsize=8)
    startup.barh(
        y,
        [read_json(bench / key / "rss.json")["initialization_seconds"] for key in keys],
        color=COLORS[0],
        height=0.56,
    )
    startup.set(xlabel="Initialization time (s)", title="Startup")
    ax.set_yticks(y, [LABELS[key] for key in keys])
    ax.invert_yaxis()
    save(fig, output / "memory_initialization.png")


def depth_sensitivity(validation, output):
    configs = pd.read_csv(validation / "configurations.csv")
    metrics = pd.read_csv(validation / "metrics_summary.csv")
    quality = metrics.query("metric == 'strict_r_cap' and k == 50").merge(configs, on="config_id")
    h2 = quality.query("pair_id == 'H2' and alpha == 0.5")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for query, label, color in zip(
        ("method == 'rrf' and rrf_k == 60", "method == 'rrf' and rrf_k == 30", "method == 'score'"),
        ("RRF k=60", "RRF k=30", "Score fusion"),
        COLORS[:3],
        strict=True,
    ):
        curve = h2.query(query).set_index("source_depth")["mean"].reindex(DEPTHS)
        if curve.isna().any():
            raise ValueError(f"Incomplete source-depth series for {label}.")
        ax.plot(DEPTHS, curve, marker="o", label=label, color=color)
    ax.axhline(
        quality.set_index("config_id").at["s3_bm25_f6_v_p5b_l50", "mean"],
        color="#586578",
        linestyle=":",
        label="BM25 F6-V P5b top 50",
    )
    ax.set(
        xscale="log",
        xlabel="Source depth L",
        ylabel="Validation Strict R-cap@50",
        title="H2 depth sensitivity at equal source weights",
    )
    ax.set_xticks(DEPTHS, labels=DEPTHS)
    ax.minorticks_off()
    ax.legend()
    save(fig, output / "source_depth_sensitivity.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, default=ROOT / "results/hybrid/validation")
    parser.add_argument(
        "--benchmark-dir", type=Path, default=ROOT / "results/benchmarks/retrieval_cpu_01"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "docs/experiments/figures/retrieval"
    )
    args = parser.parse_args()
    summary = read_json(args.benchmark_dir / "benchmark_summary.json")
    records = {row["config_id"]: row for row in summary["configurations"]}
    if (
        summary["mode"] != "full"
        or records.keys() != LABELS.keys()
        or any(row["status"] != "ok" for row in records.values())
    ):
        raise ValueError("Expected the complete saved benchmark with 11 successful configurations.")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.2,
            "font.size": 10,
        }
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality_latency(summary, records, args.output_dir)
    component_latency(args.benchmark_dir, records, args.output_dir)
    memory_initialization(args.benchmark_dir, records, args.output_dir)
    depth_sensitivity(args.validation_dir, args.output_dir)


if __name__ == "__main__":
    main()
