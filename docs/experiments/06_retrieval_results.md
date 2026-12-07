# Retrieval Results and Reranking Handoff

**Status:** R5 is complete. The [R6 validation handoff](#r5-closeout-and-r6-validation-handoff) is current. Sections 1–5 preserve the historical selection and benchmark. [Current roadmap](../experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07)

## 1. Historical selected retrieval inputs

| Role | Configuration ID | Initial reranking input |
|---|---|---|
| Best quality | `h2_l500_a50_rrf_k60` | First 50 fused candidates from BM25 F6-V P5b and E5 F7, each retrieved at depth 500 with equal-weight RRF and smoothing 60 |
| Efficiency-oriented | `s3_bm25_f6_v_p5b_l50` | First 50 BM25 F6-V P5b candidates |
| Lightweight reference | `s3_bm25_f4_p5b_l50` | First 50 BM25 F4 P5b candidates |

The initial handoff selected two fixed retrieval inputs with their original rankings as no-reranking controls. Retain BM25 F4 as a lightweight reference. Preserve shorter pools and unjudged candidates. Final end-to-end selection follows validation reranking and pipeline comparisons under the existing selection procedure. [General selection protocol](../experimental_protocol.md#84-end-to-end-pipeline-selection)

## 2. Validation quality

The saved Q0 grid evaluated 240 weighted RRF configurations, 60 score fusion configurations, and 28 standalone baselines over 96 validation queries. Strict metrics use 76 eligible queries in 75 groups. The table shows the best saved point estimate within each pair and fusion method, plus all seven standalone top-50 baselines. [Hybrid protocol](04_hybrid_retrieval.md) · [Run manifest](../../results/hybrid/validation/run_manifest.json) · [Saved metric summary](../../results/hybrid/validation/metrics_summary.csv)

| Role | Configuration ID | Strict R-cap@50 | Broad Recall@50 | Full NDCG@10 | Oracle NDCG@10 (pool 50) |
|---|---|---:|---:|---:|---:|
| H1 RRF | `h1_l500_a50_rrf_k30` | 0.666180 | 0.278580 | 0.737575 | 0.929451 |
| H1 score fusion | `h1_l200_a50_score` | 0.665478 | 0.276780 | 0.737506 | 0.925815 |
| H2 RRF | `h2_l500_a50_rrf_k60` | 0.669416 | 0.279955 | 0.733149 | 0.925392 |
| H2 score fusion | `h2_l200_a50_score` | 0.666029 | 0.275505 | 0.726608 | 0.921414 |
| H3 RRF | `h3_l500_a50_rrf_k30` | 0.660901 | 0.279132 | 0.732238 | 0.924465 |
| H3 score fusion | `h3_l500_a50_score` | 0.659589 | 0.276454 | 0.730602 | 0.920733 |
| H4 RRF | `h4_l500_a50_rrf_k60` | 0.659950 | 0.279905 | 0.733725 | 0.926205 |
| H4 score fusion | `h4_l500_a50_score` | 0.657903 | 0.275473 | 0.735652 | 0.919985 |
| H5 RRF | `h5_l200_a50_rrf_k60` | 0.597620 | 0.278365 | 0.696460 | 0.891497 |
| H5 score fusion | `h5_l500_a50_score` | 0.596897 | 0.275773 | 0.693923 | 0.889518 |
| Standalone | `s3_bm25_f6_v_p5b_l50` | 0.642985 | 0.264751 | 0.688920 | 0.909276 |
| Standalone | `s3_bm25_f7_p5b_l50` | 0.627715 | 0.264376 | 0.682813 | 0.904532 |
| Standalone | `s3_bm25_f4_p5b_l50` | 0.565648 | 0.268975 | 0.639772 | 0.860185 |
| Standalone | `d4_e5_f6_l50` | 0.622247 | 0.257215 | 0.713251 | 0.907006 |
| Standalone | `d4_e5_f7_l50` | 0.616414 | 0.260993 | 0.705500 | 0.906739 |
| Standalone | `d3_e5_f5_l50` | 0.615341 | 0.256470 | 0.719520 | 0.906455 |
| Standalone | `d1_minilm_f1_l50` | 0.557927 | 0.258811 | 0.652763 | 0.877437 |

H2 at L500 led the grid on Strict R-cap@50. It exceeded its BM25 F6-V P5b and E5 F7 top-50 components by **0.026430** and **0.053001**, respectively. H1 L500 RRF had higher Full NDCG@10 (0.737575 vs 0.733149) and better top-50 Oracle NDCG@10 (0.929451 vs 0.925392) than the primary-metric leader. BM25 F6-V P5b had the highest standalone Strict R-cap@50. Its 1.795 ms end-to-end p95 and 0.909276 top-50 oracle make it the efficiency-oriented reranking input. F4 P5b offers an even lower p95 of 0.584 ms with a lower primary point estimate of 0.565648.

## 3. Source complementarity and candidate pools

Pool statistics describe the untruncated source union before fusion. The table averages H2 over all 96 validation queries. “Only” counts judged Exact products retrieved exclusively by that source. Unjudged candidates remain in the lists and contribute to union and overlap counts. [Saved candidate pool statistics](../../results/hybrid/validation/candidate_pool_stats.csv)

| L | Sparse | Dense | Intersection | Union | Jaccard | Fused size | Sparse-only Exact | Dense-only Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 49.93 | 50.00 | 19.86 | 80.06 | 0.280 | 80.06 | 5.11 | 4.54 |
| 100 | 98.91 | 100.00 | 42.43 | 156.48 | 0.304 | 156.48 | 4.83 | 4.30 |
| 200 | 194.99 | 200.00 | 82.79 | 312.20 | 0.291 | 312.20 | 4.41 | 3.68 |
| 500 | 470.31 | 500.00 | 202.02 | 768.29 | 0.281 | 500.00 | 4.29 | 3.88 |

Both H2 branches contribute exclusive Exact products at every depth. At L500, the mean number of source-exclusive Exact products is 4.29 for BM25 and 3.88 for E5. The corresponding means for Exact or Partial are 38.82 and 44.84. Mean Jaccard overlap across every tested pair and depth ranges from 0.250 to 0.304. The overlap and exclusive counts show complementarity under the available judgments.

At fixed equal weights and RRF smoothing 60, moving H2 from L200 to L500 increases Strict R-cap@50 from **0.666239 to 0.669416** and top-50 Oracle NDCG@10 from **0.920930 to 0.925392**. At L500, Oracle NDCG@10 rises from 0.925392 at pool 50 to 0.941823, 0.956375, and 0.966091 at pools 100, 200, and 500. These are candidate-set ceilings under the saved judgments. The first reranking comparison uses top 50, with larger pools subject to measured reranker quality and cost. The H2 L100 benchmark row uses RRF smoothing 30, so its comparison with L500 also changes smoothing. The figure includes a separate fixed-k=60 validation curve through all four depths.

![Saved H2 quality at four source depths and fixed fusion parameters](figures/retrieval/source_depth_sensitivity.png)

## 4. Paired query-group bootstrap evidence

The earlier sparse Q0 P5b transfer report records a paired F6-V improvement of **+0.055349** with 95% CI **[0.023366, 0.091679]**. The D3/D4 validation report records E5 F6 minus E5 F7 **+0.0058 [−0.0172, 0.0287]** and E5 F6 minus BM25 F6-V P5b **−0.0207 [−0.0627, 0.0195]**. The D3/D4 report documents 10,000 paired query-group resamples, query-level macro averaging, percentile bounds, and seed 42. These previously reported intervals concern standalone configurations and remain exploratory validation evidence. [Sparse transfer results](../project_status.md#p5b-transfer-and-provisional-sparse-baselines) · [D3/D4 paired comparisons](03_dense_retrieval.md#112-paired-strict-r-cap50-comparisons)

The hybrid [per-query extract](../../results/hybrid/validation/strict_rcap50_per_query.csv) contains one row per configuration–query pair, with 328 configurations, the same 76 eligible queries in 75 groups, and means agreeing with the saved aggregate table to floating-point precision. It provides bootstrap inputs. No saved hybrid comparison table, seed or resample record, or notebook source identifying a completed hybrid bootstrap was located in the relevant artifacts. The hybrid differences here are descriptive point estimates. Any previously performed hybrid bootstrap requires its original output and comparison provenance before its intervals can be included.

## 5. Unified CPU benchmark

The full saved series used the frozen 42,994-product catalog and all 96 validation queries, one query at a time, top-50 output, ten warm-ups, and five deterministically shuffled passes with seed 42. Hybrids retrieved sequentially at the configured source depth and reused saved catalog embeddings. End-to-end and component timing used independent workers. RSS used a separate worker and a 10 ms target sampling interval. [Benchmark protocol](05_retrieval_benchmarking.md) · [Saved benchmark summary](../../results/benchmarks/retrieval_cpu_01/benchmark_summary.json)

Latency cells show **p50 / p95 in ms**. Init is the RSS worker's retriever initialization time in seconds. RSS shows **baseline / initialized / initialization peak / online peak** in MiB. Dashes indicate inapplicable components rather than missing measurements.

| Configuration ID | End to end | Sparse | Encoding | Dense search | Fusion | Init (s) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---|
| `h2_l500_a50_rrf_k60` | 22.973 / 25.814 | 0.574 / 1.957 | 17.772 / 20.178 | 3.580 / 4.503 | 0.804 / 0.982 | 18.133 | 377.7 / 586.0 / 586.0 / 631.7 |
| `h2_l200_a50_rrf_k60` | 22.523 / 25.613 | 0.533 / 1.955 | 18.278 / 20.615 | 3.556 / 4.475 | 0.351 / 0.418 | 18.938 | 377.9 / 587.2 / 587.2 / 641.6 |
| `h2_l100_a50_rrf_k30` | 22.471 / 25.507 | 0.537 / 1.883 | 18.330 / 20.221 | 3.587 / 4.464 | 0.204 / 0.244 | 18.085 | 377.8 / 585.4 / 585.4 / 637.1 |
| `h1_l50_a75_score` | 22.211 / 25.117 | 0.519 / 1.784 | 17.921 / 20.424 | 3.621 / 4.446 | 0.172 / 0.197 | 19.311 | 378.0 / 584.3 / 584.3 / 630.4 |
| `h2_l200_a50_score` | 22.639 / 25.725 | 0.528 / 1.912 | 17.891 / 20.122 | 3.499 / 4.466 | 0.382 / 0.493 | 18.795 | 377.8 / 584.4 / 584.4 / 624.2 |
| `h1_l500_a50_rrf_k30` | 22.994 / 26.160 | 0.567 / 1.979 | 17.707 / 19.814 | 3.534 / 4.526 | 0.667 / 0.981 | 18.165 | 377.7 / 584.5 / 584.5 / 631.2 |
| `h5_l200_a50_rrf_k60` | 13.673 / 15.620 | 0.388 / 0.801 | 9.525 / 10.766 | 3.590 / 4.456 | 0.332 / 0.394 | 3.527 | 377.8 / 513.4 / 513.4 / 522.9 |
| `s3_bm25_f6_v_p5b_l50` | 0.387 / 1.795 | 0.390 / 1.767 | — | — | — | 17.226 | 377.8 / 437.3 / 521.6 / 437.4 |
| `s3_bm25_f4_p5b_l50` | 0.255 / 0.584 | 0.258 / 0.611 | — | — | — | 2.647 | 377.7 / 349.8 / 409.8 / 349.8 |
| `d4_e5_f6_l50` | 21.364 / 23.734 | — | 17.479 / 19.447 | 3.554 / 4.436 | — | 0.943 | 377.7 / 489.6 / 489.6 / 545.6 |
| `d1_minilm_f1_l50` | 12.875 / 14.742 | — | 9.263 / 10.629 | 3.491 / 4.404 | — | 0.913 | 377.9 / 491.4 / 491.4 / 493.5 |

All 11 configurations passed live ranking parity on 96 queries each with zero recorded discrepancies in ranking lengths, product IDs, order, or score tolerances. The reports save discrepancy records but no maximum score error for passing comparisons. All phases reported PyTorch **2 intra-op / 1 inter-op**, both detected OpenBLAS pools at 2 threads, and both detected OpenMP pools at 2 threads. No observable mismatches were reported. Effective MKL, Accelerate/vecLib, and tokenizer parallelism were unobservable. The two MiniLM configurations logged the Transformers `clean_up_tokenization_spaces` FutureWarning in all phases. The other phase logs contained no warnings.

Query encoding dominated configurations with dense retrieval. E5 hybrids spent 17.7–18.3 ms p50 encoding, followed by roughly 3.5–3.6 ms on exact dense index search. For the MiniLM hybrid the corresponding p50 values were 9.5 ms and 3.6 ms. H2 L200 to L500 with fixed RRF k=60 increased fusion p50 from 0.351 to 0.804 ms, while directly measured end-to-end p50 and p95 increased by 0.450 and 0.201 ms. This single series shows a small latency increase at the larger depth. Run-to-run uncertainty was unmeasured. Independently measured component percentiles must not be added to estimate end-to-end percentiles.

![Independent component p50 and p95 latency](figures/retrieval/component_latency.png)

Initialization took about 18–19 s for E5 hybrids and under 1 s for standalone dense configurations. Standalone BM25 F6-V took 17.226 s to initialize, consistent with the in-memory sparse build dominating startup for hybrids using that branch. The hybrid startup also includes dense cache and model loading. Online sampled RSS was about 624–642 MiB for E5 hybrids and 437 MiB for standalone BM25 F6-V P5b. BM25 F4 had the lowest sampled online peak, about 350 MiB. RSS is absolute worker memory, and initialized RSS can fall below baseline as common preparation state is released. Median online RSS sample intervals ranged from 10.9 to 15.0 ms, with a maximum gap of 106.5 ms. Brief peaks can fall between samples. Serialized sparse index size remains N/A. Historical latency stays separate from this top-50 series.

![Sampled worker RSS and initialization time](figures/retrieval/memory_initialization.png)

## 6. Measured quality–latency frontier

The frontier maximizes full-precision validation Strict R-cap@50 and minimizes independently measured end-to-end p95 across the 11 benchmarked configurations. Ordered from lowest to highest p95, it contains BM25 F4 P5b, BM25 F6-V P5b, H1 L50 score fusion, H2 L100 RRF k=30, H2 L200 RRF k=60, and H2 L500 RRF k=60. This is a retrieval frontier for the measured shortlist. Subsequent reranking and pipeline comparisons determine final system selection. [Saved frontier](../../results/benchmarks/retrieval_cpu_01/benchmark_summary.json)

![Validation Strict R-cap@50 against measured CPU p95 latency on a log axis](figures/retrieval/quality_latency.png)

## 7. Figure reproduction

From the repository root, regenerate all four PNG figures using the saved artifacts and the installed project environment.

```bash
MPLCONFIGDIR=/tmp/wands-retrieval-mpl .venv/bin/python scripts/plot_retrieval_results.py
```

Pass `--output-dir` to write the figures elsewhere. The [plotting script](../../scripts/plot_retrieval_results.py) reads saved validation and benchmark artifacts. Encoder inference optimization is the highest-priority potential retrieval optimization if end-to-end CPU cost warrants revisiting retrieval. Pretrained cross-encoder reranking proceeds with the fixed selections above. [Experiment backlog](../experiment_backlog.md#3-neural-inference-efficiency)

## R5 closeout and R6 validation handoff

The four approved providers use Q0 and frozen validation. Top-50 and top-100 are exact prefixes of the same provider ordering. The manifest records configuration and source identity, frozen dataset fingerprints, file hashes, pool sizes and available live parity reports. The no-reranking metrics are copied from the original saved evaluations. The S4 lexical provider preserves one short top-50 list and two short top-100 lists. [Frozen pool manifest](../../results/reranking/r6_validation_pools/manifest.json) · [No-reranking metrics](../../results/reranking/r6_validation_pools/no_reranking_metrics.csv)

| Role | Provider | Strict R-cap 50 / 100 | Full NDCG@10 | Oracle NDCG@10 pool 50 / 100 | Top-50 CPU p50 / p95 (ms) | Top-50 initialized / sampled online peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Historical quality reference | `h2_l500_a50_rrf_k60` | 0.6694 / 0.7069 | 0.7331 | 0.9254 / 0.9418 | 25.17 / 28.44 | 584 / 645 |
| Category-free quality | `r5-free-d3_l500_a50_score` | 0.6642 / 0.7095 | 0.7310 | 0.9290 / 0.9450 | 23.83 / 27.47 | 584 / 623 |
| Category-aware oracle quality | `r5-aware-d3_l200_a50_rrf_k30` | 0.6632 / 0.7225 | 0.7258 | 0.9310 / 0.9483 | 25.00 / 29.37 | 584 / 636 |
| Lexical efficiency | `s4_f5-c_v_k1.5_b0.25_l500` | 0.6562 / 0.6923 | 0.6736 | 0.9159 / 0.9384 | 0.39 / 1.81 | 443 / 443 |

Pass these ordered candidates unchanged to R6 and compare against the matching no-reranking control at each budget. Final pipeline selection remains open. See the R5 protocol for fusion sensitivity and selection rationale, and the benchmarking protocol for the unavailable top-100 measurements. [R5 protocol](04_hybrid_retrieval.md#r5-results-and-selection) · [CPU closeout](05_retrieval_benchmarking.md#r5-benchmark-closeout)
