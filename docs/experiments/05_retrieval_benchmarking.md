# Unified CPU Retrieval Benchmarking Protocol

**Status:** Live checks and measurements are complete for the historical validation shortlist and all 13 R5 top-50 providers. The R5 top-100 benchmark series is incomplete. [Saved results](06_retrieval_results.md)

## 1. Scope and shortlist

Compare sparse, dense, and hybrid retrieval on the same CPU and full frozen WANDS catalog of 42,994 products. Measure all 96 validation queries, including the 20 queries ineligible for Strict R-cap@50. Use the existing Q0 representations, scoring, checkpoint revisions, and catalog indexes. Reserve held-out evaluation for the locked pipeline. [General computational protocol](../experimental_protocol.md#10-computational-evaluation) · [Hybrid retrieval protocol](04_hybrid_retrieval.md)

The configuration IDs, source IDs, fusion settings, and quality records below were verified against the saved hybrid validation configuration table, run manifest, and metric summary. Each quality value uses 76 eligible queries. Standalone rows use the saved depth-50 baselines.

| Validation configuration ID | Sparse source | Dense source | L | Sparse weight | RRF smoothing | Strict R-cap@50 |
|---|---|---|---:|---:|---:|---:|
| `h2_l500_a50_rrf_k60` | `s3_bm25_f6_v_p5b` | `d4_e5_f7` | 500 | 0.50 | 60 | 0.669416 |
| `h2_l200_a50_rrf_k60` | `s3_bm25_f6_v_p5b` | `d4_e5_f7` | 200 | 0.50 | 60 | 0.666239 |
| `h2_l100_a50_rrf_k30` | `s3_bm25_f6_v_p5b` | `d4_e5_f7` | 100 | 0.50 | 30 | 0.664780 |
| `h1_l50_a75_score` | `s3_bm25_f6_v_p5b` | `d4_e5_f6` | 50 | 0.75 | — | 0.657865 |
| `h2_l200_a50_score` | `s3_bm25_f6_v_p5b` | `d4_e5_f7` | 200 | 0.50 | — | 0.666029 |
| `h1_l500_a50_rrf_k30` | `s3_bm25_f6_v_p5b` | `d4_e5_f6` | 500 | 0.50 | 30 | 0.666180 |
| `h5_l200_a50_rrf_k60` | `s3_bm25_f4_p5b` | `d1_minilm_f1` | 200 | 0.50 | 60 | 0.597620 |
| `s3_bm25_f6_v_p5b_l50` | `s3_bm25_f6_v_p5b` | — | 50 | — | — | 0.642985 |
| `s3_bm25_f4_p5b_l50` | `s3_bm25_f4_p5b` | — | 50 | — | — | 0.565648 |
| `d4_e5_f6_l50` | — | `d4_e5_f6` | 50 | — | — | 0.622247 |
| `d1_minilm_f1_l50` | — | `d1_minilm_f1` | 50 | — | — | 0.557927 |

[Saved configurations](../../results/hybrid/validation/configurations.csv) · [Run manifest](../../results/hybrid/validation/run_manifest.json) · [Validation metric summary](../../results/hybrid/validation/metrics_summary.csv)

## 2. Live ranking verification

Before measurement, run an untimed check for all 96 validation queries using the same execution path and CPU settings planned for timing. Validate the source configurations, dataset and split fingerprints, and dense cache identity. For every standalone configuration, compare live top-50 results with its saved source prefix. For each hybrid, compare both live source lists at its configured L with the corresponding saved prefixes, then compare the final live top-50 with the reference produced by the hybrid runner from those saved prefixes. Reproduce the selected hybrid predictions using the runner's export mechanism in a separate directory. The saved grid contains metrics and pool statistics, and the original run did not export prediction CSVs.

Require identical result lengths and exact product IDs in the same order, including at the cutoff and for tied scores. Accept score differences within `abs(live - reference) <= atol + rtol * abs(reference)`. Use exact scores for RRF when source IDs and order match. Start with `rtol=1e-12, atol=1e-12` for BM25 and `rtol=1e-5, atol=1e-7` for float32 dense cosine scores. For score fusion, use `rtol=1e-5, atol=1e-6` as the initial comparison tolerance and inspect source score ranges if normalization amplifies differences. Record all tolerances and require finite scores. Score tolerances do not waive order or membership checks.

Report discrepancies by configuration and query, including the first differing rank, affected cutoff, and maximum score error where scores can be aligned. Keep an unresolved configuration out of the quality–latency comparison until its live ranking can be reconciled with the saved quality point. Keep correctness checks separate from timed workers so verification does not warm their caches.

## 3. Online workload and latency

Process one raw query at a time. Use query batch size 1 and concurrency 1, with neural models in evaluation mode and gradient computation disabled. Each standalone retriever searches at depth 50. For a hybrid, retrieve the sparse source at L, then the dense source at L, then fuse their actual returned candidates and return up to 50. Preserve native selection and tie rules. Leave exhausted rankings short.

The reference machine has two physical and four logical cores. Apply the same thread policy across workers.

| Setting | Requested value |
|---|---:|
| PyTorch intra-op threads | 2 |
| PyTorch inter-op threads | 1 |
| `OMP_NUM_THREADS` | 2 |
| `MKL_NUM_THREADS` | 2 |
| `OPENBLAS_NUM_THREADS` | 2 |
| `VECLIB_MAXIMUM_THREADS` | 2 |
| `TOKENIZERS_PARALLELISM` | `false` |

The parent sets environment variables before workers import numerical libraries. Workers set PyTorch thread limits before model initialization. Record PyTorch runtime values and detected native thread pools alongside the requested settings. Mark unavailable runtime observations explicitly, including Accelerate and tokenizer thread behavior where the runtime exposes no count. Report observable mismatches and exclude failed configurations from the frontier. Record CPU, OS, library versions, precision, and batch settings. The dense wrapper currently passes an internal batch limit of 16 to Sentence Transformers. Each online call supplies one query, so the effective query batch is one.

Disable query-embedding and retrieval-result caches. Keep production lexical preprocessing, including the process-local Porter stemming LRU cache. Start each worker with a fresh process, let sparse index construction populate that cache, then keep it through warm-up and all measured queries. Apply this cache lifecycle independently in each worker. Record its policy and, where available, cache size and hit/miss counters at phase boundaries. Reuse the validated catalog embeddings already available on disk.

Use `measure_latency` with validation queries ordered by query ID, 10 warm-up queries, five shuffled complete passes, and seed 42. The utility samples warm-up queries without replacement for this workload and deterministically shuffles each pass. Exclude warm-up from latency summaries. Retain all 480 measurements per applicable series, identified by configuration, pass, query ID, and timing scope. Use `summarize_latency` to report count, mean, p50, p95, min and max in milliseconds.

| Timing scope | Included work |
|---|---|
| End-to-end retrieval | Raw query to final top-50 ranked arrays, including all applicable online stages |
| Sparse retrieval | Query representation and lexical preprocessing, tokenization, BM25 scoring, and ranked source candidate selection |
| Dense query encoding | Query representation, model-specific formatting, tokenization, encoder inference and vector normalization |
| Dense index search | Exact cosine scoring, candidate selection, and ranked source array construction |
| Fusion | RRF or per-source Min-Max score fusion, union accumulation, deterministic ordering, and final top-50 selection |

Measure end-to-end latency directly in its own uninstrumented retrieval pass. Measure components in a separate instrumented pass with the same workload and actual sequential path. Component times diagnose where work occurs. Use the directly measured end-to-end p95 for the frontier. Exclude initialization, catalog preparation, RSS polling, checks against saved rankings, relevance lookup, and artifact writes from online timing.

## 4. Initialization, memory and offline costs

Use a fresh subprocess for each configuration and measurement kind. Run end-to-end latency, component timing, and RSS as separate passes with equivalent initialization, thread settings, and cache treatment. In the RSS pass, sample the worker process externally at a target interval of 10 ms and record actual sample timestamps. Include equivalent warm-up and query execution in the online memory phase. Use the same initialization boundaries for standalone and hybrid configurations.

| Measurement | Boundary |
|---|---|
| Baseline RSS | Worker imports and common input preparation complete, before retriever-specific resources are constructed or loaded |
| Initialization time | Start of retriever-specific setup until ready to serve the first query. Includes required sparse catalog text preparation and in-memory index build, and any dense index or model loading |
| Initialized RSS | Worker ready to serve, before query warm-up |
| Initialization peak RSS | Maximum sampled RSS during initialization, including boundary readings |
| Online peak RSS | Maximum sampled RSS from the start of warm-up through the final query, including boundary readings |

Report absolute RSS with the measurement units, sampling method, and phase boundaries. Brief allocation peaks can fall between samples. Polling cadence can vary with platform and scheduling. RSS includes allocator retention and resident shared pages and can vary with paging and OS file-cache state. Record relevant cache and process conditions. Fresh workers reset process-local state. Report index/object estimates and model tensor payloads separately from measured RSS. Sparse estimates do not account for the stemming cache or transient scoring allocations, and dense tensor payloads omit runtime overhead.

Reuse saved sparse index-construction and dense catalog-encoding measurements when source identity, environment, and timing scope are comparable. Report their provenance and label unavailable or incomparable measurements. The sparse build timer combines catalog text preparation, tokenization, and index construction. Dense artifacts distinguish catalog serialization, encoding, cache loading, and model initialization where recorded. Sparse index construction required to initialize a fresh worker is recorded as startup work. Load validated dense caches and do not recompute catalog embeddings solely for benchmarking. Report **N/A** for serialized sparse index size. Keep sparse index persistence deferred. Report dense serialized index bytes where available.

## 5. Reporting and selection

For each configuration, retain the validated identity and quality record, execution settings, raw and summarized latency, component measurements, initialization and RSS statistics, object/tensor estimates, index size, offline-cost provenance, and correctness status. Record failures and exclusions explicitly.

Construct a Pareto frontier by maximizing saved validation Strict R-cap@50 and minimizing the new series' directly measured end-to-end p95. A configuration is dominated when another is at least as good on both measures and strictly better on at least one. Use the full saved quality precision for the comparison. Consider p50, initialized and peak RSS, and storage as additional decision criteria. Keep historical latency separate because previous runs timed top-500 retrieval and also differed in timing boundaries, cache state, or thread observability. This frontier informs retrieval shortlisting under the existing end-to-end selection protocol.

## 6. Implementation and outputs

Run `scripts/benchmark_retrieval.py` with a new `--output-dir`. With no configuration filter the runner uses the complete shortlist. Repeat `--config-id` to run a subset. The optional `--smoke` mode uses the first three validation queries in query-ID order, one warm-up and one measured pass. It uses the full catalog and is excluded from frontier reporting. The parent records each configuration's failure and continues with the remaining configurations. Any failure makes the command exit nonzero.

| Output | Contents |
|---|---|
| `benchmark_summary.json` | Mode, requested thread policy, configuration outcomes, validated quality, latency and RSS highlights, and frontier IDs |
| Per-configuration phase JSON and logs | Parity diagnostics or measured phase, initialization time, worker environment, cache counters, requested and observable threads, and offline provenance where applicable |
| `end_to_end_latency.csv`, `components_latency.csv` | Timing scope, pass, query ID, and latency in milliseconds |
| `rss_samples.csv`, `rss_summary.json` | Monotonic sample timestamp, phase, boundary marker, bytes, and baseline, initialized and peak RSS |
| `parity_reference/predictions/<config_id>.csv` | The hybrid runner's reproduced top-50 reference from validated saved source rankings |

The benchmark reuses the latency scheduler and summaries, object and tensor estimates, frozen source definitions, dense cache loader, and environment metadata. The parent samples RSS with the locked environment's `psutil`, and workers inspect native pools through `threadpoolctl`. Environment capture omits Git operations. No held-out judgments are loaded by the benchmark.

[Architecture and benchmark boundaries](../architecture.md#benchmarking-and-extension-boundaries) · [Dense validation runner](../architecture.md#dense-validation-runner)

## R5 benchmark closeout

All 13 top-50 providers passed live ranking parity on 96 validation queries and completed direct end-to-end timing, separate component timing, initialization and sampled process RSS. The top-50 frontier uses saved Strict R-cap@50 and direct p95. The broadest observed tail was the category-free D3 L100 RRF run (23.22 ms p50, 58.64 ms p95), with late-pass variability. All measurements were retained. Single series per workload and sampled RSS limit fine-grained comparisons. Estimated sparse objects and dense tensor and index payloads describe components separately from measured process RSS. Sparse in-memory construction and dense cache/model loading are startup costs, separate from online timing and offline catalog encoding. Saved standalone dense top-500 timings remain descriptive references. [Top-50 summary](../../results/benchmarks/retrieval_cpu_r5/top50/benchmark_summary.json)

At top 100, seven providers completed every phase. Historical H2 L500 passed parity and completed end-to-end and component timing. Its RSS reports are absent. Five providers have no saved top-100 run, and there is no top-100 series summary or comparable frontier. The selected S4 standalone top-100 pool comes from its validated saved ranking. Live top-100 parity for that provider remains unmeasured. Pool freezing is independent of CPU benchmark completeness. [Final handoff](06_retrieval_results.md#r5-closeout-and-r6-validation-handoff)
