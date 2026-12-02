# Project Status and Development Handoff

**Snapshot:** 2026-12-03  
**Current stage:** S1 validation artifacts and WANDS split consistency verified. Evaluation, sparse runner and lightweight benchmarking regression tests are in place. Retrieval reproducibility and analysis remain open before comparative sparse experiments.

The [architecture](architecture.md) describes the current implementation. The [general protocol](experimental_protocol.md) and [sparse protocol](experiments/01_sparse_retrieval.md) govern methodology.

## Implementation and test status

| Component | Evidence and status |
|---|---|
| Data audit and EDA | Both notebooks exist, including audit and Final Query Groups sections. Saved notebook outputs were outside this review. |
| Frozen data splits and loader | Independently matched all 231,859 cleaned judgment triples, all 480 group and split assignments, and protocol eligibility counts. Two external-directory runs reproduced all three split artifacts byte for byte. The generator now supports explicit output paths and protects existing artifacts. Saved notebook outputs were outside the review. |
| Relevance, metrics, validation, evaluation and aggregation | Tested on fixed reranking pools and retrieval with overlapping cutoffs. The Judged regression covers the cutoff union, empty results and empty qrels. A reranker and end-to-end runner remain planned. |
| P0, inverted index, BM25 and top-K | Implemented and tested, including manual/reference scoring, randomized cases, deterministic ties and the largest finite `k1` regression. |
| S1 config and sparse runner | Synthetic CLI tests cover supported configuration, full-catalog indexing, short and empty results, all nine artifact schemas and cross-checks, and no-overwrite behavior. |
| Lightweight benchmarking | Tests cover latency call counts, shuffled execution and input mapping, summaries and validation, memory deduplication, array bases and array lifetimes during generator iteration, and environment metadata and fallbacks. |
| Statistics and other retrieval families | Group-aware statistics, S2–S7, dense and hybrid retrieval, trained rerankers and pipeline selection remain planned. Index persistence and advanced sparse pruning are deferred. |

The full pytest suite passed **338 tests** with zero skips using `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`. By area, there were 66 data, 125 evaluation, 9 tokenizer, 113 retrieval, 7 sparse runner and 18 benchmarking cases. Coverage here refers to the test inventory. Line and branch coverage were unmeasured.

## Development installation

Use CPython 3.11 on macOS x86_64 to reproduce the verified dependency set. From the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -c requirements-lock.txt -e '.[dev]'
.venv/bin/python -m pip check
```

`pyproject.toml` defines the package and development requirements. The lock file constrains dependency versions to the checked environment without adding the project itself as a remote requirement. Keep pip's default build isolation. The installed versions were checked against the pins and all declared requirements, and `pip check` passed. A fresh install from an empty environment and portability to other platforms or Python 3.12 remain unverified.

To regenerate splits for verification, use a separate writable directory, for example `.venv/bin/python scripts/create_splits.py --output-dir /tmp/wands-split-verification`. The generator checks for existing artifact filenames and opens each output exclusively. The three-file write is non-atomic.

## Verified S1 validation results

The [saved configuration](../results/sparse/s1_bm25_baseline/config.json) matches the repository config. S1 runs full-catalog BM25 with F1 product names, P0, `k1=1.2`, `b=0.75` and maximum depth 500. The five recorded hashes match the local raw files, split assignments and split config. The catalog contains 42,994 products. Cleaning yields 231,859 judgments overall, including 40,426 for 96 validation queries in 95 groups. Recounting P0 tokens matches the saved vocabulary of 29,905, 264,944 postings and mean document length of 6.2702.

| Validation metric | Mean | Eligible / total |
|---|---:|---:|
| Strict R-cap@50 | 0.507601 | 76 / 96 |
| Strict Recall@50 | 0.432103 | 76 / 96 |
| Broad Recall@50 | 0.236355 | 96 / 96 |
| Judged@50 | 0.787292 | 96 / 96 |
| Full NDCG@10 | 0.585142 | 96 / 96 |
| Oracle NDCG@10, pool 50 | 0.815808 | 96 / 96 |

All 4,320 [per-query records](../results/sparse/s1_bm25_baseline/query_metrics.csv) were independently recomputed from the saved rankings and cleaned validation judgments, including eligibility and undefined values. All 45 [aggregate records](../results/sparse/s1_bm25_baseline/aggregate_metrics.csv) matched the recomputed macro averages and counts within floating-point tolerance.

The 38,742 [prediction rows](../results/sparse/s1_bm25_baseline/predictions.csv) have valid catalog IDs, contiguous ranks, unique products per query and positive finite scores in the expected order, including ID order for exact score ties. Restoring query 168's empty list from the frozen validation IDs reproduces the [retrieval summary](../results/sparse/s1_bm25_baseline/retrieval_summary.json). Five lists are shorter than 50 and 28 are shorter than 500. Strict Recall reaches 0.736319 at 500. The cause of missed Exact products remains open.

The [benchmark](../results/sparse/s1_bm25_baseline/benchmark.json) recorded 0.551 s for index construction and 0.0266 s for model initialization. All 480 positive finite latency measurements cover the same 96 queries in each of five passes and reproduce the saved summary. Mean, p50 and p95 top-500 CPU latency were 0.257, 0.240 and 0.467 ms. Index array payload was 2,635,480 bytes. Estimated index and combined index/model structures were 13,405,351 and 15,428,479 bytes. RSS, transient allocation peaks and serialized size remain unmeasured.

The [environment record](../results/sparse/s1_bm25_baseline/environment.json) reports macOS on Intel, Python 3.11.9, NumPy 1.26.4 and pandas 2.3.3, with a dirty checkout. It cannot identify the exact source changes used for S1. The invocation and absolute dataset input path were not recorded. A fresh retrieval run and exact score or rank reproducibility remain unverified. Held-out effectiveness was outside this review.

## Protocol discrepancies and technical debt

| Issue | Current evidence and implication |
|---|---|
| P0 preserves only internal punctuation | Sparse protocol §5.1 calls for preserving numerical expressions and product identifiers. P0 strips punctuation at either boundary and can change their meaning. Keep S1 as the reference and resolve the treatment of those tokens in S3. |
| Preliminary benchmark gaps | General protocol §§10.2, 10.7 and 10.9 call for recorded execution settings, sparse offline costs and storage measurements. S1 records one combined tokenization/index build time and estimates in-memory sizes. Separate preprocessing timing, serialized size and explicit precision/batch metadata are absent. Effective thread settings are unknown. Full RSS and deployment measurements remain planned. |
| Judged cutoff reporting | General protocol §5.4 calls for Judged for retrieved and final ranked lists. The saved S1 baseline predates the cutoff-union change and has no Judged@5. Current retrieval evaluation emits one Judged record per cutoff in the retrieval/ranking union. The regression and synthetic runner tests cover the updated behavior. Saved baseline artifacts were preserved. |
| Sparse sequence across protocols | General §7.2 lists field-aware variants before its hyperparameter experiment. Sparse §9 explicitly sequences standard BM25 tuning (S4) before weighted field BM25 and BM25F (S5–S6). The handoff follows the specific sparse sequence. |
| Config and output safeguards | The CLI validates S1 mode and rejects existing output directories. Missing keys can raise `KeyError`, and the callable runner bypasses the CLI config gate. The output directory is created exclusively after computation, but a write failure can leave a partial run. Prediction CSV relies on frozen query metadata to recover empty lists. |
| API assumptions | The caller enforces matching tokenizers and keeps index arrays and model parameters stable. Top-K assumes finite scores and unique product IDs. Evaluators require qrel entries even for queries with zero judgments, while the qrel builder omits such queries. S1 has no validation queries with zero judgments. |
| Split provenance and benchmark accounting | The loader pins the assignment hash and validates raw hashes, group integrity and counts. It does not validate `split_summary.csv` or the algorithm metadata against the generator. The generator refuses to overwrite existing split artifacts. Split metadata records scikit-learn but omits other historical environment versions. Memory estimates rely on private model state and limited object-graph accounting. |

## Remaining work and dependencies

1. **Finish S1 verification and diagnostics.** Reproduce the baseline in a separate directory with recorded source and environment, then compare predictions, metrics and hashes. Analyze missed Exact products and short lists using one reusable sparse analysis notebook.
2. **Implement S2 representation and comparative analysis.** Define feature serialization and missing optional field handling before F2–F6 comparisons at fixed BM25 parameters. Implement group-aware bootstrap and paired comparisons before drawing conclusions across configurations. Keep query macro averaging and use the fixed validation split.
3. **Complete S3–S7.** Establish preprocessing rules in S3, tune promising standard BM25 representations in S4 with index reuse, then implement weighted field BM25 and BM25F in S5–S6. Set the field weight search space using S2 evidence. S7 compares retained alternatives on effectiveness, efficiency, judgment coverage and oracle potential. Optional lexical variants and advanced pruning remain deferred.
4. **Develop dense, hybrid and reranking stages.** Use exact pretrained dense retrieval as the initial reference before supervised adaptation. Define supervision and negative sampling before training, including treatment of unjudged pairs. A selected supervised model is needed for training-data scaling, and ESCI transfer requires a dedicated mapping and budget. Hybrid fusion requires sparse and dense candidates. Global shortlisting and fixed pools precede controlled reranker comparisons, with a no-reranking reference for each shortlisted retriever.
5. **Select, lock and evaluate final pipelines.** Full benchmarking and validation comparisons precede best-quality and CPU-efficiency selection under the existing quality tolerance. Freeze configurations, training schedules and confirmatory hypotheses before supervised refitting on train plus validation and held-out evaluation. Robustness and catalog evolution diagnostics, demonstration and final report remain future work.

Separate development decisions include P0 boundary protection and its relationship to the frozen baseline, feature serialization and field weight search, benchmark storage and timing scope, and whether to harden the runner's configuration, provenance and output contracts before adding new experiment modes. Any protocol change follows the amendment rules in general protocol §8.7.
