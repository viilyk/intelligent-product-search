# Project Status and Development Handoff

**Snapshot:** 2026-12-03  
**Current stage:** S1 validation artifacts and WANDS split consistency verified. Evaluation, sparse runner and lightweight benchmarking regression tests are in place. S1 retrieval reproducibility is verified. S1 error analysis is available in the sparse notebook. S2 configurations and integration tests are in place, and full WANDS S2 runs remain pending.

The [architecture](architecture.md) describes the current implementation. The [general protocol](experimental_protocol.md) and [sparse protocol](experiments/01_sparse_retrieval.md) govern methodology.

## Implementation and test status

| Component | Evidence and status |
|---|---|
| Data audit and EDA | Both notebooks exist, including audit and Final Query Groups sections. Saved notebook outputs were outside this review. |
| Frozen data splits and loader | Independently matched all 231,859 cleaned judgment triples, all 480 group and split assignments, and protocol eligibility counts. Two external-directory runs reproduced all three split artifacts byte for byte. The generator now supports explicit output paths and protects existing artifacts. Saved notebook outputs were outside the review. |
| Relevance, metrics, validation, evaluation and aggregation | Tested on fixed reranking pools and retrieval with overlapping cutoffs. The Judged regression covers the cutoff union, empty results and empty qrels. A reranker and end-to-end runner remain planned. |
| P0, inverted index, BM25 and top-K | Implemented and tested, including manual/reference scoring, randomized cases, deterministic ties and the largest finite `k1` regression. |
| Sparse runner and representation | Ordered F1–F6 serialization and all eight S2 configurations are tested. Synthetic S1 and S2 F6 KV/V CLI runs cover selected fields, full-catalog indexing, short and empty results, the nine artifact schemas and overwrite protection. |
| Lightweight benchmarking | Tests cover latency call counts, shuffled execution and input mapping, summaries and validation, memory deduplication, array bases and array lifetimes during generator iteration, and environment metadata and fallbacks. |
| Group-aware statistics | Query-weighted percentile bootstrap intervals and paired differences are implemented and covered by deterministic tests. Callers must align eligible queries before pairing. Runner integration and confirmatory testing remain planned. |
| Further experiments | Full S2 runs, S3–S7, dense and hybrid retrieval, trained rerankers and pipeline selection remain planned. Index persistence and advanced sparse pruning are deferred. |

The full pytest suite passed **418 tests** with zero skips using `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`. By area, there were 66 data, 164 evaluation, 32 preprocessing, 113 retrieval, 25 sparse runner and 18 benchmarking cases. Coverage here refers to the test inventory. Line and branch coverage were unmeasured.

## Development installation

Use CPython 3.11 on macOS x86_64 to reproduce the verified dependency set. From the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -c requirements-lock.txt -e '.[dev]'
.venv/bin/python -m pip check
```

`pyproject.toml` defines the package and development requirements. The lock file constrains dependency versions to the checked environment without adding the project itself as a remote requirement. Keep pip's default build isolation. The installed versions were checked against the pins and all declared requirements, and `pip check` passed. A fresh install from an empty environment and portability to other platforms or Python 3.12 remain unverified.

To regenerate splits for verification, use a separate writable directory, for example `.venv/bin/python scripts/create_splits.py --output-dir /tmp/wands-split-verification`. The generator checks for existing artifact filenames and opens each output exclusively. The three-file write is non-atomic.

## Canonical S1 validation baseline

The canonical S1 baseline is stored in [results/sparse/s1_bm25_baseline/](../results/sparse/s1_bm25_baseline/). Its nine artifacts were copied byte for byte from the verified first run (`run_01`). The confirming run (`run_03`) recorded the same commit, `5448adc24cf4c4a0edf22f77943f4cf4949cbe94`, with `dirty=false` in both runs. Predictions (38,742 rows, including BM25 scores), per-query metrics (4,416 rows), aggregate metrics (46 rows), configuration, all five input fingerprints, index statistics and retrieval summary matched byte for byte.

Recorded OS, hardware, software, thread environment and latency settings matched. Both runs reported 480 latency measurements and an index array payload of 2,635,480 bytes. Effective thread counts were not measured. Timing equality was outside the reproducibility criterion. A second run also matched the effectiveness outputs and reported `dirty=true`. Untracked result files were a plausible cause based on the subsequent Git status, and the exact working-tree state at launch remains unverified.

The [saved configuration](../results/sparse/s1_bm25_baseline/config.json) matches the repository config. S1 runs full-catalog BM25 with F1 product names, P0, `k1=1.2`, `b=0.75` and maximum depth 500. The five recorded hashes match the local raw files, split assignments and split config. The catalog contains 42,994 products. Cleaning yields 231,859 judgments overall, including 40,426 for 96 validation queries in 95 groups. Recounting P0 tokens matches the saved vocabulary of 29,905, 264,944 postings and mean document length of 6.2702.

| Validation metric | Mean | Eligible / total |
|---|---:|---:|
| Strict R-cap@50 | 0.507601 | 76 / 96 |
| Strict Recall@50 | 0.432103 | 76 / 96 |
| Broad Recall@50 | 0.236355 | 96 / 96 |
| Judged@5 | 0.850000 | 96 / 96 |
| Judged@50 | 0.787292 | 96 / 96 |
| Full NDCG@10 | 0.585142 | 96 / 96 |
| Oracle NDCG@10, pool 50 | 0.815808 | 96 / 96 |

The earlier verification independently recomputed the historical initial S1 metrics from saved rankings and cleaned validation judgments. All 4,320 original per-query records and 45 aggregate records match the canonical run exactly by key. Judged@5 adds 96 per-query rows and one aggregate row. The run_03 check compared saved artifacts directly.

The 38,742 [prediction rows](../results/sparse/s1_bm25_baseline/predictions.csv) have valid catalog IDs, contiguous ranks, unique products per query and positive finite scores in the expected order, including ID order for exact score ties. Restoring query 168's empty list from the frozen validation IDs reproduces the [retrieval summary](../results/sparse/s1_bm25_baseline/retrieval_summary.json). Five lists are shorter than 50 and 28 are shorter than 500. Strict Recall reaches 0.736319 at 500. The cause of missed Exact products remains open.

The canonical [benchmark](../results/sparse/s1_bm25_baseline/benchmark.json) recorded 0.958 s for index construction and 0.0470 s for model initialization. Mean, p50 and p95 top-500 CPU latency were 0.291, 0.257 and 0.642 ms. Estimated index and combined index/model structures were 13,405,351 and 15,428,479 bytes. RSS, transient allocation peaks and serialized size remain unmeasured. The runs establish effectiveness reproducibility in the recorded environment. Held-out effectiveness remains outside the verification.

## S2 preparation

The eight JSON configurations in `configs/sparse/` cover F2 and F4 plus KV/V variants of F3, F5 and F6. They preserve S1 P0, BM25 parameters, validation split, retrieval depth, cutoffs and pool sizes. Synthetic integration verifies that an attribute key can contribute a match in KV and is excluded in V. No S2 run on WANDS has been executed.

An S1 regression run using the current runner wrote to a temporary directory. Predictions, per-query metrics, aggregates and retrieval summary matched the canonical artifacts byte for byte. Dataset metadata matched, including all fingerprints and index statistics. The temporary output was removed, and canonical artifact hashes were unchanged. Timing and environment records were outside the equality check.

## Protocol discrepancies and technical debt

| Issue | Current evidence and implication |
|---|---|
| P0 preserves only internal punctuation | Sparse protocol §5.1 calls for preserving numerical expressions and product identifiers. P0 strips punctuation at either boundary and can change their meaning. Keep S1 as the reference and resolve the treatment of those tokens in S3. |
| Preliminary benchmark gaps | General protocol §§10.2, 10.7 and 10.9 call for recorded execution settings, sparse offline costs and storage measurements. S1 records one combined tokenization/index build time and estimates in-memory sizes. Separate preprocessing timing, serialized size and explicit precision/batch metadata are absent. Effective thread settings are unknown. Full RSS and deployment measurements remain planned. |
| Judged cutoff reporting | General protocol §5.4 calls for Judged for retrieved and final ranked lists. The historical initial run predates the cutoff-union change. The canonical run reports one Judged record per cutoff in the retrieval/ranking union, including Judged@5 for all 96 validation queries. |
| Sparse sequence across protocols | General §7.2 lists field-aware variants before its hyperparameter experiment. Sparse §9 explicitly sequences standard BM25 tuning (S4) before weighted field BM25 and BM25F (S5–S6). The handoff follows the specific sparse sequence. |
| Config and output safeguards | The CLI validates the BM25/P0 validation mode and representation parameters and rejects existing output directories. Missing keys can raise `KeyError`, and the callable runner bypasses the CLI config gate. The output directory is created exclusively after computation, but a write failure can leave a partial run. Prediction CSV relies on frozen query metadata to recover empty lists. |
| API assumptions | The caller enforces matching tokenizers and keeps index arrays and model parameters stable. Top-K assumes finite scores and unique product IDs. Evaluators require qrel entries even for queries with zero judgments, while the qrel builder omits such queries. S1 has no validation queries with zero judgments. |
| Bootstrap numeric range | Finite inputs near float64 limits can overflow group sums or paired subtraction. WANDS metrics in [0, 1] stay within the intended numeric range. |
| Split provenance and benchmark accounting | The loader pins the assignment hash and validates raw hashes, group integrity and counts. It does not validate `split_summary.csv` or the algorithm metadata against the generator. The generator refuses to overwrite existing split artifacts. Split metadata records scikit-learn but omits other historical environment versions. Memory estimates rely on private model state and limited object-graph accounting. |

## Remaining work and dependencies

1. **Run S2 and compare representations.** Run the eight validated configurations on the fixed validation split at the S1 BM25 settings. Use the [S1 analysis notebook](../notebooks/03_sparse_retrieval.ipynb) as the reference for missed Exact products and short lists. Apply the tested group-aware bootstrap to configuration comparisons on aligned eligible queries before drawing conclusions. Keep query macro averaging and use the fixed validation split.
2. **Complete S3–S7.** Establish preprocessing rules in S3, tune promising standard BM25 representations in S4 with index reuse, then implement weighted field BM25 and BM25F in S5–S6. Set the field weight search space using S2 evidence. S7 compares retained alternatives on effectiveness, efficiency, judgment coverage and oracle potential. Optional lexical variants and advanced pruning remain deferred.
3. **Develop dense, hybrid and reranking stages.** Use exact pretrained dense retrieval as the initial reference before supervised adaptation. Define supervision and negative sampling before training, including treatment of unjudged pairs. A selected supervised model is needed for training-data scaling, and ESCI transfer requires a dedicated mapping and budget. Hybrid fusion requires sparse and dense candidates. Global shortlisting and fixed pools precede controlled reranker comparisons, with a no-reranking reference for each shortlisted retriever.
4. **Select, lock and evaluate final pipelines.** Full benchmarking and validation comparisons precede best-quality and CPU-efficiency selection under the existing quality tolerance. Freeze configurations, training schedules and confirmatory hypotheses before supervised refitting on train plus validation and held-out evaluation. Robustness and catalog evolution diagnostics, demonstration and final report remain future work.

Separate development decisions include P0 boundary protection and its relationship to the frozen baseline, feature serialization and field weight search, benchmark storage and timing scope, and whether to harden the runner's configuration, provenance and output contracts before adding new experiment modes. Any protocol change follows the amendment rules in general protocol §8.7.
