# Project Status and Development Handoff

**Snapshot:** 2026-12-08

**Current stage:** R6 quality experiments are closed. The best-quality pipeline is frozen at **0.7662 validation Full NDCG@10**. It uses `h2_l500_a50_rrf_k60`, budget 100, CE-R7 Ettin 400M at revision `5dca36282a5d85f368d2544002513a29159b4c9e`, F5/R1, Q0, a 256-token limit, and weighted RRF with k=60 and CE weight 0.4. The efficiency-oriented configuration is pending comparable CPU benchmarking. R7 froze eight validation-matched configurations and generated judgment-free candidate pools for all 95 test queries. Kaggle scoring and held-out metric evaluation are complete. The locked CE-R7 fusion pipeline at budget 100 achieved **0.7777 test Full NDCG@10**. [R7 test results](experiments/08_held_out_test_evaluation.md) [Frozen R7 manifest](../results/final_evaluation/r7/evaluation_manifest.json) · [Kaggle scoring notebook](../notebooks/13_held_out_test_scoring.ipynb) [Quality lock and CPU candidates](experiments/07_cross_encoder_reranking.md#17-quality-lock-and-held-out-handoff)

The original fusion grid led at 0.7621 with category-aware R5, CE-R4, budget 100, and weighted RRF (k=60, CE weight 0.4). Both scaling checkpoints completed, and CE-R7 improved the saved best by +0.0041 in the incremental fusion grid. Both CE-S1 and CE-S2 finished below matched CE-R4. Their weights remain on Kaggle. [R6.4 results](experiments/07_cross_encoder_reranking.md#15-r64-offline-retrievalreranker-score-fusion) · [Scaling results](experiments/07_cross_encoder_reranking.md#16-bounded-ettin-scaling) · [Rerun inventory](experiments/07_cross_encoder_reranking.md#14-rerun-inventory)

The [architecture](architecture.md) describes the current implementation. The [general protocol](experimental_protocol.md) and [sparse protocol](experiments/01_sparse_retrieval.md) govern methodology.

## Implementation and test status

| Component | Evidence and status |
|---|---|
| Data audit and EDA | Both notebooks exist, including audit and Final Query Groups sections. Saved notebook outputs were outside this review. |
| Frozen data splits and loader | Independently matched all 231,859 cleaned judgment triples, all 480 group and split assignments, and protocol eligibility counts. Two external-directory runs reproduced all three split artifacts byte for byte. The generator now supports explicit output paths and protects existing artifacts. Saved notebook outputs were outside the review. |
| Relevance, metrics, validation, evaluation and aggregation | Tested on fixed reranking pools and retrieval with overlapping cutoffs. The Judged regression covers the cutoff union, empty results and empty qrels. Offline cross-encoder scoring and evaluation run in notebooks. A composed online end-to-end runner remains planned. |
| P0, inverted index, BM25 and top-K | Implemented and tested, including manual/reference scoring, randomized cases, deterministic ties and the largest finite `k1` regression. |
| Sparse runner and representation | Ordered F1–F7 serialization and all nine S2 configurations are tested. Synthetic S1, S2 F6 KV/V and F7 CLI runs cover selected fields, full-catalog indexing, short and empty results, the nine artifact schemas and overwrite protection. |
| Lightweight benchmarking | Tests cover latency call counts, shuffled execution and input mapping, summaries and validation, memory deduplication, array bases and array lifetimes during generator iteration, and environment metadata and fallbacks. |
| Group-aware statistics | Query-weighted percentile bootstrap intervals and paired differences are implemented and covered by deterministic tests. Callers must align eligible queries before pairing. Runner integration and confirmatory testing remain planned. |
| Dense encoding and exact search | Pinned CPU encoder, sequential catalog runner, NumPy persistence, cache validation and exact cosine top-K are implemented and tested. See [dense catalog encoding](#dense-catalog-encoding) for run evidence. The validation runner is implemented and integration-tested with synthetic inputs for all five configurations. The ten configured D1–D4 validation runs are complete. |
| Further experiments | S4 and S5 are complete. S6 and further preprocessing remain conditional. R3 dense representation and R4 supervised bi-encoder adaptation are complete. R5 Q0 hybrid refinement is complete. R6 pretrained comparisons and CE-S1/CE-S2 are complete. Offline retrieval–reranker fusion is complete. |

The earlier sparse-stage pytest suite passed **524 tests** with zero skips using `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`. By area, there were 66 data, 164 evaluation, 109 preprocessing, 113 retrieval, 54 sparse runner and 18 benchmarking cases. Coverage here refers to the test inventory. Line and branch coverage were unmeasured.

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

## S2 product representation

The eight original JSON configurations in `configs/sparse/` cover F2 and F4 plus KV/V variants of F3, F5 and F6. They preserve S1 P0, BM25 parameters, validation split, retrieval depth, cutoffs and pool sizes. Synthetic integration verifies that an attribute key can contribute a match in KV and is excluded in V. All eight original WANDS validation runs are saved under `results/sparse/`. The [sparse notebook](../notebooks/03_sparse_retrieval.ipynb) compares them with canonical F1 using aligned validation records, group bootstrap intervals, paired contrasts and observed quality–efficiency frontiers. Configuration, fingerprints, full index counts, validation query IDs, metric record coverage and eligibility passed the integrity checks. The index artifacts do not list individual indexed IDs.

The validation-driven [F7 amendment](experiments/01_sparse_retrieval.md#41-exploratory-f7-follow-up-2026-12-03) adds product class and category hierarchy to name and description without structured features or query_class. F7 is saved in `results/sparse/s2_bm25_f7/` and included in the notebook quality, efficiency, paired bootstrap and Pareto summaries. Category-aware WANDS candidate mining may bias judgment coverage. Product-category provenance remains unclear.

All nine S2 runs record commit `4d3a7aa512cabf0b68a8bfc12e2c604284023c42` with `dirty=true`. The clean S1 commit differs. F7 recorded CPU model `i386` whereas the earlier runs recorded the Intel model string. The other recorded system, hardware, software and thread fields and latency settings match. Exact CPU-model comparability, uncommitted changes and effective thread counts remain unverified. The S1 build timing predates representation serialization, and each configuration has one saved benchmark. Memory estimates describe objects rather than process RSS. All validation comparisons are exploratory.

S2 representation selection is complete for sparse development. Retain **F1** as the reference baseline, **F4** as the lightweight candidate, **F7** as the balanced candidate and **F6-V** as the best-quality candidate. These roles apply to sparse product representations. Final retrieval configurations and dense representations remain open. F7 preserves about 97.4% of the F6-V primary point estimate while using about 30.2% less estimated retriever memory. Their paired interval includes zero and does not establish equivalence. [Selection rationale and validation results](experiments/01_sparse_retrieval.md#42-s2-representation-selection-2026-12-03)

[Query Understanding and Category-aware Search](experiments/02_category_aware_search.md) is a core cross-stage research direction. Q1 starts with BM25 on F4, F7 and F6-V against corresponding query-only Q0 references. Category prediction and compatibility are planned as model-independent research components.

An S1 regression run using the current runner wrote to a temporary directory. Predictions, per-query metrics, aggregates and retrieval summary matched the canonical artifacts byte for byte. Dataset metadata matched, including all fingerprints and index statistics. The temporary output was removed, and canonical artifact hashes were unchanged. Timing and environment records were outside the equality check.

## Q1 category query expansion

The Q1 configurations `q1_bm25_f4`, `q1_bm25_f7` and `q1_bm25_f6_v` match their saved S2 configurations except for the configuration and experiment IDs and the added `query_representation.method = category_expansion`. Synthetic tests cover configured methods, missing-class fallback, candidate changes, exact scores when expansion adds no new P0 terms, and the shared retrieval and benchmark path. Legacy configs default to `original` without modifying the configuration.

A temporary WANDS Q0 run of canonical S1 reproduced predictions, per-query and aggregate metrics, retrieval summary, dataset metadata and saved configuration byte for byte. The temporary artifacts were removed. All three WANDS Q1 validation runs and the [Q1 notebook analysis](../notebooks/03_sparse_retrieval.ipynb#q1-category-query-expansion) are complete. Each pair matched on saved fingerprints, index statistics, validation queries, groups and metric eligibility.

| Representation | Q0 Strict R-cap@50 | Q1 Strict R-cap@50 | Q1 − Q0 | 95% paired group bootstrap CI |
|---|---:|---:|---:|---|
| F4 | 0.526417 | 0.585970 | +0.059552 | [0.006873, 0.112852] |
| F7 | 0.572093 | 0.598085 | +0.025993 | [−0.025203, 0.075601] |
| F6-V | 0.587637 | 0.623240 | +0.035603 | [−0.004925, 0.076605] |

Of 96 validation queries, 95 had a nonblank class and 90 gained new P0 terms. All six queries without new terms matched exactly on saved predictions, scores and ranks in every pair. Among 76 Strict-eligible queries, 12–18 worsened per representation. The 3–4-token group had the largest mean gain for each representation, and the 5+ group declined in all three. These are exploratory subgroup results. Keep Q1 available as a category-assisted comparison while leaving final configuration selection and Q2 weighting decisions open.

Q0 records commit `4d3a7aa512cabf0b68a8bfc12e2c604284023c42` with `dirty=true` for all three pairs. Q1 records `6b92336b3bb616dd27d5e9ee26034bc11e3d2290`, clean for F4 and dirty for F7 and F6-V. The flags do not identify the historical working-tree changes.

Current latency includes query representation construction inside `search_query`. Historical S1–S2 timings lacked this component, so direct latency comparisons require caution. Q1 timing excludes upstream prediction of the supplied WANDS class. F7 also has differing CPU model strings across the two recordings. Single-run differences do not isolate expansion cost.

## S3 P1 compound splitting

P1a–P1d use the shared F6-V Q0 control and keep its query representation, BM25 parameters and validation settings. They compare independent ASCII hyphen and slash modes using the current tokenizer factory. Unit and synthetic runner tests cover alphabetic-only matching, intra-compound deduplication, cross-token frequencies, config validation, and shared indexing and timed query tokenization. All four WANDS P1 runs and the [P1 notebook analysis](../notebooks/03_sparse_retrieval.ipynb#p1--compound-splitting) are complete. Input fingerprints, catalog counts, validation query IDs, groups and metric eligibility matched the F6-V Q0 control. [Sparse protocol](experiments/01_sparse_retrieval.md#53-p1-compound-splitting-on-f6-v)

Temporary validation runs of S1 and F6-V Q0 reproduced predictions, query metrics, aggregate metrics, retrieval summary, dataset metadata and saved configuration byte for byte. Temporary outputs were removed. Timing and environment records were outside the equality check.

The factory validates the preprocessing ID as a nonblank string and derives behavior from the modes. It does not enforce an ID registry or mode consistency with the ID. The supplied configs explicitly match the planned variants. P1 operates after unchanged P0, so numeric boundary losses remain for P4.

| Variant | Strict R-cap@50 | Δ vs P0 | 95% paired group bootstrap CI |
|---|---:|---:|---|
| P0 | 0.587637 | — | — |
| P1a | 0.605569 | +0.017932 | [0.001047, 0.045259] |
| P1b | 0.606433 | +0.018796 | [0.001446, 0.046344] |
| P1c | 0.588950 | +0.001313 | [−0.005439, 0.011662] |
| P1d | 0.607378 | +0.019741 | [−0.000800, 0.048704] |

The exploratory gains concentrate in a small set of validation queries. None of the 96 queries changed P0 token sequence or set, so the observed changes occurred without direct query-side transformation. Hyphen splitting had the clearest observed gains. Retaining original compounds and adding slash handling had small incremental estimates with intervals spanning zero. P1a and P1b are provisional P5 candidates. Keep P1d available as a secondary comparison and defer final preprocessing selection. At the P1 review, the plan was to evaluate P2–P4 and promising combinations first. The later pipeline-first amendment supersedes that schedule.

P0 recorded commit `4d3a7aa512cabf0b68a8bfc12e2c604284023c42` with `dirty=true`. P1 recorded `fd95ca5e0d7e034450f7958747a351c7ea692e18`, clean for P1a and dirty for P1b–P1d. Recorded system, hardware, software and thread environment settings matched. P1 timing includes query construction and configured tokenization. Historical P0 timing predates query construction, and the measurements are single runs. Object memory estimates do not measure RSS.

## S3 P2 protected Porter stemming

The sole P2 configuration is `s3_bm25_f6_v_p2`, using F6-V Q0 and the existing BM25 and validation settings. The 92 protected terms match the EDA list. The tokenizer applies P0, optional compound splitting and then protected NLTK Porter stemming in original algorithm mode. NLTK 3.10.4 is declared and pinned with its installed dependencies. No language resource downloads are required. The morphology module filename was corrected so the tokenizer imports the existing implementation.

Temporary validation regressions for S1, F6-V Q0, P1a and P1b reproduced their saved configuration, dataset metadata, predictions, per-query metrics, aggregate metrics and retrieval summary byte for byte. Temporary outputs were removed and canonical artifacts were preserved.

The shared LRU cache holds at most 65,536 entries. Existing retriever memory estimates exclude it, and indexing and warm-up can change the cache state seen by later queries. Purely alphabetic identifiers can still be stemmed. NLTK Porter and EDA's SQLite FTS5 Porter may differ. The WANDS P2 validation run and [notebook analysis](../notebooks/03_sparse_retrieval.ipynb#p2--protected-porter-stemming) are complete. [Sparse protocol](experiments/01_sparse_retrieval.md#54-p2-protected-porter-stemming)

P2 Strict R-cap@50 rose from 0.587637 to 0.633075 (+0.045438, 95% paired group bootstrap CI [0.019535, 0.072468]). Of 76 eligible queries in 75 groups, 28 improved, 38 were unchanged and 10 worsened. Mean document length was exactly unchanged. Vocabulary fell 13.38%, postings fell 3.51% and estimated retriever memory fell 7.45% before accounting for the cache. Stemming changed 106 of 322 token occurrences and both the sequence and unique set for 70 of 96 validation queries. Keep P2 as a provisional P5 candidate.

P0 and P2 match on saved input fingerprints, catalog count, validation query IDs, group IDs and metric eligibility. Recorded OS, hardware, software and thread environment settings match. P2 records commit `4e3c373c3d58e7861b0ad897ffc0d3a4696e64b7` with `dirty=true`. The flag does not identify historical working-tree changes. Historical P0 timings predate query representation construction, and the saved measurements are single runs.

## S3 P3 conservative stop-word removal

The sole P3 configuration is `s3_bm25_f6_v_p3` on F6-V Q0. Its optional conservative filter removes 27 heuristic stopwords after P0. The independent P3 run leaves compound splitting and stemming disabled. For future combinations the order is P0, compound splitting, stop-word removal and then stemming. All protected terms are excluded from removal. Retained tokens preserve their order and repetitions. Empty token lists receive no fallback, while documents and queries remain in the catalog and evaluation sets. An alphabetic identifier that matches a removable token can be lost. [Sparse protocol](experiments/01_sparse_retrieval.md#55-p3-conservative-stop-word-removal)

Temporary validation regressions for S1, F6-V P0, P1a, P1b and P2 reproduced all six deterministic artifacts per run byte for byte. Temporary outputs were removed and prior configurations and artifacts retained their hashes.

The [P3 notebook analysis](../notebooks/03_sparse_retrieval.ipynb#p3--conservative-stop-word-removal) matched the F6-V Q0 control on fingerprints, catalog count, validation IDs, groups and metric eligibility. P3 Strict R-cap@50 was 0.591370 (+0.003733 vs P0, 95% paired group bootstrap CI [0.000526, 0.007754]). Of 76 eligible queries in 75 groups, 11 improved, 63 were unchanged and two worsened. Only one validation query lost a token (“an”), and its Strict R-cap@50 was unchanged. No validation query or catalog document became empty.

Mean document length fell 4.89%, vocabulary fell by 27 terms, postings fell 4.00% and estimated retriever memory fell 2.03%. P3 recorded commit `8d5ebe85b385f029b35865bc01a78203de5486c2` with `dirty=true`. Recorded OS, hardware, software and thread environment settings matched the comparison runs. Historical P0 timing excludes query construction, latency comes from single runs, and P2 memory excludes its global stemming cache. Retain P3 as a lower-priority P5 candidate for efficiency. Final preprocessing selection remains open.

## Reduced P5 combined preprocessing

The [reduced P5 plan](experiments/01_sparse_retrieval.md#56-s3-execution-strategy) compares two F6-V Q0 configurations at the existing BM25 and validation settings. `s3_bm25_f6_v_p5a` combines ASCII hyphen splitting with protected Porter stemming. `s3_bm25_f6_v_p5b` adds conservative stopword removal before stemming. Both preserve slash compounds. The existing loader and tokenizer validate both configurations. Both WANDS validation runs and the [P5 notebook analysis](../notebooks/03_sparse_retrieval.ipynb#p5--combined-preprocessing) are complete. The [F4 P5b](../configs/sparse/s3_bm25_f4_p5b.json) and [F7 P5b](../configs/sparse/s3_bm25_f7_p5b.json) transfer configurations passed the existing loader. Both copy the F6-V P5b preprocessing block exactly and preserve their S2 Q0 representation, BM25 and validation settings.

P5a and P5b matched P0 and P2 on saved input fingerprints, catalog counts, validation query IDs, group IDs and metric eligibility. Recorded OS, hardware, software and thread environment settings matched. Both P5 runs recorded commit `59d9438ebb0dacaf016a648582af1b81bbb33341` with `dirty=true`.

Strict R-cap@50 was 0.633075 for P2, 0.642508 for P5a and 0.642985 for P5b. The exploratory paired differences were +0.009433 for P5a minus P2 (95% CI [−0.001121, 0.025632]), +0.000477 for P5b minus P5a ([−0.001513, 0.002434]), and +0.009911 for P5b minus P2 ([−0.000884, 0.026114]). None of these intervals establishes equivalence. P5a had slightly higher full and pool-oracle NDCG point estimates than P5b.

Selected **P5b** as the shared provisional F4/F7 transfer configuration. Relative to P2, it has 3.23% fewer postings and 6.13% lower estimated retriever memory, with a higher primary point estimate. P5a and P2 are retained as historical alternatives. Historical timing scopes differ, timings are single-run observations, and memory estimates omit the stemming cache.

## P5b transfer and provisional sparse baselines

The F4 and F7 validation transfers are complete. Their [notebook analysis](../notebooks/03_sparse_retrieval.ipynb#p5b-transfer-and-provisional-sparse-baseline-selection) reconciles fingerprints, settings, catalog size, validation groups and metric eligibility across the three P0/P5b pairs. The P5b preprocessing blocks are identical. F4 and F7 P5b recorded commit `b1b03307f77bbeb2ac454dea273896aec5183ea4` with `dirty=true`. The recorded environment fields matched across the transfer comparisons except for the F7 P0 CPU label (`i386`).

Strict R-cap@50 rose from 0.526417 to 0.565648 for F4, 0.572093 to 0.627715 for F7, and 0.587637 to 0.642985 for F6-V. Exploratory paired 95% group-bootstrap intervals for the gains were [−0.004363, 0.087111], [0.019310, 0.096121], and [0.023366, 0.091679], respectively. The F4 gain is less certain. The separate intervals do not establish between-representation differences.

| Role | Config ID | Strict R-cap@50 | Gain vs S1 | Paired 95% CI |
|---|---|---:|---:|---|
| Original reference | `s1_bm25_baseline` | 0.507601 | — | — |
| Provisional best quality | `s3_bm25_f6_v_p5b` | 0.642985 | +0.135385 (+26.67%) | [0.070210, 0.201838] |
| Provisional efficiency | `s3_bm25_f4_p5b` | 0.565648 | +0.058048 (+11.44%) | [0.004622, 0.115883] |

F6-V P5b leads on the primary metric and Strict Recall among the consolidated Q0 configurations. F4 P5b raises pool-oracle NDCG@10 from S1’s 0.815808 to 0.860185 at 15.36 MiB estimated retriever memory versus S1’s 14.71 MiB. Keep F7 P5b as a historical intermediate candidate (0.627715 Strict R-cap@50, 0.904532 pool-oracle NDCG and 33.66 MiB, versus 53.34 MiB for F6-V P5b). Estimated memory excludes the stemming cache. Cache state, historical benchmark scope and single-run variability limit timing comparisons. Q1 remains a separate category-assisted comparison. These selections are provisional for dense and hybrid comparisons. Final system selection remains open.

## Protocol discrepancies and technical debt

| Issue | Current evidence and implication |
|---|---|
| P0 preserves only internal punctuation | Sparse protocol §5.1 calls for preserving numerical expressions and product identifiers. P0 strips punctuation at either boundary and can change their meaning. Keep S1 as the reference. Boundary recovery is deferred to P4. |
| Preliminary benchmark gaps | General protocol §§10.2, 10.7 and 10.9 call for recorded execution settings, sparse offline costs and storage measurements. S1 records one combined tokenization/index build time and estimates in-memory sizes. Separate preprocessing timing, serialized size and explicit precision/batch metadata are absent. Effective thread settings are unknown. Full RSS and deployment measurements remain planned. |
| Judged cutoff reporting | General protocol §5.4 calls for Judged for retrieved and final ranked lists. The historical initial run predates the cutoff-union change. The canonical run reports one Judged record per cutoff in the retrieval/ranking union, including Judged@5 for all 96 validation queries. |
| Sparse sequence across protocols | General §7.2 preserves the original E1 experiment identifiers. The pipeline-first amendments in general §7.10 and sparse §9 give the current order. |
| Config and output safeguards | The CLI validates BM25, the validation split, representation parameters and tokenizer options and rejects existing output directories. Missing keys can raise `KeyError`, and the callable runner bypasses the CLI config gate. The output directory is created exclusively after computation, but a write failure can leave a partial run. Prediction CSV relies on frozen query metadata to recover empty lists. |
| API assumptions | The caller enforces matching tokenizers and keeps index arrays and model parameters stable. Top-K assumes finite scores and unique product IDs. Evaluators require qrel entries even for queries with zero judgments, while the qrel builder omits such queries. S1 has no validation queries with zero judgments. |
| Bootstrap numeric range | Finite inputs near float64 limits can overflow group sums or paired subtraction. WANDS metrics in [0, 1] stay within the intended numeric range. |
| Split provenance and benchmark accounting | The loader pins the assignment hash and validates raw hashes, group integrity and counts. It does not validate `split_summary.csv` or the algorithm metadata against the generator. The generator refuses to overwrite existing split artifacts. Split metadata records scikit-learn but omits other historical environment versions. Memory estimates rely on private model state and limited object-graph accounting. |

## Dense catalog encoding

The overnight D1/D2 run saved all five indexes for the full frozen WANDS catalog. Each contains 42,994 aligned product IDs and a `42,994 × 384` matrix of L2-normalized float32 vectors. The log records five successful saves and three Transformers tokenizer deprecation warnings. It records no failures. [Encoding log](../dense_encoding.log)

| Configuration | Encoding time (s) | Products/s | Saved size (MiB) | Cache validation |
|---|---:|---:|---:|---|
| `d1_minilm_f1` | 192.01 | 223.91 | 63.31 | Pass |
| `d2_bge_f2` | 3,939.66 | 10.91 | 63.31 | Pass |
| `d2_e5_f2` | 3,935.45 | 10.92 | 63.31 | Pass |
| `d2_minilm_f2` | 1,746.33 | 24.62 | 63.31 | Pass |
| `d2_msmarco_f2` | 1,928.17 | 22.30 | 63.31 | Pass |

Times and throughput come from each index's `metadata.json` under `results/dense/catalog_indexes/`. The encoding interval covers batched inference and output normalization. Serialization and model loading were timed separately, and the log reports save times of 0.27–0.41 s. Saved size sums both NumPy files and metadata. The run used Intel macOS 13.6.7, Python 3.11.9, PyTorch 2.2.2, Transformers 4.44.2 and Sentence Transformers 3.1.1 on CPU with batch size 16. Tokenizer parallelism was disabled. The recorded BLAS and OpenMP thread environment variables were unset.

The read-only cache inspection validated all five indexes against the current configurations and frozen catalog. It checked the catalog fingerprint, exact product ID order, configuration identity, checksums, shape, dtype and unit norms. A separate 17-product smoke run exercised all five configurations through the default runner and verified cache reuse on restart. The latest full suite passed **575 tests**, including real CPU inference for all four pinned checkpoints. Tests cover tokenization, effective right-truncation limits, pooling and prefixes, as well as exact cosine scoring, nonfinite filtering, nonpositive scores, deterministic boundary ties and ID alignment. Two tokenizer deprecation warnings were reported by pytest.

The validation-runner update passed **576 tests**, including synthetic CLI integration for all five configurations and the four local checkpoint inference tests. Seven tests that read the real WANDS inputs or split assignments were excluded from that run.

## Dense D1/D2 validation

All five dense runs completed on validation using the saved catalog indexes. D1 MiniLM exceeded its field-matched F1 BM25 reference by .0503 on Strict R-cap@50 (95% paired CI [.0034, .1002]). On F2, MiniLM, BGE and E5 had intervals spanning zero against BM25. MS MARCO had a negative difference with an upper interval bound close to zero. [Validation metrics, controlled comparisons and efficiency measurements](experiments/03_dense_retrieval.md#10-d1d2-validation-report)

The shortlist entering D3 was **E5-small-v2** for deeper strict recall and small-pool oracle quality, and **all-MiniLM-L6-v2** for lower measured CPU latency and faster catalog encoding. BGE had a higher primary point estimate than E5, with a paired interval spanning zero. E5's primary difference from MiniLM is also unresolved. The F5 comparison and updated roles are recorded below. [Shortlist rationale and uncertainty](experiments/03_dense_retrieval.md#104-preliminary-d3-shortlist)

## Dense D3/D4 validation

All five queued D3/D4 runs completed and passed artifact and cache verification. On Strict R-cap@50, E5 F5 and F7 improved over E5 F2 in the exploratory paired comparisons. Both incremental F6 intervals and both MiniLM field-change intervals span zero. [D3/D4 validation report and paired comparisons](experiments/03_dense_retrieval.md#11-d3d4-validation-report)

The provisional shortlist is **E5 F7** as the balanced candidate, **E5 F5** as the category-independent alternative, **E5 F6** as the retrieval-quality reference, **MiniLM F1** as the efficiency baseline, and **BGE F2** as a reserve. Further MS MARCO experiments are discontinued. Its D2 results remain available for comparison. [Shortlist rationale](experiments/03_dense_retrieval.md#113-provisional-shortlist)

## Train retrieval preparation

The train-only retrieval export completed successfully for all four configured retrievers. Each covered all 289 fixed training queries against the full catalog at a requested depth of 1,000. The relocated output under `results/train_retrieval/` contains 2,312 CSV files, four per-retriever summaries and a root summary. Each retriever exported 149,524 judged scores separately from its candidates. [Artifact layout and run command](architecture.md#train-retrieval-preparation) · [Root summary](../results/train_retrieval/summary.json)

| Retriever | Candidates | Confirmed irrelevant candidates | Queries with confirmed irrelevant |
|---|---:|---:|---:|
| BM25 F4 P5b | 242,497 | 15,766 | 235/289 |
| BM25 F6-V P5b | 266,198 | 12,778 | 237/289 |
| E5 F6 | 289,000 | 10,809 | 231/289 |
| MiniLM F1 | 289,000 | 12,417 | 230/289 |

Pairwise Jaccard overlap for confirmed irrelevant query–product pairs ranges from .351 to .518. The export keeps unjudged candidates separate from confirmed negatives. The initial R4 pack protocol now uses these exports and the E5 F5 train rankings. [R4 protocol](experiments/03_dense_retrieval.md#13-r4-supervised-bi-encoder-protocol)

## Remaining work and dependencies

The [December 7 amendment](experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07) governs active work. R2 completed S4 and S5. R3 closed without additional pretrained catalog encoding. R4 uses the saved E5 F5/R1 baseline. R5 completed Q0 hybrid selection in both catalog branches. Q1–Q4 and query category prediction are deferred. R6 completed controlled pretrained and supervised comparisons on pools of 50 and 100. R6.4 completed retrieval–reranker score fusion and bounded scaling on the frozen pools. The best-quality configuration is frozen. Comparable CPU benchmarking and held-out evaluation remain pending. [S4/S5 results](experiments/01_sparse_retrieval.md#13-s4-and-s5-optimization)

The R2 validation ablation yields Strict R-cap@50 of 0.6185 for F5-V, 0.6452 for class-only, 0.6364 for hierarchy-only and 0.6430 for both. F6-V retains the highest pool-50 Oracle NDCG@10. S4 carried forward F5-V and class-only, with F6-V as a historical control. The four P0/P5b RRF runs trail standalone P5b on the reported metrics. The best fused Strict R-cap@50 is 0.6331. Retain the single P5b path for this comparison. [Executed results](../notebooks/06_sparse_retrieval_refinement.ipynb)

The 192-product compression check saved 74.30% of feature tokens with values-only, 5.06% with compact keys and values, and 0.09% with selective key retention. Values-only lost useful key context. These variants, field reordering, field-aware budgets, and field-wise retrieval are deferred. [R3 closeout](experiments/03_dense_retrieval.md#r3-closeout-and-r4-representation)

### December 6 handoff (historical)

The [execution roadmap at that snapshot](experimental_protocol.md#end-to-end-execution-amendment-2026-12-05) prioritizes a working search pipeline.

1. Evaluate pretrained cross-encoder reranking on fixed top-50 pools from `h2_l500_a50_rrf_k60` (best quality) and `s3_bm25_f6_v_p5b_l50` (efficiency-oriented), with their no-reranking references. Retain `s3_bm25_f4_p5b_l50` as a lightweight reference.
2. Build a working end-to-end search pipeline and demo.
3. Evaluate targeted supervised improvements based on observed pipeline limitations.
4. Lock the final end-to-end configurations, apply the existing final refit protocol where applicable, and perform held-out evaluation.

The [saved hybrid validation run](../results/hybrid/validation/run_manifest.json) records 240 RRF, 60 score fusion, and 28 standalone baseline configurations using seven validated source runs. Candidate pool and overlap statistics are saved alongside the validation metrics. All 11 configurations passed live ranking parity and completed the [saved CPU benchmark](../results/benchmarks/retrieval_cpu_01/benchmark_summary.json). The selected retrieval configurations are fixed inputs for reranking. Query encoding dominated the dense retrieval path, making encoder inference the leading potential retrieval optimization if pipeline latency warrants it. The hybrid bootstrap inputs are available, while previously computed hybrid intervals remain unverified. [Retrieval results and handoff](experiments/06_retrieval_results.md) Sparse indexes are currently in memory only. Retrieval error analysis and the D0 tokenization, truncation and attribute audits remain pending for representation decisions.

Supervised bi-encoder fine-tuning, negative sampling and hard negative mining, the training query-group learning curve and cross-domain retrieval pretraining are deferred. The train exports remain available. Further fusion and efficiency work has [revisit conditions in the backlog](experiment_backlog.md#5-hybrid-retrieval).

P4 and S7 are deferred. S4 BM25 tuning, S5 field weighting and S6 BM25F remain high-priority deferred experiments. Q2 is a high-priority candidate after a dense baseline. Reconsider Q3 and Q4 across dense, hybrid and ranking architectures. Deferred work is optional and depends on observed limitations, expected system-level improvements and available time. Avoid exhaustive factorial searches. Keep sparse configurations provisional, preserve fixed splits and evaluation definitions, and keep held-out data isolated until final evaluation.

Separate development decisions include P0 boundary protection and its relationship to the frozen baseline, feature serialization and field weight search, benchmark storage and timing scope, and whether to harden the runner's configuration, provenance and output contracts before adding new experiment modes. Any protocol change follows the amendment rules in general protocol §8.7.
