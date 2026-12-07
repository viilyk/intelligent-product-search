# System Architecture

**Snapshot:** 2026-12-04

The project evaluates product search on WANDS using unseen queries and a fixed catalog. The sparse pipeline runs BM25 on validation data, and the dense pipeline encodes the catalog and provides exact cosine retrieval. The [general protocol](experimental_protocol.md) defines evaluation and selection. The [sparse protocol](experiments/01_sparse_retrieval.md) defines the S1–S7 sequence. [Project status](project_status.md) records verification and open gaps.

## Repository layout

| Path | Current contents |
|---|---|
| `src/intelligent_product_search/` | `data.py` and the `preprocessing`, `retrieval`, `evaluation` and `benchmarking` subpackages |
| `scripts/` | `create_splits.py` and `run_sparse.py` |
| `configs/sparse/` | S1 name-only baseline, S2 configurations including F7, and Q1 configurations for F4, F7 and F6-V, and S3 P1a–P1d, P2 and P3 on F6-V |
| `data/raw/wands/`, `data/splits/` | Local WANDS inputs and frozen split artifacts |
| `notebooks/` | `01_data_audit.ipynb` and `02_eda.ipynb`. Dataset schema is in `data/README.md`. |
| `tests/` | `test_data.py` plus `evaluation/`, `preprocessing/` and `retrieval/` suites |
| `results/sparse/s1_bm25_baseline/` | Saved S1 validation outputs |

Setuptools discovers packages under `src/`. `pyproject.toml` supports Python 3.11–3.12 and declares NumPy 1.26.4, pandas <3, NLTK 3.10.4 for stemming, and additional analysis and neural dependencies. The sparse runner uses NumPy and pandas. Split generation uses scikit-learn. `requirements-lock.txt` records pins from the verified macOS x86_64/Python 3.11 development environment. The [installation procedure](project_status.md#development-installation) applies them as pip constraints to the requirements declared in `pyproject.toml`.

## Data and sparse retrieval

- `data.load_wands(data_dir)` reads the three tab-separated WANDS files and returns products, queries and labels as DataFrames. `load_dataset(data_dir, splits_dir)` returns products, queries joined with group and split assignments, and cleaned labels. Cleaning first drops identical judgment triples, then removes all judgments for each conflicting query-product pair. Validation requires nonblank product names and queries and checks schema, keys, references, expected counts, reviewed groups and split isolation.
- The loader compares raw SHA-256 values with `split_config.json` and the assignment CSV with a hard-coded SHA-256. It checks group and split counts directly against loaded data. `split_summary.csv` is a diagnostic output of `create_splits.py`. The script reuses the data helpers and accepts `--output-dir PATH`, including directories outside the project root. With no option it targets `data/splits`. It refuses to overwrite any of the three named artifacts. A write failure can leave partial files in the chosen directory. The sparse runner consumes frozen inputs.
- `preprocessing.tokenizer.tokenize(text: str) -> list[str]` applies P0 to queries and product names. It uses NFC, lowercasing and whitespace splitting, trims Unicode category P punctuation at token boundaries, drops empty tokens and preserves internal punctuation and repetitions. This changes boundary-sensitive expressions and identifiers such as `50%`, `-10`, `.5` and `#1234`, narrowing the preservation rule in sparse protocol §5.1. The saved S1 baseline uses this behavior.
- Optional `stopword_removal: {"method": "conservative"}` filters an exact, case-normalized token list after P0 and any configured compound splitting. The heuristic starts from selected articles, pronouns, possessives and forms of “be” and subtracts `PROTECTED_TERMS`, including `a` and `am`. Filtered output preserves the order and repetitions of retained tokens. Empty documents stay in the catalog and empty query token lists return no candidates. Alphabetic identifiers that coincide with removable tokens can be lost.
- Optional `stemming: {"method": "porter"}` runs after P0, optional compound splitting and optional stop-word removal. `preprocessing.morphology.stem_tokens` uses NLTK `PorterStemmer.ORIGINAL_ALGORITHM` and the 92-term EDA protection list in `protected_terms.py`. Only normalized ASCII alphabetic tokens outside the list are stemmed. Numeric and alphanumeric tokens, punctuation-bearing tokens and non-ASCII tokens reaching this stage are preserved. Stemming preserves token order and count, including repetitions. Purely alphabetic brands and identifiers can still be stemmed. NLTK Porter may differ from the SQLite FTS5 Porter and lexical-unit extraction used in EDA. The stemmer requires no NLTK language resources.
- `preprocessing.representation.REPRESENTATION_FIELDS` defines the ordered field lists for F1–F7. `build_product_text(product, *, fields, include_feature_keys=True)` joins serialized fields in that order. Missing scalar text contributes nothing, and F1 preserves the original product name. Class pipes and the spaced hierarchy separator ` / ` become spaces. Feature serialization splits on pipes and the first colon, ignores entries with empty keys or values, and preserves order and repeated pairs. KV includes keys and values. V includes values. The runner tokenizes the resulting text with the configured tokenizer.
- `preprocessing.tokenizer.build_tokenizer(config)` returns P0 directly when both compound modes are `preserve` and stop-word removal and stemming are disabled, including legacy `{"id": "P0"}` configs. Optional `compound_splitting` configures hyphens and slashes independently. `preprocessing.compounds.split_compounds` runs after P0 and matches complete ASCII alphabetic compounds with a single separator family. It deduplicates components within each original token in first-occurrence order and preserves repetitions across original tokens. The runner shares the configured tokenizer between indexing, query retrieval and latency benchmarking. Boundary information removed by P0 remains unavailable to P1. Numeric and unit normalization is reserved for P4.
- `retrieval.inverted_index.InvertedIndex.build(product_ids, texts, tokenizer) -> InvertedIndex` preserves input order and assigns contiguous internal document IDs. Its `PostingList` records have aligned `int32` document IDs and frequencies, with `df` derived from length. The index stores `int64` product IDs, `int32` document lengths and average length, with derived `n_docs` and `vocabulary_size`. It accepts empty documents and rejects empty catalogs, duplicate IDs and unequal input lengths. Posting statistics can be reused across BM25 parameters.
- `retrieval.bm25.BM25(index, tokenizer, k1=1.2, b=0.75)` precomputes positive Lucene-style IDF and length normalization. `score(query) -> np.ndarray` accumulates vectorized posting contributions in a dense float64 score array with binary query-term weighting. The saturation calculation scales by `k1` for `k1 >= 1` to avoid intermediate overflow. `search(query, k=50) -> tuple[np.ndarray, np.ndarray]` returns aligned product IDs and scores. The caller supplies matching tokenizers and keeps the parameters and index contents stable after initialization.
- `retrieval.top_k.select_top_k(scores, product_ids, k) -> np.ndarray` returns internal document IDs. It takes aligned 1-D arrays and a positive integer cutoff and assumes finite scores and unique product IDs. It selects positive scores without padding, resolves boundary ties by ascending product ID and returns descending score order with ascending product ID for ties. The runner assigns 1-based ranks.

The R2 validation notebook uses the same sparse serialization, index and BM25 scorer. F5-C and F5-H append class and hierarchy respectively to F5. Existing F1–F7 fields retain their original definitions. [Sparse refinement protocol](experiments/01_sparse_retrieval.md#12-r2-retrieval-refinement)

`retrieval.weighted_field_bm25.WeightedFieldBM25.build(products, tokenizer, weights, k1=1.2, b=0.75)` builds only positive-weight field indexes and returns the same product-ID and score arrays as `BM25.search`. The stage supplies P5b and Q0. The constructor also accepts aligned prebuilt indexes for reuse. Feature values use existing V serialization. Empty fields remain zero-length documents in the full-catalog IDF denominator and average field length. The model tokenizes each query once, sums weighted float64 BM25 score vectors over all product IDs, and calls the existing deterministic top-K selector. Name weight is fixed at 1 and omitted non-name weights default to zero. The S4/S5 notebook and its fresh-process benchmark use this API. The existing sparse CLI continues to run concatenated BM25.

## Query representation

`preprocessing.query.build_query_text(query, *, method="original")` converts query metadata into text independently of product serialization, tokenization and relevance judgments. Configuration uses semantic method names. The `original` method preserves raw query text and does not look up `query_class`. The `category_expansion` method appends the trimmed supplied class. Null or blank class values preserve the original query. The class key must be present in expansion mode. P0 tokenization and binary BM25 term weighting run downstream, so repeated terms add no extra weight.

`load_config(path)` accepts optional `query_representation: {"method": "..."}`. Legacy configurations default to `original` without modifying the loaded configuration or its saved snapshot. Both `run_retrieval` and `benchmark_retriever` call `search_query`, which builds the query text and runs BM25 search.

## Evaluation interfaces

`evaluation/relevance.py` builds nested qrels via `build_qrels(labels)`, rejects duplicate pairs and unknown labels, and maps Exact, Partial and Irrelevant to grades 2, 1 and 0. Unjudged pairs have no qrel entry and contribute zero gain at their original rank. `evaluation/metrics.py` provides Recall, R-cap, Judged, DCG, ideal DCG and NDCG. `evaluation/validation.py` checks cutoffs, prediction coverage, depth, catalog IDs, duplicates, pool membership, ranking completeness and metric record consistency.

| Entry point | Inputs and result |
|---|---|
| `evaluate_retrieval(predictions, queries, qrels, catalog_ids, config_id, retrieval_depth, retrieval_cutoffs, ranking_cutoffs, pool_sizes)` | DataFrame with strict/broad Recall and R-cap, Judged at the union of retrieval and ranking cutoffs, full NDCG and oracle NDCG at ranking cutoffs |
| `evaluate_ranking(predictions, candidate_pools, queries, qrels, catalog_ids, config_id, pool_size, ranking_depth, ranking_cutoffs)` | DataFrame with full, pool and oracle NDCG plus Judged at ranking cutoffs for supplied fixed pools |
| `aggregate_metrics(results)` | DataFrame with query-level macro averages and counts of eligible and total queries |

The first two functions live in `evaluation/evaluator.py`. They accept mappings from query ID to ordered product IDs, including empty lists, and require query metadata and a qrel mapping for each evaluated query. An explicitly empty qrel mapping is accepted. `build_qrels` alone omits queries without any rows, so callers must supply empty mappings when needed. Aggregation lives in `evaluation/aggregation.py`. Ineligible metric values are NaN.

## Sparse runner and output contract

`scripts/run_sparse.py --config PATH` accepts optional `--data-dir`, `--splits-dir` and `--output-dir`. Defaults are project-root-relative `data/raw/wands`, `data/splits` and `results/sparse/<config_id>`. `load_config(path)` restricts the CLI to BM25 and validation and validates tokenizer options through the factory. It validates the configured representation ID and exact ordered field list, and requires a Boolean `include_feature_keys` precisely for representations with product features. `run_experiment(config, data_dir, splits_dir, output_dir)` expects the caller to validate the config. It indexes the full catalog, retrieves for validation queries sorted by query ID, evaluates and aggregates, benchmarks separately and writes a new output directory. Effectiveness evaluation has access to qrels. BM25 inference receives only the query and catalog index. The CLI rejects existing output directories up front. Saving is non-atomic and can leave partial files after a write failure.

| File | Format |
|---|---|
| `config.json` | Input configuration snapshot |
| `dataset.json` | Dataset and evaluation counts, raw/input split hashes and index counts |
| `environment.json` | UTC timestamp, system, hardware, software, thread environment variables and Git metadata when available |
| `predictions.csv` | `query_id, product_id, rank, score` |
| `query_metrics.csv` | `config_id, query_id, query_group_id, split, metric, k, pool_size, value, eligible` |
| `aggregate_metrics.csv` | `config_id, split, metric, k, pool_size, mean, n_eligible, n_queries` |
| `retrieval_summary.json` | Empty/short-list counts and candidate count statistics |
| `benchmark.json` | Build and model initialization seconds, latency settings/summary in ms and memory estimates in bytes |
| `latency.csv` | `pass, query_id, latency_ms` in original query order within each 1-based pass |

CSV uses blank cells for absent pool sizes and undefined metrics. JSON rejects nonfinite numbers. Reconstruct empty prediction lists from the selected query IDs.

## Benchmarking and extension boundaries

- `benchmarking.latency.measure_latency(operation, inputs, n_warmup=10, n_passes=5, seed=42) -> np.ndarray` returns float64 timings shaped as passes × inputs in original input order. It times synchronous calls with `perf_counter_ns` after sampled warm-up and shuffles execution within each pass. `summarize_latency(latencies)` reports count, mean, p50, p95, min and max. The current runner times query representation construction, configured tokenization and loaded top-500 search through ranked arrays. Historical S1–S2 measurements predate query representation construction. Q1 timing excludes upstream class prediction because WANDS supplies the class.
- `benchmarking.memory.array_memory_bytes(arrays)` sums distinct array payloads by object identity. `estimate_object_memory_bytes(obj)` walks supported containers, dataclasses and array bases. The runner estimates the index plus BM25 IDF and length normalization via private attributes. These estimates omit transient scoring allocations, and shared views and object arrays have limited accounting. They also exclude the process-global stemming LRU cache, which holds up to 65,536 token entries. Index construction can populate the cache before evaluation, benchmark warm-up and timed queries. Record process and cache conditions when interpreting build and retrieval latency.
- `benchmarking.environment.collect_environment(project_root)` records environment metadata. Thread variables can be unset and give no effective thread counts. Hardware fields and Git metadata depend on platform and command availability.
- Planned boundaries include field-aware sparse scoring, a composed search pipeline and group-aware statistics. Full-system benchmarking and robustness/catalog evolution also remain planned. Sparse index persistence and advanced sparse pruning are deferred. CPU is the reference inference environment. GPU inference remains optional.


## Unified CPU retrieval benchmark

`scripts/benchmark_retrieval.py` launches a fresh worker for each selected configuration and each phase. It sets CPU environment variables before workers import numerical libraries. The parity phase checks live rankings against saved source prefixes and reconstructed hybrid references. Separate workers record end-to-end timing, component timing, and initialization and process RSS. `HybridRetriever` calls the sparse branch, the dense branch, and fusion sequentially. Dense workers load the validated catalog cache. The [benchmark protocol](experiments/05_retrieval_benchmarking.md) specifies the thread policy, shortlist, and outputs.

## Retrieval handoff to reranking

R5 uses saved Q0 source rankings offline and retains the sequential live retrieval path. The benchmark runner supports R5 manifests and output budgets of 50 and 100. Top-50 benchmark coverage is complete. The top-100 series remains partial.

R6 consumes frozen ordered validation pools for historical H2 L500 RRF, category-free S4 + D3 L500 score fusion, category-aware S4 + D3 L200 RRF, and category-aware S4 BM25. Each provider has top-50 and top-100 rankings and matching no-reranking controls. The pool manifest defines identity and provenance. [Final retrieval handoff](experiments/06_retrieval_results.md#r5-closeout-and-r6-validation-handoff)

The [pretrained notebook](../notebooks/11_cross_encoder_reranking.ipynb) loads pinned native pair tokenizers and scalar heads, including the complete Ettin modular checkpoints. It uses Q0, query-preserving truncation, and a deduplicated pair union for a fixed scoring configuration. CE-R4 (Ettin 68M, F5/R1, 256 tokens) achieved 0.7483 validation Full NDCG@10 with category-aware R5 at budget 50. Frozen provider files retain the original rank and retrieval score. Pretrained pair-score files retain raw logits keyed by query and product ID.

The [training notebook](../notebooks/12_cross_encoder_training.ipynb) reuses the scorer and evaluator from the pretrained notebook and consumes the verified epoch schedule from `scripts/prepare_r4_packs.py --stage r63`. Both CE-S1 and CE-S2 completed and trailed matched CE-R4. Weight files remain on Kaggle. The shared evaluator preserves frozen validation membership and the existing metric and eligibility rules. CE-S3 is deferred. [R6 artifacts and rerun settings](experiments/07_cross_encoder_reranking.md#14-rerun-inventory)


`scripts/run_r64_fusion.py` joins saved raw logits to the frozen provider scores and ranks and evaluates weighted RRF and per-query, per-pool min-max linear fusion. The original grid and scaling extension live in `results/reranking/r64-fusion/` and `results/reranking/r6-scale-fusion/`. The extension uses the CE-R6 and CE-R7 score artifacts under `results/reranking/r6-scale-results/`. The frozen best-quality pipeline uses H2 at budget 100 and CE-R7 (Ettin 400M, F5/R1, Q0, 256 tokens) with final weighted RRF k=60 and CE weight 0.4. The saved validation score is 0.7662. The composed online path and comparable CPU benchmarking remain pending. [Quality lock](experiments/07_cross_encoder_reranking.md#17-quality-lock-and-held-out-handoff)

## Dense catalog encoding

The [pretrained dense protocol](experiments/03_dense_retrieval.md) defines the experiment sequence. The offline runner supports D1–D4 configurations. It loads the validated WANDS dataset through `load_dataset` and serializes the configured fields in catalog order using `build_product_text`. R1 uses single-space concatenation and skips missing fields. For feature-bearing representations, R1 uses the shared key–value serializer.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -u scripts/encode_catalog.py
```

The runner defaults to `retrieval.encoder.make_encoder` and accepts a factory override via `--encoder MODULE:FACTORY`. It calls `make_encoder(settings, device="cpu")` with the configuration's `encoder` object. The returned object implements `encode_documents(texts: Sequence[str]) -> np.ndarray`. Each call receives up to 16 serialized documents. The encoder loads the pinned checkpoint and its native tokenizer, applies the configured document prefix exactly once, and uses the specified pooling, right truncation and effective limit including special tokens. It returns one floating-point row per document in input order. DenseEncoder validates the checkpoint sequence limit, configured pooling and output shape, dtype and row norms. The runner validates and normalizes rows before writing float32 arrays. `DenseEncoder.encode_queries` applies the configured query prefix to supplied query text.

The default run processes only the five D1/D2 JSON files in filename order. Repeat `--config PATH` to select configurations and their order. The default destination is `results/dense/catalog_indexes/<config_id>/`. Each directory is published atomically after `embeddings.npy`, `product_ids.npy` and `metadata.json` are written. A valid existing index is reused before the encoder is loaded. A failed configuration is reported, later configurations are attempted, and the process exits nonzero if any failed. To regenerate a rejected cache, use another output directory or move the rejected directory before retrying.

Metadata records the raw catalog fingerprint, ordered representation fields, pinned model and tokenizer settings, prefixes, normalization, dtype, array checksums, and original encoding statistics. Cache loading checks the exact catalog ID sequence and the saved array shape, dtype and row norms. Completion, encoding performance and cache verification are recorded in [project status](project_status.md#dense-catalog-encoding).

`retrieval.dense_index.DenseIndex.load(path, identity, expected_ids)` loads saved product matrices through `retrieval.dense_persistence`. The catalog and evaluation runners share configuration loading and cache identity construction through `retrieval.dense_config`. `score(query_embedding)` validates a finite unit query vector with the index dimension and computes cosine scores by float32 matrix–vector multiplication. `search(query_embedding, k)` returns aligned product IDs and scores through `retrieval.top_k.select_top_k`. Dense search retains finite nonpositive scores and breaks ties by ascending product ID, including at the cutoff. BM25 uses the same selector with positive-only ranking. `retrieval.dense_retriever.DenseRetriever` encodes one query per call and delegates scoring and ranking to the loaded index.

## Dense validation runner

`scripts/run_dense.py --config PATH` evaluates one dense configuration. It accepts `--data-dir`, `--splits-dir`, `--indexes-dir` and `--output-dir`. Defaults match the catalog runner's frozen inputs and index root. Evaluation outputs default to `results/dense/<config_id>/`. The runner rejects an existing output directory and publishes a new result directory atomically after writing all nine artifacts. The shared WANDS loader verifies the frozen source files and split assignments. The runner selects only validation queries and their judgments for retrieval, evaluation and timing. It rejects a configuration that requests any other split.

The runner requires an existing matching catalog cache and validates it before loading the query encoder. It uses Q0 via the shared query representation helper and writes the same nine artifacts as the sparse runner, including ranked predictions with cosine scores. Every timed call rebuilds query text and performs fresh single-query inference and exact top-K. Index and model loading are timed separately from the 10 warmups and five shuffled measurement passes. `benchmark.json` records the historical encoding metadata as `catalog_encoding`, index load time as `index_load_seconds` and a null `index_build_seconds` for cache reuse. Memory figures cover the index and model tensor payload. RSS and transient allocation peaks remain separate measurements.

`scripts/run_dense_d3_d4.py` invokes the catalog and validation runners in the [temporary D3/D4 order](experiments/03_dense_retrieval.md#temporary-d3d4-execution-order). It skips result directories with all nine artifacts and a matching configuration snapshot. Existing partial or mismatched results are preserved and reported as failures. Later configurations continue after an encoding or evaluation failure. The queue exits nonzero if any configuration failed.

## R4 bi-encoder training

`scripts/prepare_r4_packs.py` verifies the frozen train manifests and produces deterministic B1 random and B2 mixed packs with matched anchors and label-specific provenance. `scripts/train_r4.py` fine-tunes the shared E5 model on CUDA using the available graded comparisons per pack, dynamic padding and gradient accumulation. It saves epoch checkpoints and update losses. GPU catalog encoding publishes the standard dense index files with the trained checkpoint hash and encoding settings. The dense evaluator checks the same identity and uses CPU query inference. [R4 protocol and results](experiments/03_dense_retrieval.md#13-r4-supervised-bi-encoder-protocol)

## Train retrieval preparation

`scripts/prepare_train_retrieval.py` uses the frozen WANDS loader and sends only train query text to the retrievers. It retrieves against the full catalog before attaching cleaned train judgments. The default pool is top 1,000 per query and retriever. BM25 retains its positive-score rule and can return fewer candidates. Dense ranking retains finite nonpositive scores. Candidate ranks are one-based full-catalog retrieval ranks.

The default inputs are BM25 F4 P5b, BM25 F6-V P5b, E5 F6 and all-MiniLM F1. The dense defaults use the strongest observed completed Strict R-cap@50 point estimate per encoder (.62224675 and .55792700). MiniLM F5 rounds to the same score and had a slightly lower unrounded point estimate (.55792480). These are preparation defaults. The experimental shortlist remains provisional. Repeat `--config PATH` to replace the defaults and select other field settings. Dense configurations require a matching existing catalog cache. Sparse indexes are built in memory when the run needs to score queries.

```bash
caffeinate -i env HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  .venv/bin/python -u scripts/prepare_train_retrieval.py --judged-scores \
  >> train_retrieval.log 2>&1
```

Artifacts default to `results/train_retrieval/<config_id>/queries/<query_id>/`. Each query directory is published atomically and contains `candidates.csv`, checksummed metadata, and optional `judged_scores.csv`. The latter exports scores for every cleaned judged train pair from the same score vector, including pairs outside the candidate pool. It carries no rank. Candidate labels are Exact, Partial, Irrelevant or Unjudged. Only Irrelevant contributes to confirmed negative counts and overlap.

Repeat the same command after an interruption. The script checks the configuration, fingerprints and query artifact checksums and resumes missing queries. It preserves conflicting artifacts and reports failures. Use a separate `--output-dir` to retain a different pool size or export setting. Per-retriever summaries include candidate and label counts, per-query confirmed irrelevant counts, query coverage, runtime and bytes. The root summary reports overlap among successfully completed retrievers requested in that invocation, using confirmed irrelevant `(query_id, product_id)` pairs. Rerunning the default command recalculates overlap across all four without rescoring completed queries.
