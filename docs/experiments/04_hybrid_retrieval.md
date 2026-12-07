# Hybrid Retrieval Experimental Protocol

**Date:** 2026-12-05  
**Status:** Initial hybrid validation and CPU benchmarking are complete. R5 offline refinement and the retrieval handoff are complete.

## 1. Scope

Evaluate sparse–dense complementarity and fusion under E5.1–E5.4 of the [general protocol](../experimental_protocol.md#76-hybrid-retrieval). Use the full frozen WANDS catalog and select configurations on validation. Reserve test for the locked final evaluation.

## 2. Retriever combinations

Use Q0 original query text with each retriever's existing preprocessing or checkpoint-native formatting. The sparse configurations default to `original`. Keep the saved scoring and representation settings. [Sparse protocol](01_sparse_retrieval.md) · [Category-aware protocol](02_category_aware_search.md) · [Dense protocol](03_dense_retrieval.md)

| ID | Sparse | Sparse configuration ID | Dense | Dense configuration ID |
|---|---|---|---|---|
| H1 | BM25 F6-V P5b | `s3_bm25_f6_v_p5b` | E5 F6 | `d4_e5_f6` |
| H2 | BM25 F6-V P5b | `s3_bm25_f6_v_p5b` | E5 F7 | `d4_e5_f7` |
| H3 | BM25 F7 P5b | `s3_bm25_f7_p5b` | E5 F6 | `d4_e5_f6` |
| H4 | BM25 F7 P5b | `s3_bm25_f7_p5b` | E5 F5 | `d3_e5_f5` |
| H5 | BM25 F4 P5b | `s3_bm25_f4_p5b` | MiniLM F1 | `d1_minilm_f1` |

F1 contains the product name. F4 adds product class and category hierarchy. F7 adds description to F4. F5 uses name, description and structured attributes. F6 combines F7 with structured attributes. Sparse F6-V uses attribute values only. Dense F5 and F6 use R1 with attribute keys and values. H3 and H4 investigate complementary product representations with structured attributes only in the dense branch. Both H3 branches use explicit category fields. In H4, those fields appear only in the sparse branch. These comparisons evaluate complete retriever combinations.

## 3. Fusion and experimental grid

For each query, take the first `L` candidates from each source in its original rank order. Form the union by product ID. Each product receives at most one contribution from each source.

- **Weighted RRF.** For a product at one-based source rank `r`, the source contribution before weighting is `1 / (c + r)`, where `c` is the smoothing parameter.
- **Weighted score fusion.** Normalize scores independently for each query and source using the minimum and maximum of that source's actual top-`L` list. Use `(score - min) / (max - min)`. A constant nonempty list maps every score to one.

For both methods, multiply the sparse contribution by alpha and the dense contribution by `1 - alpha`, then sum. Missing candidates and empty source lists contribute zero. Sort the union by descending fused score and ascending product ID for ties. Keep union members with a zero fused score.

| Parameter | Values |
|---|---|
| Retriever combination | H1–H5 |
| Symmetric source depth `L` | 50, 100, 200, 500 |
| Sparse weight alpha | 0.25, 0.5, 0.75 |
| RRF smoothing `c` | 10, 30, 60, 100 |

Evaluate the full joint grid of 240 weighted RRF configurations (including equal weights at alpha 0.5) and 60 weighted score fusion configurations. Select from the joint results across depths.

## 4. Saved validation rankings

Reuse the ranked predictions under `results/sparse/<config_id>/` and `results/dense/<config_id>/`. The seven saved configurations match their repository JSON files. They request validation depth 500 and share dataset fingerprints, the 42,994-product catalog count, evaluation settings, 96 validation query IDs, query-group assignments and metric eligibility. Saved prediction rows have contiguous ranks, unique products within each query, finite scores and the expected source score and ID ordering. All four dense runs return 500 candidates per query. BM25 F6-V, F7 and F4 P5b return fewer than 500 for 11, 13 and 19 queries, respectively, consistent with their saved retrieval summaries and positive-score rule.

Before running fusion, check the selected artifact snapshots and input fingerprints against the frozen validation inputs, verify prediction catalog membership, and reconstruct any empty lists from the validation query IDs. Reuse compatible saved prefixes at each depth. Regenerate only missing or incompatible validation rankings under the matching source configuration and in a new output location. The existing train retrieval exports are reserved for supervised work.

## 5. Evaluation and reporting

Use Strict R-cap@50 as the primary metric. Report strict and broad Recall and R-cap at 10, 20, 50, 100, 200 and 500. Report Full NDCG at 5, 10 and 20, Judged at the union of retrieval and ranking cutoffs, and Oracle NDCG at 5, 10 and 20 for fused prefixes of 50, 100, 200 and 500. Follow the established relevance, normalization, query eligibility and macro-averaging rules. [Evaluation metrics](../experimental_protocol.md#5-evaluation-metrics)

Use an evaluation maximum of 500 regardless of source depth. Keep up to the first 500 fused results for evaluation and retain the actual union size before truncation. For an exhausted ranking, evaluate the available prefix without padding. Preserve unjudged candidates and their positions. Apply zero gain to them for NDCG and preserve their distinction from explicitly irrelevant products.

Save configuration and source provenance, aggregate and per-query metrics, and prediction rows with query ID, product ID, rank and fused score. Record source sizes, union size, intersection size, Jaccard overlap for nonempty unions, and strict and broad relevant products retrieved by each source alone. Report the resulting complementarity on validation. Compare each hybrid with its individual retrievers using the same queries and metric settings. Include source-depth-matched comparisons to show the effect of fusion and standalone comparisons to inform global shortlisting.

For selected finalist comparisons, align queries eligible for the metric and use paired query-group bootstrap with query-level macro averages, 10,000 resamples, 95% percentile intervals and a recorded seed. Treat intervals for validation-selected comparisons as exploratory. [Statistical evaluation](../experimental_protocol.md#9-statistical-evaluation)

## 6. Computational cost and selection

Benchmark a bounded shortlist of hybrid and individual retrievers on the same CPU under the general benchmarking procedure. Time live single-query retrieval with loaded models and indexes. Initially run sparse retrieval and dense retrieval sequentially. Report total and component p50/p95 latency, including sparse query processing and search, dense query encoding and search, and fusion. Report peak process RAM and index size. Record serialized size where available and label any in-memory size estimate. Separate catalog encoding, index construction, index loading and model loading from online timing. [Computational evaluation](../experimental_protocol.md#10-computational-evaluation)

Use validation Strict R-cap@50, same-pool Oracle NDCG and measured retrieval cost for global shortlisting. Retain best-quality and efficiency-oriented candidates for end-to-end comparison, including individual retrievers where warranted. Start pretrained cross-encoder comparisons with fixed top-50 pools and corresponding no-reranking references. Consider larger pools when validation oracle quality and measured computational cost justify them. Final pipeline selection follows the general protocol's validation Full NDCG@10 and CPU efficiency rules. [Model selection](../experimental_protocol.md#8-model-selection)

Report serialized sparse index size as N/A because the sparse index currently exists only in memory. Keep sparse index persistence deferred. Do not introduce serialization solely for benchmarking.

The initial fusion runner, validation checks and CPU benchmarks are complete. [Saved results and measurements](06_retrieval_results.md) · [Project status](../project_status.md#remaining-work-and-dependencies)


## 7. R5 hybrid refinement

R5 uses original queries (Q0) exclusively. The category-free and catalog category-aware branches search the full catalog. The latter uses catalog product class in its sparse source alongside the same dense options. Q1–Q4 and query category prediction are deferred. [Backlog](../experiment_backlog.md)

Cross tuned S4 F5-V and F5-C-V (P5b, k1 = 1.5, b = 0.25) with D3 E5 F5/R1, B3 epoch 2 and B2-FP16 epoch 2. Use the saved frozen validation rankings, with the original H1–H5 grid and standalone retrievers retained as eligible candidate-provider references. S5 and R3 representation variants remain outside the R5 grid. [S4/S5 results](01_sparse_retrieval.md#13-s4-and-s5-optimization) · [R4 handoff](03_dense_retrieval.md#final-r4-comparison-and-hybrid-handoff)

| Symmetric source depth | Weighted RRF (sparse weight, smoothing) | Weighted score fusion sparse weight |
|---:|---|---|
| 100 | (.50, 30), (.50, 60) | .50 |
| 200 and 500, each | (.50, 30), (.25, 60), (.50, 60), (.75, 60) | .25, .50, .75 |

The grid contains 17 configurations per pair, 102 in total. The historical equal-weight and smoothing settings anchor the search. The medium and deep settings measure transfer of fusion weights. Use the existing fusion, normalization and tie rules. Record actual source and union sizes separately. Keep up to 500 fused results for offline evaluation and use the first 50 and 100 as candidate pools for later reranking. Unconstrained union statistics describe coverage before fusion. Oracle NDCG on a fused prefix uses that specific fixed budget and assumes ideal ordering within it.

Select by full-precision Strict R-cap@50. Break exact ties with Full NDCG@10, then top-50 Oracle NDCG@10. For each catalog branch, identify the overall leader, the best strictly shallower configuration when available, and both Oracle NDCG@10 leaders for the 50 and 100 pools. Consider distinct oracle leaders when their other retrieval metrics are competitive. Report Strict and Broad Recall and R-cap, Full NDCG, Judged coverage and oracle depth curves. Keep Unjudged distinct from Irrelevant. Evaluate historical configurations using saved quality and efficiency results without a preference for R5 configurations.

Keep the benchmark shortlist bounded and deduplicated. For finalists, report paired query-group bootstrap intervals on common eligible validation queries using 10,000 draws and seed 42. The comparisons are exploratory after validation selection. The eventual live CPU measurements use the existing parity, end-to-end latency and RSS procedures at budgets 50 and 100. Use Strict R-cap@50 and measured p95 for the retrieval frontier. Keep separate best-quality and efficiency tracks, allowing a historical configuration or a standalone retriever to advance. Freeze the selected pools and their no-reranking references for R6. [CPU benchmarking protocol](05_retrieval_benchmarking.md) · [Historical results](06_retrieval_results.md)

Run offline fusion from the repository root with `python scripts/run_hybrid.py --r5 --sparse-results-dir artifacts/r1_r2_readiness/selected_s4`. R5 writes to `results/hybrid/r5_validation`. Historical outputs remain under `results/hybrid/validation`. The held-out split remains reserved for final evaluation.

### R5 results and selection

All 102 Q0 fusion settings ran on frozen validation. Weighted score fusion led Strict R-cap@50 for every sparse–dense pair. The category-free winners used L500 and equal weights. The category-aware winners used L200 and sparse weight .75. D3 led both branches at .6642 and .6739, respectively. At equal weights, deeper prefixes generally helped and smoothing 30 versus 60 had mixed effects. Sparse weight .25 reduced Strict R-cap@50 in every matched medium/deep comparison. [Saved metrics](../../results/hybrid/r5_validation/metrics_summary.csv) · [Executed diagnostics](../../notebooks/10_r5_hybrid_refinement.ipynb)

The category-aware primary leader's paired Strict R-cap@50 difference versus historical H2 was +.0044 (95% interval −.0214 to .0388). H2 had higher Broad Recall@50 and Full NDCG@10. The category-aware D3 L200 RRF setting led top-50 oracle, the category-free D3 L500 score setting led its branch on the primary metric and top-100 oracle, and category-aware S4 BM25 gives a measured lexical efficiency control. These three and historical H2 form the frozen R6 handoff. Union statistics describe pre-fusion coverage. The handoff oracle scores use only the ordered fused or standalone prefixes at the specified budget. [Final providers and results](06_retrieval_results.md#r5-closeout-and-r6-validation-handoff)
