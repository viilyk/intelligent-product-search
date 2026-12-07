# Hybrid Retrieval Experimental Protocol

**Date:** 2026-12-05  
**Status:** Initial hybrid validation and CPU benchmarking are complete. R5 is planned after sparse refinement, dense representation work and supervised bi-encoder adaptation.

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


## 7. R5 updated hybrid retrieval

Use the improved sparse and dense retrievers after R4. Transfer Q1 and evaluate bounded Q2 for both retriever families against matched raw-query controls. Report catalog category-free and category-aware raw-query results and the query category-assisted results separately. Reevaluate source complementarity, fusion and shortlist costs before selecting candidate providers for R6. R6 measures pretrained and supervised reranking on identical pools and compares budgets including 50 and 100. [Roadmap amendment](../experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07)
