# Pretrained Dense Retrieval Experimental Protocol

**Date:** 2026-12-04  
**Status:** The D1–D4 validation runs are complete. The [post-D4 shortlist](#113-provisional-shortlist) remains provisional pending the representation audits.

## 1. Scope

Establish a reproducible pretrained dense retrieval baseline (E2.1–E2.4 in the [general protocol](../experimental_protocol.md#73-pretrained-dense-retrieval)). Compare model quality and computational cost, investigate product representation, and retain candidates for supervised adaptation, hybrid retrieval and reranking. Follow the pipeline-first roadmap (§7.10). Do not require exhaustive representation optimization before progressing to E3.

Use the frozen group-aware train/validation/test splits and the complete 42,994-product WANDS catalog. Select configurations on validation; reserve test for locked final evaluation. Pretrained experiments do not update encoder weights using WANDS. Sparse findings motivate hypotheses but do not determine dense settings.

## 2. Retrieval architecture

Use a shared-weight, single-vector bi-encoder with model-specific query/document formatting, tokenizer and pooling. Encode products offline and queries online. L2-normalize nonzero embeddings and store product vectors as float32. Exact cosine search is matrix–vector multiplication over the complete catalog, followed by deterministic top-K selection (descending score, ascending product ID for ties). Retain finite negative and zero scores; the sparse positive-score filter is not applicable. Reject invalid or zero-norm embeddings explicitly.

Use NumPy for the initial flat index: aligned embedding matrix and product IDs, save/load and search. No custom ANN algorithm or vector database is required. A 384-dimensional float32 matrix occupies approximately 63 MiB; 768 dimensions approximately 126 MiB, excluding model and runtime memory. FAISS exact search and ANN are optional optimizations after measurement.

Reuse data loading, relevance evaluation and benchmarking interfaces. Preserve sparse behavior when extending shared utilities. Use model-native tokenization; do not apply sparse stemming, stopword removal, compound splitting or forced lowercasing.

## 3. Pretrained models

| Model checkpoint | Role | Approx. parameters | Dimensions | Verified effective input limit |
|---|---|---:|---:|---:|
| `sentence-transformers/all-MiniLM-L6-v2` | General-purpose baseline | 22M | 384 | 256 |
| `sentence-transformers/msmarco-MiniLM-L6-cos-v5` | Compact retrieval-specific candidate | 22M | 384 | 384 |
| `BAAI/bge-small-en-v1.5` | Retrieval-oriented candidate | 33M | 384 | 512 |
| `intfloat/e5-small-v2` | Alternative retrieval-oriented candidate | 33M | 384 | 512 |

Real CPU inference verified the four revisions recorded in the [dense configurations](../../configs/dense/). Both MiniLM checkpoints use native mean pooling and no prefixes. BGE uses CLS pooling and prepends `Represent this sentence for searching relevant passages: ` to queries. BGE documents have no prefix. E5 uses mean pooling and prepends `query: ` and `passage: ` to queries and documents respectively. The effective limits include special tokens and use right truncation. The pinned MS MARCO checkpoint specifies 384 tokens. [Pinned checkpoint configuration](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L6-cos-v5/blob/1675dde8bf821301ce6828a5b65d68eafd09fd0f/sentence_bert_config.json)

`BAAI/bge-base-en-v1.5` is an optional capacity comparison; `thenlper/gte-small` is a reserve candidate. Do not add them automatically. Model comparisons are system comparisons, not causal isolation of pretraining objectives or architecture.

## 4. Product representation

Reuse F identifiers and underlying fields from the [sparse protocol](01_sparse_retrieval.md), including F7. Missing fields contribute no text; retain all products.

| ID | Fields | Role |
|---|---|---|
| F1 | Name | Minimal reference |
| F2 | Name + description | Initial model comparison |
| F3 | Name + features | Deferred diagnostic |
| F4 | Name + product class + category hierarchy | Compact category-bearing candidate |
| F5 | Name + description + features | Main category-free rich representation |
| F6 | All textual fields | Rich category-bearing candidate |
| F7 | Name + description + product class + category hierarchy | Category contribution without features |

Compare F2/F5, F2/F7, F5/F6 and F7/F6 on matched model settings. Category-free here means no explicit class or hierarchy fields; ordinary text may still mention categories. F5 is important for testing whether category metadata is better used as a separate compatibility signal. Do not assume sparse F6-V superiority transfers to dense retrieval.

### 4.1. Serialization

| ID | Format |
|---|---|
| R0 | Plain concatenation, feature values only |
| R1 | Plain concatenation, feature key–value pairs (initial default) |
| R2 | Explicit field labels and key–value pairs |
| R3 | Natural-language serialization (backlog) |

Preserve original field content, use consistent separators, and document the exact serialization and order. Reuse existing feature parsing semantics initially (split on pipes and first colon; omit empty keys/values; preserve repeated pairs). Compare R0/R1 and R1/R2 on selected feature-bearing configurations, not a factorial grid. R0 and R1 are equivalent when no feature field is present. Keep model prompts separate from product serialization.

### 4.2. Tokenization and truncation audit (D0)

Use actual checkpoint tokenizers, including special tokens and prompts. Measure token-length distributions by field and representation, fractions exceeding 128/256/512 tokens and each effective model limit, retained token fractions by field, and fractions of nonempty fields entirely removed. Report the audit method for attributing tokens to fields. Check query lengths as well. Catalog-only statistics may use the full catalog; query-derived selection evidence must use training queries only.

Start with name first and the existing ordered field definitions, using right truncation if supported by the checkpoint. Record effective input limits and field order. If truncation materially obscures field comparisons, test a targeted alternative before interpreting them: name–features–description ordering or field-aware token budgets. Reserve prompt and special-token space, redistribute unused budget from missing/short fields, and avoid splitting key–value pairs where practical. Exact budgets and order beyond the baseline remain open pending D0. Recheck actual tokenized lengths. Chunking and multi-vector representations are deferred.

### 4.3. Attribute selection

Include a small descriptive key audit: product coverage, value diversity/entropy, token cost, repeated/empty/template values, class distribution, and lexical mentions in training queries. These are candidate indicators, not proof of irrelevance. If clear boilerplate or administrative keys consume substantial context, compare a documented simple filter (REP-03) against the unfiltered representation on validation. Do not remove attributes solely because they are frequent or rare. Record removed keys, token savings and retrieval effects.

Class-aware, supervised, embedding-based, LLM-based and query-aware selection remain targeted backlog directions. Query-dependent product encoding is not part of the initial flat-index architecture; consider it for reranking or multi-vector retrieval. See [backlog](../experiment_backlog.md#1-product-representation).

## 5. Query representation and category signals

Q0 uses original query text plus required model formatting. Q1 compares category-augmented query text with its own Q0 using identical product embeddings, model and retrieval settings. Missing supplied class falls back to Q0. Report query-only and category-assisted conditions separately; WANDS query_class is a supplied prediction, not an oracle. Retain the full catalog and report judgment coverage; category-based candidate mining may bias evaluation.

Reconsider Q2 as a dense-specific weighted combination of separately encoded query and category vectors (with normalization and explicit weighting); do not mechanically reuse sparse term weighting. Q3/Q4 may provide separate soft compatibility scores, including for F5. Their definitions and train-only/OOF safeguards remain in the [category-aware protocol](02_category_aware_search.md). Q2 is a high-priority targeted candidate after a dense baseline; Q3/Q4 remain deferred pending system needs. No hard category filtering.

## 6. Execution sequence

| ID | Experiment | Scope |
|---|---|---|
| D0 | Feasibility and audits | Verify environment/checkpoints; tokenization and attribute audit; pilot encoding approximately 1,000 products spanning input lengths; estimate full-catalog cost and memory |
| D1 | Technical baseline | all-MiniLM-L6-v2, F1, Q0, float32 exact search |
| D2 | Model comparison (E2.1) | Four small checkpoints on F2, Q0; same underlying fields, checkpoint-native formatting and limits |
| D3 | Rich representation model check (E2.1/E2.3) | Two shortlisted models on F5, R1, Q0 |
| D4 | Field composition (E2.3) | Primary model on F1/F4/F6/F7; reuse existing F1/F2/F5 where applicable |
| D5 | Targeted representation optimization (E2.3) | R0/R1, R1/R2; conditional truncation and simple filtering comparisons, normally 2–5 new encodings |
| D6 | Category-aware retrieval | Q0/Q1 on selected representations; consider Q2/Q3/Q4 under their existing priorities; reuse product vectors when possible |
| D7 | Sparse–dense comparison (E2.2/E2.4) | Controlled matched-field comparisons and independently optimized comparisons; reuse saved outputs |

D0 checkpoint and CPU feasibility checks are verified. R3 completed the catalog-wide token-length and field-retention audit and the targeted attribute audit. The proposed encoding pilot and consolidated model-card and license record remain open. [Executed audit](../../notebooks/04_dense_retrieval_audit.ipynb)

The D1 F1 and four D2 F2 catalog indexes are complete and cache-validated. Validation retrieval and efficiency measurements are recorded in the [D1/D2 validation report](#10-d1d2-validation-report). Held-out evaluation remains reserved for the locked system.

After D2 retain a quality-oriented and an efficiency-oriented candidate using validation quality, latency and resource measurements. Reassess after D3. If the same model leads both criteria, retain a distinct useful alternative for the F5 check where feasible. Expand model/representation comparisons only if rankings change materially or an observed limitation warrants it. D4 uses one primary model; targeted transfer checks on the second are optional. D7 must distinguish matched underlying fields from independently optimized configurations, with equivalent query-information settings. Reuse F1 or F2 sparse references where settings match. Report overlap and complementary retrieval errors where useful for hybrid design.

### Temporary D3/D4 execution order

The five configurations below ran in this order. The three E5 field-composition runs proceeded before D3 results were reviewed. See the [D3/D4 validation report](#11-d3d4-validation-report) for the outcome.

| Priority | Configuration | Product representation |
|---:|---|---|
| 1 | `d3_e5_f5` | E5 F5 |
| 2 | `d3_minilm_f5` | all-MiniLM F5 |
| 3 | `d4_e5_f4` | E5 F4 |
| 4 | `d4_e5_f7` | E5 F7 |
| 5 | `d4_e5_f6` | E5 F6 |

All five retain the existing R1 field serialization, pinned checkpoint settings, original Q0 queries, CPU batch size 16 and frozen validation protocol. R1 retains feature keys and values in stored order for F5 and F6. Each configuration completes catalog encoding or cache reuse before validation evaluation begins. The queue retains completed results, reports failures and attempts subsequent configurations.

The paired MiniLM F1/F2 representation comparison is reported in §11.2. The subsequent R1 error analysis covers sparse–dense complementarity and candidate overlap. Section 12 records the R3 audit and handoff. Held-out evaluation remains reserved for the locked system.

Budget: D1–D4 require 10–11 unique full-catalog encodings (depending on reuse of F1); D5 adds approximately 2–5, giving 12–16 if all planned variants run. D6 query-only changes do not require new product embeddings. This is a planning estimate, not a commitment to exhaustive runs. Use measured D1/D2 encoding throughput and planned memory measurements to set the remaining budget; prioritize a working baseline and the core F2/F5 comparisons. Document any deferred or reduced runs. Optional optimizations must not block supervised adaptation and the complete pipeline.

## 7. Evaluation and selection

Inherit the general protocol: Strict R-cap@50 primary retrieval metric, Strict Recall@50 key complementary metric; broad recall/R-cap, Judged, full NDCG and oracle NDCG at established cutoffs and pool sizes. Maximum retrieval depth 500; use retrieval cutoffs 10/20/50/100/200/500 and ranking cutoffs 5/10/20. Use query macro averaging, existing eligibility rules and paired query-group bootstrap intervals (10,000 resamples). Unjudged pairs contribute zero evaluation gain but are not confirmed negatives. Validation comparisons are exploratory.

Use the general retrieval shortlisting criteria and quality–efficiency frontier; do not impose the final end-to-end NDCG tolerance on intermediate retrieval. Final best-quality and efficiency-oriented pipeline selection remains governed by §8 of the general protocol. No test-based selection.

## 8. Computational evaluation and artifacts

CPU-first on the verified Intel macOS/Python 3.11 environment; GPU is optional, not assumed. Verify neural dependencies before large runs. Measure offline encoding throughput/time, index construction and load time separately, matrix payload, serialized size, and model/index memory; measure RSS and peak memory for shortlisted configurations. Record batch size, precision, input lengths, model revision, software, hardware and thread settings. Pilot batch sizes under memory constraints. Benchmark online single-query latency including query construction, tokenization, encoding, normalization, search and top-K, excluding model/index loading and offline encoding. Do not cache query embeddings in timed runs. Use the existing warmup/pass protocol (10 warmups, 5 shuffled passes) and report p50/p95. Supplied category prediction cost is excluded and must be identified as such.

The offline encoding runner and reusable caches are implemented as described in the [architecture](../architecture.md#dense-catalog-encoding). The validation runner is `scripts/run_dense.py`, with configurations under `configs/dense/` and evaluation outputs under `results/dense/`. Preserve the existing nine-artifact result contract (config, dataset, environment, predictions, query metrics, aggregate metrics, retrieval summary, benchmark, latency). Save reusable product embeddings and aligned IDs as NumPy arrays with metadata. Cache identity includes catalog fingerprint and order, checkpoint/revision, tokenizer and prompts, pooling, fields, serialization/filtering, truncation, normalization and dtype; reject incompatible or incomplete caches. Record cache reuse separately from actual encoding cost. Query embeddings may be reused for untimed evaluation only when their full configuration matches. Keep large generated arrays outside version control.

The encoder, catalog runner, cache validation and exact scoring and ranking have unit and smoke-test coverage. Synthetic runner tests exercise the shared evaluator, the nine-artifact contract and validated cache reuse before the full D1/D2 validation comparison. Online latency is recorded in §10.3. Model and index RSS and peak memory remain pending.

## 9. Handoff and deferred work

E3 supervised adaptation receives the selected pretrained references and frozen evaluation setup. Investigate relevance-aware contrastive/pairwise training, graded relevance and hard negatives drawn from explicitly judged irrelevant products; unjudged products are not automatically negatives. The 289 training queries limit independent supervision. Learning curves and cross-domain transfer follow the general protocol; training loss, sampling, parameter freezing and compute strategy require a separate supervised protocol. No improvement is assumed in advance.

Defer ANN, quantization, advanced attribute selection, natural-language serialization, chunking/multi-vector retrieval and larger models unless a measured limitation justifies them. See the backlog. All choices remain provisional until feasibility and validation evidence are available.

## 10. D1/D2 validation report

D1 evaluated all-MiniLM on F1 (name). D2 evaluated all four pinned checkpoints on F2 (name and description). F1 BM25 is `s1_bm25_baseline`; F2 BM25 is `s2_bm25_f2`. Each matched comparison uses the same underlying fields, Q0 query information, frozen catalog and validation queries. Each system uses its own tokenization and scoring. [Dense artifacts](../../results/dense/) · [F1 BM25 artifacts](../../results/sparse/s1_bm25_baseline/) · [F2 BM25 artifacts](../../results/sparse/s2_bm25_f2/)

All seven runs had the nine required artifacts and matching dataset fingerprints, validation query groups, evaluation parameters and eligible query sets. Each had 4,416 per-query metric rows, 46 aggregate rows and 480 latency measurements. Reaggregation and percentile checks reproduced the saved summaries. Prediction ranks, ordering and candidate counts were consistent with the saved summaries. Every dense run reused its catalog cache and returned 500 candidates per query. BM25 returned fewer than 500 candidates on 28 F1 queries and 14 F2 queries, including one empty F1 result.

### 10.1. Retrieval effectiveness

Scores are query-macro averages. Strict metrics use 76 eligible queries; Broad Recall, Judged and Oracle NDCG use all 96 validation queries. Judged measures judgment coverage. Oracle NDCG describes the ranking ceiling within each pool under the available judgments.

#### Strict Recall

| Configuration | @10 | @20 | @50 | @100 | @200 | @500 |
| --- | --- | --- | --- | --- | --- | --- |
| D1 MiniLM | 0.2427 | 0.3258 | 0.4700 | 0.5752 | 0.6849 | 0.8043 |
| D2 MiniLM | 0.2666 | 0.3445 | 0.4636 | 0.5629 | 0.6822 | 0.7859 |
| D2 MS MARCO | 0.2380 | 0.3009 | 0.4197 | 0.5335 | 0.6207 | 0.7161 |
| D2 BGE | 0.2657 | 0.3389 | 0.4880 | 0.5907 | 0.6882 | 0.8020 |
| D2 E5 | 0.2730 | 0.3528 | 0.4834 | 0.6131 | 0.7319 | 0.8243 |
| F1 BM25 | 0.2434 | 0.3092 | 0.4321 | 0.5199 | 0.6163 | 0.7363 |
| F2 BM25 | 0.2455 | 0.3286 | 0.4674 | 0.5756 | 0.6850 | 0.7912 |

#### Strict R-cap

| Configuration | @10 | @20 | @50 | @100 | @200 | @500 |
| --- | --- | --- | --- | --- | --- | --- |
| D1 MiniLM | 0.5106 | 0.5223 | 0.5579 | 0.6017 | 0.6874 | 0.8043 |
| D2 MiniLM | 0.5510 | 0.5572 | 0.5545 | 0.5885 | 0.6852 | 0.7859 |
| D2 MS MARCO | 0.5079 | 0.5016 | 0.5034 | 0.5562 | 0.6228 | 0.7161 |
| D2 BGE | 0.5735 | 0.5720 | 0.5859 | 0.6165 | 0.6910 | 0.8020 |
| D2 E5 | 0.5874 | 0.5755 | 0.5796 | 0.6398 | 0.7348 | 0.8243 |
| F1 BM25 | 0.4624 | 0.4740 | 0.5076 | 0.5476 | 0.6195 | 0.7363 |
| F2 BM25 | 0.5165 | 0.5293 | 0.5544 | 0.6041 | 0.6886 | 0.7912 |

#### Broad Recall

| Configuration | @10 | @20 | @50 | @100 | @200 | @500 |
| --- | --- | --- | --- | --- | --- | --- |
| D1 MiniLM | 0.0660 | 0.1261 | 0.2588 | 0.3832 | 0.5194 | 0.6874 |
| D2 MiniLM | 0.0657 | 0.1206 | 0.2432 | 0.3608 | 0.5007 | 0.6628 |
| D2 MS MARCO | 0.0572 | 0.1045 | 0.2030 | 0.3011 | 0.4031 | 0.5404 |
| D2 BGE | 0.0692 | 0.1283 | 0.2541 | 0.3745 | 0.5033 | 0.6821 |
| D2 E5 | 0.0660 | 0.1236 | 0.2514 | 0.3743 | 0.5101 | 0.6769 |
| F1 BM25 | 0.0604 | 0.1132 | 0.2364 | 0.3646 | 0.4951 | 0.6623 |
| F2 BM25 | 0.0620 | 0.1173 | 0.2347 | 0.3495 | 0.4732 | 0.6402 |

#### Judged

| Configuration | @10 | @20 | @50 | @100 | @200 | @500 |
| --- | --- | --- | --- | --- | --- | --- |
| D1 MiniLM | 0.8583 | 0.8375 | 0.7742 | 0.6784 | 0.5539 | 0.3792 |
| D2 MiniLM | 0.8250 | 0.7948 | 0.7246 | 0.6259 | 0.5065 | 0.3435 |
| D2 MS MARCO | 0.7729 | 0.7359 | 0.6462 | 0.5525 | 0.4327 | 0.2863 |
| D2 BGE | 0.8375 | 0.8099 | 0.7423 | 0.6455 | 0.5207 | 0.3572 |
| D2 E5 | 0.8250 | 0.8021 | 0.7442 | 0.6510 | 0.5279 | 0.3618 |
| F1 BM25 | 0.8417 | 0.8250 | 0.7873 | 0.7152 | 0.6032 | 0.4120 |
| F2 BM25 | 0.7927 | 0.7625 | 0.7108 | 0.6322 | 0.5286 | 0.3735 |

#### Oracle NDCG@10 by pool size

| Configuration | 50 | 100 | 200 | 500 |
| --- | --- | --- | --- | --- |
| D1 MiniLM | 0.8774 | 0.9006 | 0.9227 | 0.9433 |
| D2 MiniLM | 0.8740 | 0.8988 | 0.9385 | 0.9580 |
| D2 MS MARCO | 0.8416 | 0.8890 | 0.9182 | 0.9434 |
| D2 BGE | 0.8916 | 0.9141 | 0.9327 | 0.9595 |
| D2 E5 | 0.8974 | 0.9227 | 0.9460 | 0.9574 |
| F1 BM25 | 0.8158 | 0.8537 | 0.8918 | 0.9226 |
| F2 BM25 | 0.8760 | 0.9137 | 0.9417 | 0.9586 |

### 10.2. Paired Strict R-cap@50 comparisons

Differences are comparison minus reference, computed before rounding. Each pair uses the same 76 eligible queries in 75 groups. The intervals use 10,000 paired query-group resamples, query-level macro averaging, the 2.5th and 97.5th percentiles and seed 42. Comparisons are exploratory and intervals are unadjusted for multiplicity. Intervals spanning zero leave the difference unresolved. [Bootstrap protocol](../experimental_protocol.md#92-bootstrap-confidence-intervals)

| Reference | Comparison | Reference mean | Comparison mean | Difference | 95% CI |
| --- | --- | --- | --- | --- | --- |
| F1 BM25 | D1 MiniLM | 0.5076 | 0.5579 | +0.0503 | [0.0034, 0.1002] |
| F2 BM25 | D2 MiniLM | 0.5544 | 0.5545 | +0.0001 | [-0.0481, 0.0505] |
| F2 BM25 | D2 MS MARCO | 0.5544 | 0.5034 | -0.0510 | [-0.1007, -0.0003] |
| F2 BM25 | D2 BGE | 0.5544 | 0.5859 | +0.0314 | [-0.0291, 0.0906] |
| F2 BM25 | D2 E5 | 0.5544 | 0.5796 | +0.0251 | [-0.0306, 0.0785] |
| D2 MiniLM | D2 MS MARCO | 0.5545 | 0.5034 | -0.0511 | [-0.0847, -0.0191] |
| D2 MiniLM | D2 BGE | 0.5545 | 0.5859 | +0.0314 | [-0.0089, 0.0652] |
| D2 MiniLM | D2 E5 | 0.5545 | 0.5796 | +0.0250 | [-0.0159, 0.0600] |
| D2 MS MARCO | D2 BGE | 0.5034 | 0.5859 | +0.0825 | [0.0373, 0.1245] |
| D2 MS MARCO | D2 E5 | 0.5034 | 0.5796 | +0.0761 | [0.0324, 0.1142] |
| D2 BGE | D2 E5 | 0.5859 | 0.5796 | -0.0063 | [-0.0275, 0.0132] |

D1 MiniLM had higher Strict R-cap@50 and Oracle NDCG@10 at every reported pool size than F1 BM25. On F2, MiniLM was close to BM25 on the primary metric. BGE and E5 had positive point differences with intervals spanning zero. MS MARCO had a negative point difference and an upper interval bound close to zero. At pool 500, F2 BM25 and the D2 MiniLM, BGE and E5 oracles were within .002 of each other.

### 10.3. Efficiency

Online latency covers single-query top-500 retrieval on the same recorded Intel CPU with 10 warmups and five shuffled passes over 96 queries. Offline dense encoding covers inference and normalization for 42,994 products at CPU batch size 16. The evaluation runs loaded validated caches. Historical BM25 build time covers sparse catalog indexing and is recorded separately from encoding.

| Configuration | p50 (ms) | p95 (ms) | Encoding (s) | Products/s | Cache load (s) | BM25 build (s) |
| --- | --- | --- | --- | --- | --- | --- |
| D1 MiniLM | 13.707 | 16.953 | 192.01 | 223.91 | 0.276 | — |
| D2 MiniLM | 13.588 | 15.152 | 1,746.33 | 24.62 | 0.244 | — |
| D2 MS MARCO | 14.032 | 19.019 | 1,928.17 | 22.30 | 0.246 | — |
| D2 BGE | 24.493 | 27.154 | 3,939.66 | 10.91 | 0.251 | — |
| D2 E5 | 22.262 | 25.096 | 3,935.45 | 10.92 | 0.239 | — |
| F1 BM25 | 0.257 | 0.642 | — | — | — | 0.958 |
| F2 BM25 | 0.549 | 2.152 | — | — | — | 9.807 |

Each dense index occupies 63.31 MiB on disk including IDs and metadata. The latency values are descriptive single-run measurements. RSS and peak memory remain open.

### 10.4. Preliminary D3 shortlist

- **E5-small-v2 for the quality-oriented F5 check.** E5 had the highest D2 Strict Recall at 100, 200 and 500 and the highest Oracle NDCG@10 at pools 50, 100 and 200. Its observed p95 was 25.096 ms compared with BGE's 27.154 ms. BGE had the higher Strict R-cap@50 point estimate (.5859 versus .5796). The E5-minus-BGE interval was [−.0275, .0132], leaving their primary-metric ordering unresolved.
- **all-MiniLM-L6-v2 for the efficiency-oriented F5 check.** On matched F2 inputs it had the lowest observed dense p50 and p95 (13.588 and 15.152 ms) and the fastest catalog encoding (24.62 products/s versus 10.92 for E5). Its Strict R-cap@50 was .5545 versus .5544 for F2 BM25. The E5-minus-MiniLM primary difference was +.0250 with CI [−.0159, .0600].

This was the shortlist entering D3. The matched F5/R1/Q0 results and updated provisional roles are reported in §11.

## 11. D3/D4 validation report

The five queued configurations completed catalog encoding and validation with unchanged R1 serialization, Q0, pinned checkpoints and CPU batch size 16. Each run has nine evaluation artifacts, 48,000 ranked predictions, 4,416 per-query metric rows, 46 aggregates and 480 latency measurements. Reaggregation, latency percentiles, prediction order and catalog membership were checked against the saved rows. Evaluation settings, dataset fingerprints, query groups and eligibility matched across the comparisons. All ten D1–D4 caches passed checksum, exact ID order, shape, dtype and unit-norm checks. The D3/D4 queue log records five successful saves and evaluations, two tokenizer deprecation warnings and zero failures. [Validation artifacts](../../results/dense/) · [D3/D4 queue log](../../dense_d3_d4.log)

### 11.1. Effectiveness and efficiency

Metrics are validation query-macro averages. Strict metrics use 76 eligible queries. Broad Recall, Judged and NDCG use all 96 validation queries. Oracle NDCG@10 columns use candidate pools of 50, 100, 200 and 500. Latency is single-query CPU top-500 retrieval with ten warmups and five shuffled passes. Encoding time covers inference and normalization for 42,994 products. The validation runs reused the saved indexes. D1/D2 measurements are in §10.

| Configuration | Strict R-cap@50 | Strict Recall@50 | Broad Recall@50 | Judged@50 | Full NDCG@10 | Oracle 50 | Oracle 100 | Oracle 200 | Oracle 500 | p50 / p95 (ms) | Encoding (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d3_e5_f5` | .6153 | .5138 | .2565 | .7360 | .7195 | .9065 | .9229 | .9427 | .9590 | 21.890 / 24.865 | 14,709.55 |
| `d3_minilm_f5` | .5579 | .4696 | .2385 | .6875 | .6487 | .8752 | .9100 | .9301 | .9521 | 12.921 / 14.696 | 2,511.07 |
| `d4_e5_f4` | .5914 | .4920 | .2539 | .7317 | .6611 | .8673 | .9061 | .9306 | .9451 | 22.031 / 25.278 | 666.04 |
| `d4_e5_f7` | .6164 | .5131 | .2610 | .7408 | .7055 | .9067 | .9259 | .9376 | .9587 | 22.920 / 30.060 | 4,239.55 |
| `d4_e5_f6` | .6222 | .5197 | .2572 | .7348 | .7133 | .9070 | .9240 | .9431 | .9590 | 25.882 / 31.121 | 17,010.30 |

### 11.2. Paired Strict R-cap@50 comparisons

Differences are comparison minus reference, computed before rounding. All pairs share the same 76 eligible queries in 75 groups. The 95% percentile intervals use 10,000 paired query-group resamples, query-level macro averaging and seed 42. The comparisons are exploratory, with unadjusted intervals. An interval spanning zero leaves the direction of the difference unresolved. [Bootstrap protocol](../experimental_protocol.md#92-bootstrap-confidence-intervals)

| Comparison − reference | Difference | 95% paired CI |
|---|---:|---:|
| MiniLM F2 − MiniLM F1 | −.0034 | [−.0310, .0234] |
| MiniLM F5 − MiniLM F2 | +.0034 | [−.0270, .0322] |
| E5 F5 − E5 F2 | +.0358 | [.0066, .0735] |
| E5 F7 − E5 F2 | +.0369 | [.0091, .0731] |
| E5 F6 − E5 F5 | +.0069 | [−.0026, .0187] |
| E5 F6 − E5 F7 | +.0058 | [−.0172, .0287] |
| E5 F5 − MiniLM F5 | +.0574 | [.0282, .0869] |

The next table adds the D3/D4 field-matched BM25 comparisons to those in §10.2. The main references use Q0 and P0 with keys and values for feature-bearing variants. The P5b rows show sensitivity to the existing sparse preprocessing variants. F6-V P5b uses the same fields with feature values only. All differences are dense minus BM25.

| Dense configuration | BM25 reference | BM25 Strict R-cap@50 | Difference | 95% paired CI |
|---|---|---:|---:|---:|
| E5 F5 | `s2_bm25_f5_kv` | .5601 | +.0553 | [−.0014, .1138] |
| MiniLM F5 | `s2_bm25_f5_kv` | .5601 | −.0021 | [−.0565, .0564] |
| E5 F4 | `s2_bm25_f4` | .5264 | +.0650 | [.0115, .1233] |
| E5 F7 | `s2_bm25_f7` | .5721 | +.0443 | [−.0019, .0932] |
| E5 F6 | `s2_bm25_f6_kv` | .5867 | +.0355 | [−.0186, .0901] |
| E5 F4 | `s3_bm25_f4_p5b` | .5656 | +.0257 | [−.0199, .0726] |
| E5 F7 | `s3_bm25_f7_p5b` | .6277 | −.0113 | [−.0500, .0272] |
| E5 F6 | `s3_bm25_f6_v_p5b` | .6430 | −.0207 | [−.0627, .0195] |

E5 F5 and F7 had positive paired differences against E5 F2, and E5 F5 had a positive paired difference against MiniLM F5. The incremental F6 differences and both MiniLM field changes remain unresolved. E5 F4's interval was above zero against P0 BM25 and spanned zero against P5b. Every P5b comparison spanned zero.

### 11.3. Provisional shortlist

| Candidate | Provisional role | Rationale |
|---|---|---|
| E5 F7 | Balanced candidate | Strict R-cap@50 of .6164 with approximately one quarter of F6's encoding time. The incremental F6 difference remains unresolved. |
| E5 F5 | Category-independent alternative | Uses no explicit product class or category hierarchy. It has the highest observed dense Full NDCG@10 (.7195) and a positive paired Strict R-cap@50 difference against E5 F2. |
| E5 F6 | Retrieval-quality reference | Highest observed dense Strict R-cap@50 (.6222) and Strict Recall@50 (.5197), with the highest encoding time and p95. |
| all-MiniLM F1 | Efficiency baseline | Lowest observed dense encoding time (192.01 s) and a compact representation. Both MiniLM field-change intervals span zero. MiniLM F5 has the lowest observed dense p95. |
| BGE F2 | Reserve | Strongest D2 primary point estimate (.5859). Its D2 paired difference against E5 F2 remains unresolved. |

Discontinue further MS MARCO experiments and retain its D2 artifacts as a historical comparison. Its F2 Strict R-cap@50 was .5034, with a negative paired difference against F2 BM25 and against each of the other D2 models.

The R1 error analysis and R3 tokenizer audit are complete. Section 12 records the representation retained for R4. Final pipeline selection and held-out evaluation remain pending.


## 12. R3 representation refinement

Complete D0 on actual model tokenizers before choosing new encoding runs. Measure effective lengths, truncation and retained tokens by field, including prompts and special tokens. Use the results to prioritize bounded serialization and field-order contrasts. Keep a strong category-free dense representation. Attribute filtering, deduplication, grouping and field-aware budgets depend on audit evidence and measured token cost. Reuse matching encodings and set a catalog encoding budget before execution.

Compare concatenated text with field-wise embeddings at fixed weights. For unit query vector `q` and unit field vectors `v_f`, the weighted sum of cosine similarities equals the inner product of `q` with the precomputed sum `Σ w_f v_f`. Cosine search on the normalized aggregate instead divides that score by the product-specific norm of the sum and can change rankings. Specify missing fields, weight renormalization and zero aggregate handling before comparing. Both formulations can store one aggregate vector per product for a fixed weight setting. Evaluate cost and quality on the same catalog and queries. R4 then uses a matched pretrained reference for supervised adaptation. [Roadmap amendment](../experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07)


### R3 closeout and R4 representation

R3 is complete with the tokenizer audit and compression check. The time budget defers additional pretrained catalog encoding. R4 retains the existing category-free E5-small-v2 F5/R1 representation, with name, description and structured key–value pairs in the saved order, Q0, and a 512-token right-truncation limit. Use the same pinned checkpoint as the adaptation starting point and the saved `d3_e5_f5` run as the matched pretrained reference so the comparison isolates adaptation. [Executed audit](../../notebooks/04_dense_retrieval_audit.ipynb) · [Saved baseline](../../results/dense/d3_e5_f5/)

The tokenizer-only check sampled 192 products across four attribute-count strata. R1 truncated 70 products at 512 tokens. Values-only cut feature tokens by 74.30% and truncated one product, while dropping context for dimensions and boolean values. Compact keys and values saved 5.06% and truncated 66 products. The compact rules preserved component distinctions and retained original keys for three alias collisions. Selective key retention saved 0.09% with 70 products truncated and could remove useful context such as the pattern label. These sample results measure tokenization only.

Defer values-only, compact keys and values, selective key retention, field reordering, field-aware token budgets, and field-wise dense retrieval. The earlier options in this section remain proposals for a future representation comparison.

## 13. R4 supervised bi-encoder protocol

Start both runs from the pinned E5-small-v2 checkpoint in `configs/dense/d3_e5_f5.json`. Use a shared-weight encoder with full fine-tuning, F5/R1 name, description and keys-and-values in the saved order, Q0 raw queries, the existing E5 prompts, and 512-token right truncation. Retain the saved pretrained F5/R1 run as the matched reference for subsequent full-catalog evaluation.

Score normalized query and product embeddings by cosine similarity. In each pack, average `softplus((s_lower - s_higher) / 0.05)` over all present Exact > Partial, Exact > Irrelevant and Partial > Irrelevant comparisons with equal coefficients. Average pack losses within the batch. Use judged products only. Unjudged products and automatic in-batch negatives are excluded. Partial is the higher grade when paired with Irrelevant and the lower grade when paired with Exact.

| Setting | Run specification |
|---|---|
| B1 | Uniform random draws from judged products within each grade. |
| B2 | Target 50% hard slots independently for each available lower grade. The other slots use same-label random sampling. For odd pack counts, assign the extra hard slot in epoch 1 and the extra random slot in epoch 2. |
| Matched schedule | Two epochs with up to 16 packs per eligible query per epoch, capped by the number of distinct label packs. Use one product per available grade. Skip single-label queries. Match the highest observed grade draw in every B1/B2 slot, including every Exact draw. |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01, linear decay, 10% warmup and gradient clipping at norm 1.0. |
| Execution | Effective batch size 16 packs and seed 42. Set device microbatch size, corresponding gradient accumulation, and precision after the GPU smoke test. |

For a requested hard draw, use the same label from the E5 F5 and BM25 F4 top-200 union first, then the additional saved BM25 F6-V, E5 F6 and MiniLM F1 top-200 pools, then expand the source union to 500 and 1,000. Use a same-label judged random fallback when the available hard options cannot supply a fresh draw. Deduplicate across retrievers and retain the rank of the product in every contributing source. Prefer fresh lower-grade products within each epoch and schedule hard slots first when they would otherwise compete with random slots for those products. Cycle a shared shuffled anchor ordering across epochs when its grade is scarce. Prefer packs unseen across epochs and allow cross-epoch repetition if the fixed anchor and available products require it.

Generate packs with `python scripts/prepare_r4_packs.py`. The output under `results/train_retrieval/r4_packs/` contains B1 and B2 JSONL files and a manifest with the frozen input hashes, source artifact hashes, sampling provenance, realized hard counts, and training settings. The generator verifies label correctness, frozen split membership, matching budgets and anchors, uniqueness within each query and epoch, and deterministic generation. The completed B2 run below uses these packs. [Train-only diagnostic](../../results/train_retrieval/d3_e5_f5/diagnostic_summary.txt)

### Completed B2 BF16 run

The Kaggle notebook completed both epochs of mixed sampling on a Tesla T4. It used the pinned category-free E5-small-v2 F5/R1/Q0 setup, 512-token right truncation, full shared-weight fine-tuning, the graded loss above, an AdamW learning rate of 2e-5, and a microbatch of 2 with an effective batch of 16 packs. B2 used 8,708 train-only packs with matched anchors and budgets against the prepared B1 control. Realized hard shares were 49.96% of the Partial lower-grade draws and 47.73% of Irrelevant draws. B1 was still conditional at this stage. [Kaggle run](../../notebooks/08_r4_bf16_kaggle_history.ipynb) · [Run settings and epoch losses](../../results/r4/r4_b2/)

Training took approximately **25 minutes**, manually observed. This excludes catalog encoding. Both epochs logged 273 updates and 4,354 packs. The mean logged update loss fell from **0.3200** to **0.1975**, with fluctuations within both epochs. All logged losses and gradient norms were finite and no overflow retries were recorded. No numerical instability was observed in the training logs.

The epoch-2 B2 checkpoint degraded retrieval coverage and early ranking on frozen validation relative to the matched pretrained F5/R1 reference. Both returned 500 candidates on each of 96 queries. Strict metrics use 76 eligible queries. [Saved B2 validation artifacts](../../results/dense/r4_b2/) · [Saved pretrained baseline](../../results/dense/d3_e5_f5/)

| Validation metric | Pretrained E5 F5/R1 | B2 BF16, epoch 2 | B2 − pretrained |
|---|---:|---:|---:|
| Strict R-cap@50 | 0.6153 | 0.5939 | −0.0215 |
| Strict Recall@50 | 0.5138 | 0.5018 | −0.0120 |
| Broad R-cap@50 | 0.7225 | 0.6968 | −0.0257 |
| Broad Recall@50 | 0.2565 | 0.2502 | −0.0063 |
| Judged@50 | 0.7360 | 0.6969 | −0.0392 |
| Full NDCG@10 | 0.7195 | 0.6600 | −0.0595 |
| Oracle NDCG@10, pool 50 | 0.9065 | 0.8765 | −0.0300 |
| Oracle NDCG@10, pool 500 | 0.9590 | 0.9490 | −0.0100 |

The completed catalog encoding took **822.93 seconds** (13 min 43 s) at **52.25 products/s** for 42,994 products with batch size 16. The GPU used BF16 computation and stored normalized float32 vectors. The Kaggle notebook preserves an interrupted encoding attempt and the successful retry. The CPU evaluator reused the completed index and timed fresh single-query encoding plus exact top-500 retrieval over 10 warmups and five measured passes. B2 p50/p95 were **22.85 / 28.17 ms**, compared with **21.89 / 24.87 ms** for the pretrained reference. The B2 index arrays occupy **63.31 MiB** and the index-plus-model estimate is **190.57 MiB**. These memory figures describe stored objects and model tensors. [B2 benchmark](../../results/dense/r4_b2/benchmark.json) · [Pretrained benchmark](../../results/dense/d3_e5_f5/benchmark.json)

### Precision and embedding consistency

The original automatic selector accepted `torch.cuda.is_bf16_supported()` on Tesla T4 because the check includes emulation by default. The current runner requests native support using `including_emulation=False`. The saved run retains its BF16 settings and outputs. [PyTorch CUDA API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html)

The diagnostics notebook verified index dimensions, product ID alignment, finite values and unit norms. It re-encoded 100 randomly sampled products (seed 42) with the same final checkpoint and F5/R1 input in CPU FP32 and compared them with the stored GPU BF16-computed vectors. Cosine similarity was **0.999572 mean**, **0.999205 p5**, and **0.998633 minimum**. Mean L2 distance was **0.028607**. The check measures agreement of sampled product vectors across different hardware, precision and software, including Sentence Transformers 3.1.1 on CPU and 4.1.0 on GPU. It leaves the isolated effect of precision, ranking equivalence, and the effect of BF16 on training unresolved. [Executed diagnostics](../../notebooks/09_r4_diagnostics.ipynb)

### Completed FP16 follow-ups

B2-FP16 repeated B2 with FP16 at 2e-5. B3 used FP16 at 5e-6. Both used the same saved B2 packs, identical per-epoch shuffle hashes, baseline, optimizer schedule, Tesla T4 environment, and FP16 catalog settings. The epoch-2 comparisons use the same frozen 96 validation queries, with 76 eligible for strict metrics. [B2-FP16 results](../../results/dense/r4_b2_fp16_e2/) · [B3 results](../../results/dense/r4_b3_e2/)

| Validation metric | D3 pretrained | B2 BF16 | B2-FP16 | B3 |
|---|---:|---:|---:|---:|
| Strict R-cap@50 | .61534 | .59386 | .58600 | .60496 |
| Strict Recall@50 | .51378 | .50177 | .49463 | .50790 |
| Strict Recall@500 | .81718 | .80505 | .80657 | .81927 |
| Broad Recall@50 | .25647 | .25016 | .24493 | .26044 |
| Broad Recall@500 | .67337 | .66745 | .66489 | .68099 |
| Judged@50 | .73604 | .69688 | .68521 | .72812 |
| Full NDCG@10 | .71952 | .66003 | .65675 | .69013 |
| Oracle NDCG@10, pool 50 | .90645 | .87651 | .86499 | .89308 |
| Oracle NDCG@10, pool 500 | .95901 | .94902 | .95164 | .95589 |

Reducing the FP16 learning rate improved Strict R-cap@50 by **.01896** and Full NDCG@10 by **.03338** despite higher training loss. B3 had the best broad coverage of the four runs at the reported retrieval depths and slightly exceeded D3 on Strict Recall@500. D3 retained the strongest strict top-50 retrieval and early ranking. These are descriptive validation results from one run per setting. The BF16 versus FP16 comparison changes both training and catalog-inference precision, so the isolated effect of training precision remains unresolved.

| FP16 run | Mean update loss, E1 / E2 | Pre-clipping gradient p95, E1 / E2 | Training loop, s | Peak GPU allocated / reserved, GiB |
|---|---:|---:|---:|---:|
| B2-FP16 | .31968 / .19795 | 9.09 / 8.49 | 404.28 | 1.275 / 1.459 |
| B3 | .40849 / .29807 | 6.66 / 7.26 | 406.07 | 1.275 / 1.459 |

Each epoch logged 273 updates and 4,354 packs. The traces show finite losses and gradient norms, zero overflow retries, and a constant loss scale of 1,024. Updates are contiguous and the logs have no separate skipped-update counter. Both schedules warmed up for 55 updates and decayed linearly after reaching their respective peak learning rates. The measured training loop excludes checkpoint writes. [B2-FP16 logs](../../results/r4/r4_b2_fp16/) · [B3 logs](../../results/r4/r4_b3/)

| FP16 run | GPU catalog encoding, s | Products/s | CPU top-500 p50 / p95, ms |
|---|---:|---:|---:|
| B2-FP16 | 194.98 | 220.50 | 22.07 / 24.85 |
| B3 | 195.27 | 220.18 | 22.12 / 24.60 |

Measured T4 encoding took roughly **one quarter of the BF16 run's 822.93 seconds**, a **4.2× speedup** at catalog batch size 16. The GPU runs stored the same normalized float32 index format. The index arrays occupy 63.31 MiB and the index-plus-model object estimate is 190.57 MiB per run. These figures describe artifacts and model tensors. The CPU timing protocol and recorded environment match the earlier runs.

### Final R4 comparison and hybrid handoff

R4 is complete on frozen validation. B1 Random used the original judged-only B1 packs, with matched query, epoch, slot, grade sets and highest-grade anchors against B2-FP16, including every Exact draw. The runs used the same FP16 Tesla T4 environment, learning rate of 2e-5, two epochs, microbatch 2, effective batch 16 and catalog batch 16. The saved epoch-order hashes match. Both B1 epochs were checkpointed and only epoch 2 was encoded. [B1 training artifacts](../../results/r4/r4_b1_random/) · [B1 validation artifacts](../../results/dense/r4_b1_random_e2/)

| Standalone validation metric | D3 | B1 Random | B2 BF16 | B2-FP16 | B3 |
|---|---:|---:|---:|---:|---:|
| Strict R-cap@50 | .6153 | .5953 | .5939 | .5860 | .6050 |
| Strict Recall@50 | .5138 | .5023 | .5018 | .4946 | .5079 |
| Broad Recall@50 | .2565 | .2470 | .2502 | .2449 | .2604 |
| Full NDCG@10 | .7195 | .6693 | .6600 | .6568 | .6901 |
| Oracle NDCG@10, pool 50 | .9065 | .8882 | .8765 | .8650 | .8931 |

The executed diagnostics reproduce the metrics and eligibility for all five dense and both selected S4 sparse rankings on 96 validation queries in 95 frozen groups. Strict metrics use 76 eligible queries. The table below reports the first run minus the second, with paired 95% percentile intervals from 10,000 query-group bootstrap replicates. The notebook contains the full set of paired comparisons, win/tie/loss counts, query examples and depth curves. [Executed diagnostics](../../notebooks/09_r4_diagnostics.ipynb)

| Contrast | Strict R-cap@50 | Strict Recall@50 | Broad Recall@50 | Full NDCG@10 |
|---|---|---|---|---|
| B2-FP16 − B1 | −.0093 [−.0251, .0053] | −.0077 [−.0215, .0045] | −.0020 [−.0094, .0047] | −.0125 [−.0394, .0126] |
| B2-FP16 − B2 | −.0079 [−.0196, .0041] | −.0071 [−.0178, .0034] | −.0052 [−.0121, −.0001] | −.0033 [−.0160, .0100] |
| B3 − B2-FP16 | +.0190 [−.0005, .0391] | +.0133 [−.0013, .0287] | +.0155 [.0076, .0255] | +.0334 [.0094, .0590] |

The sampling contrast leaves the direction of the effect uncertain. The precision contrast changes both training and catalog encoding precision, and historical BF16 provenance is less detailed. The lower FP16 learning rate improved Broad Recall@50 and Full NDCG@10, with uncertainty about the Strict gains. B3 leads adapted runs on Strict R-cap@50 and Full NDCG@10 and leads all runs on Broad Recall@50. All four adapted runs have lower Full NDCG@10 point estimates than D3. The intervals for B1, B2 and B2-FP16 are entirely below zero, while B3 is down .0294 with an upper interval bound near zero. The pointwise intervals describe validation-query uncertainty for the saved runs. They omit multiplicity correction and training-seed variability.

B1 logged 273 updates and 4,354 packs per epoch. Mean update loss fell from .2931 to .1762 and p95 gradient norm from 8.18 to 7.73. The trace shows finite losses and norms, zero overflow retries and contiguous updates. The logs have no separate skipped-update counter. Like B2-FP16, B1 used 55 warmup updates before linear decay. The training loop took 409.1 seconds with peak allocated and reserved GPU memory of 1.275 and 1.459 GiB. Catalog encoding took 199.39 seconds (215.63 products/s), and CPU retrieval p50/p95 were 22.80/29.55 ms. The five runs share a 63.31 MiB index payload and 127.27 MiB model tensor footprint. These sizes describe stored arrays and model tensors. Runtime comparisons use the recorded environments. Historical B2 training took approximately 25 minutes by manual observation, and the measured B2-FP16 encoding throughput was 4.22 times the historical B2 throughput. [Timing and loss diagnostics](../../notebooks/09_r4_diagnostics.ipynb)

**Candidate complementarity.** The notebook compares candidate and judged relevance overlap, unique Exact and Partial products, union recall and Oracle NDCG@10 for both S4 retrievers at depths 50, 100 and 500. At depth 500 **per retriever**, category-aware S4 + B3 reached .9173 Strict Recall and .9809 Oracle NDCG@10, versus .9103 and .9791 with D3. Their mean union sizes were approximately 776 and 778. With category-free S4, the corresponding Strict Recall and oracle values were .9093/.9800 for B3 and .8992/.9783 for D3. B2-FP16 supplied 137 Exact and 1,815 Partial judged query–product pairs outside both the category-aware S4 and D3 prefixes, and 165 Exact and 1,897 Partial outside both the category-free S4 and D3 prefixes. These counts describe known judgments, with Unjudged distinct from Irrelevant. The unions describe coverage at variable, unconstrained sizes and the oracle assumes ideal ranking. Fixed-budget hybrid effectiveness remains unmeasured.

The preliminary dense shortlist is **D3** as the standalone reference, **B3** as the strongest adapted candidate, and **B2-FP16** for its complementary judged candidates. Epoch-one evaluation, further training, learning curves, alternative losses and additional adaptation strategies remain deferred. The test split remains reserved for final evaluation. [Deferred work](../experiment_backlog.md)
