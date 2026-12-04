# Pretrained Dense Retrieval Experimental Protocol

**Date:** 2026-12-04  
**Status:** D1/D2 catalog encoding complete. Dense validation retrieval and D0 audits remain pending.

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

D0 checkpoint and CPU feasibility checks are verified. The catalog-wide token-length and retained-field audit (§4.2), the attribute audit (§4.3), the approximately 1,000-product pilot, and a consolidated model-card and license record remain deferred. The full-catalog run provides measured encoding costs. It leaves token retention, representative length effects and peak memory open.

The D1 F1 and four D2 F2 catalog indexes are complete and cache-validated. The [run record](../project_status.md#dense-catalog-encoding) gives performance and test evidence. D1 still requires a validation retrieval smoke run. D2 still requires validation retrieval, quality and latency comparison, and shortlisting. Held-out evaluation remains reserved for the locked system.

After D2 retain a quality-oriented and an efficiency-oriented candidate using validation quality, latency and resource measurements. Reassess after D3. If the same model leads both criteria, retain a distinct useful alternative for the F5 check where feasible. Expand model/representation comparisons only if rankings change materially or an observed limitation warrants it. D4 uses one primary model; targeted transfer checks on the second are optional. D7 must distinguish matched underlying fields from independently optimized configurations, with equivalent query-information settings. Reuse F1 or F2 sparse references where settings match. Report overlap and complementary retrieval errors where useful for hybrid design.

Budget: D1–D4 require 10–11 unique full-catalog encodings (depending on reuse of F1); D5 adds approximately 2–5, giving 12–16 if all planned variants run. D6 query-only changes do not require new product embeddings. This is a planning estimate, not a commitment to exhaustive runs. Use measured D1/D2 encoding throughput and planned memory measurements to set the remaining budget; prioritize a working baseline and the core F2/F5 comparisons. Document any deferred or reduced runs. Optional optimizations must not block supervised adaptation and the complete pipeline.

## 7. Evaluation and selection

Inherit the general protocol: Strict R-cap@50 primary retrieval metric, Strict Recall@50 key complementary metric; broad recall/R-cap, Judged, full NDCG and oracle NDCG at established cutoffs and pool sizes. Maximum retrieval depth 500; use retrieval cutoffs 10/20/50/100/200/500 and ranking cutoffs 5/10/20. Use query macro averaging, existing eligibility rules and paired query-group bootstrap intervals (10,000 resamples). Unjudged pairs contribute zero evaluation gain but are not confirmed negatives. Validation comparisons are exploratory.

Use the general retrieval shortlisting criteria and quality–efficiency frontier; do not impose the final end-to-end NDCG tolerance on intermediate retrieval. Final best-quality and efficiency-oriented pipeline selection remains governed by §8 of the general protocol. No test-based selection.

## 8. Computational evaluation and artifacts

CPU-first on the verified Intel macOS/Python 3.11 environment; GPU is optional, not assumed. Verify neural dependencies before large runs. Measure offline encoding throughput/time, index construction and load time separately, matrix payload, serialized size, and model/index memory; measure RSS and peak memory for shortlisted configurations. Record batch size, precision, input lengths, model revision, software, hardware and thread settings. Pilot batch sizes under memory constraints. Benchmark online single-query latency including query construction, tokenization, encoding, normalization, search and top-K, excluding model/index loading and offline encoding. Do not cache query embeddings in timed runs. Use the existing warmup/pass protocol (10 warmups, 5 shuffled passes) and report p50/p95. Supplied category prediction cost is excluded and must be identified as such.

The offline encoding runner and reusable caches are implemented as described in the [architecture](../architecture.md#dense-catalog-encoding). The planned evaluation runner is `scripts/run_dense.py`, with configurations under `configs/dense/` and evaluation outputs under `results/dense/`. Preserve the existing nine-artifact result contract (config, dataset, environment, predictions, query metrics, aggregate metrics, retrieval summary, benchmark, latency). Save reusable product embeddings and aligned IDs as NumPy arrays with metadata. Cache identity includes catalog fingerprint and order, checkpoint/revision, tokenizer and prompts, pooling, fields, serialization/filtering, truncation, normalization and dtype; reject incompatible or incomplete caches. Record cache reuse separately from actual encoding cost. Query embeddings may be reused for untimed evaluation only when their full configuration matches. Keep large generated arrays outside version control.

The encoder, catalog runner, cache validation and exact scoring and ranking have unit and smoke-test coverage. Verify the planned evaluation runner against the shared evaluator and the nine-artifact contract with a small validation retrieval smoke test before running the full D1/D2 validation comparison. Online latency, model and index RSS, and peak memory remain pending.

## 9. Handoff and deferred work

E3 supervised adaptation receives the selected pretrained references and frozen evaluation setup. Investigate relevance-aware contrastive/pairwise training, graded relevance and hard negatives drawn from explicitly judged irrelevant products; unjudged products are not automatically negatives. The 289 training queries limit independent supervision. Learning curves and cross-domain transfer follow the general protocol; training loss, sampling, parameter freezing and compute strategy require a separate supervised protocol. No improvement is assumed in advance.

Defer ANN, quantization, advanced attribute selection, natural-language serialization, chunking/multi-vector retrieval and larger models unless a measured limitation justifies them. See the backlog. All choices remain provisional until feasibility and validation evidence are available.
