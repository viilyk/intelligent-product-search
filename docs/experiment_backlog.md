# Experiment Backlog

This document tracks optional experiments and research directions. Experiments promoted to an active protocol retain the status specified there.

Experiments should be scheduled based on observed limitations, expected system-level improvements and available time. The [December 7 roadmap amendment](experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07) schedules supervised bi-encoder adaptation, Q1 transfer and Q2 at their respective stages. R3 closed after the tokenizer audit and compression check. R2 completed S4 and S5. BM25F remains conditional because the category-weight results did not isolate a repeated-term scoring failure. BM25F, further preprocessing, optional representation changes, Q3/Q4, learning curves and cross-domain transfer retain evidence-based revisit conditions.

## 1. Product Representation

R4 retains E5 F5/R1 keys and values for a matched comparison with the saved pretrained baseline. Values-only, compact keys and values, selective key retention, field reordering, field-aware token budgets, and field-wise dense retrieval are deferred under the current time budget. On 192 products, values-only saved 74.30% of feature tokens and removed attribute context. Compact keys and values saved 5.06% with collision fallback, and selective retention saved 0.09%. Revisit these candidates in a controlled quality and cost comparison. [R3 closeout](experiments/03_dense_retrieval.md#r3-closeout-and-r4-representation)


| ID | Experiment | Hypothesis | Target stage |
|---|---|---|---|
| REP-01 | Group repeated attribute keys into lists of values | Preserve attribute semantics while reducing redundant tokens | Dense retrieval, reranking |
| REP-02 | Deduplicate identical attribute pairs | Reduce redundant term frequencies and input length | Sparse, dense |
| REP-03 | Filter boilerplate and administrative attributes | Reduce noise and computational cost without sacrificing relevance | Dense, reranking |
| REP-04 | Normalize compound attribute keys | Improve lexical matching and semantic interpretability | Preprocessing |
| REP-05 | Class-aware attribute selection (statistical, embedding-based or LLM-based key scoring) | Retain attributes that are informative for a particular product class | Dense, reranking |
| REP-06 | Query-aware attribute selection (including semantic selection) | Reduce cross-encoder input length while preserving query-relevant information | Reranking |
| REP-07 | Explicit key–value token binding | Improve matching of attribute-specific constraints | Sparse retrieval |


| REP-08 | Supervised attribute importance estimation | Learn key or attribute-group utility from training retrieval evidence | Dense, reranking |
| REP-09 | Attribute-group ablation | Estimate marginal retrieval contribution by removing groups under matched settings | Dense, reranking |
| REP-10 | Teacher-guided attribute selection and distillation | Transfer stronger model importance estimates into a cheaper selector | Dense, reranking |
| REP-11 | Chunking and multi-vector product representation | Preserve information beyond a single encoder input limit | Dense retrieval |
| REP-12 | Natural-language product serialization | Improve semantic interpretability without inventing product facts | Dense, reranking |

The [dense protocol](experiments/03_dense_retrieval.md) promotes a small descriptive attribute audit and conditionally schedules simple REP-03 filtering when the audit identifies substantial noise or token waste. Advanced selection remains optional. Catalog-only statistics may use the full catalog; query-derived or relevance-derived selection must use training evidence only, with validation for configuration selection. Teacher outputs are hypotheses, not ground truth. For class-aware LLM scoring, consider scoring unique class/key combinations offline rather than each product. Query-aware selection must account for online cost and cannot silently invalidate precomputed single-vector embeddings.

### Motivation from EDA

Repeated attribute keys are common, but grouping them provides relatively limited compression when measured in lexical units.

Removing keys entirely offers greater compression but may destroy important semantic associations, particularly for Boolean and numeric attributes.

Neural representation experiments should measure actual model-specific token counts rather than relying exclusively on whitespace-based estimates.

### Evaluation

- Retrieval and ranking quality.
- Input token count distribution.
- Truncation rate.
- Catalog encoding time.
- Online inference latency.
- Memory consumption.

Query-aware attribute selection must include the computational cost of the selection procedure itself in end-to-end latency measurements.

## 2. Training and Generalization

| ID | Experiment | Hypothesis | Target stage |
|---|---|---|---|
| TRN-01 | Training query-group learning curve | Quantify sensitivity to the amount of supervised training data | Supervised bi-encoder |
| TRN-02 | Cross-domain retrieval pretraining | Improve generalization under limited in-domain supervision | Supervised bi-encoder |
| TRN-03 | Negative sampling strategies | Improve discrimination between relevant and lexically similar irrelevant products | Supervised bi-encoder |
| TRN-04 | Catalog expansion and drift | Assess retrieval robustness to changes in the product catalog | Generalization |

R4 is complete with the five-way validation comparison and B1 Random sampling control. The E3 definitions remain in the general protocol. [R4 follow-up and handoff](experiments/03_dense_retrieval.md#final-r4-comparison-and-hybrid-handoff)

| Existing ID | Revisit condition |
|---|---|
| E3.1–E3.5 | Further training, alternative losses and additional adaptation strategies remain conditional on a specific validation finding from the completed stage or subsequent hybrid comparisons. |
| R4 epoch one | Revisit encoding and validation of preserved checkpoints if checkpoint selection becomes relevant to final pipeline selection. |
| TRN-01 | Revisit the training query-group learning curve once a supervised baseline exists and the effect of available in-domain supervision is unclear. |
| TRN-02 | Revisit cross-domain retrieval pretraining if the learning curve or other supervised validation evidence points to limited in-domain supervision or poor generalization. |

## 3. Neural Inference Efficiency

| ID | Experiment | Hypothesis | Target stage |
|---|---|---|---|
| EFF-01 | Maximum input sequence length | Identify the quality–latency trade-off associated with truncation | Dense, reranking |
| EFF-02 | Inference batch size | Improve throughput under CPU and memory constraints | Dense, reranking |
| EFF-03 | Model quantization | Reduce inference cost and memory consumption with acceptable quality degradation | Dense, reranking |
| EFF-04 | FAISS exact search and approximate indexing | Compare measured search cost and ANN recall against the NumPy exact reference | Dense retrieval |

**Retrieval optimization priority after benchmarking.** Query encoding dominated the measured dense and hybrid paths. If CPU latency remains limiting after reranking and pipeline validation, prioritize targeted encoder inference work under EFF-01 and EFF-03. Check ranking parity or validation quality as applicable, and measure direct end-to-end p95 and memory under the same benchmark protocol. EFF-02, EFF-04, parallel retrieval, and the other deferred experiments remain available under their existing revisit conditions. [Retrieval benchmark results](experiments/06_retrieval_results.md#5-unified-cpu-benchmark)

## 4. Query Understanding and Category-aware Search

The [category-aware protocol](experiments/02_category_aware_search.md) defines Q0–Q4 and records which experiments are deferred. The former sparse CAT notes are retained here as optional methodological extensions. Use train-only evidence for learned class signals and validation for comparison.

| ID | Open research idea |
|---|---|
| CAT-01 | Compare judgment-, query- and query-group-balanced compatibility estimates. Examine sensitivity to a small number of heavily judged queries and report support in distinct training groups. |
| CAT-02 | Compare global, class-specific and hierarchy-level priors for rarely judged or unseen pairs. Check whether backoff across catalog hierarchy levels improves coverage while preserving distinctions among nearby classes. |
| CAT-03 | Compare lexical and embedding similarities on class pairs absent from training judgments. Inspect errors where similar labels conceal incompatible product types. |
| CAT-04 | Combine directional, judgment-based estimates with semantic similarity. Compare a semantic prior with support-dependent score blending and document behavior for unseen pairs. |
| CAT-05 | Study top-k practical class predictions, confidence and abstention. Compare downstream quality and latency with raw-query fallback and the supplied WANDS prediction as separate conditions. |
| CAT-06 | On fixed candidate pools, compare category-augmented cross-encoder inputs with explicit compatibility features. Use group-aware out-of-fold features in training and measure the incremental online cost. |

## 5. Hybrid Retrieval

The initial grid and sequential execution are specified in the [hybrid retrieval protocol](experiments/04_hybrid_retrieval.md). The following extensions are deferred.

| Deferred experiment | Revisit condition |
|---|---|
| Learned fusion | Revisit if validation error analysis shows systematic ordering errors from fixed fusion and training data can support a controlled comparison. |
| Query-dependent fusion weights | Revisit if distinct query groups show consistent differences in which source contributes relevant products. |
| Asymmetric source pool depths | Revisit if one source contributes little unique relevance at deeper ranks or dominates latency at the symmetric depths. |
| Source depth beyond 500 | Revisit if unique relevant yield and oracle quality still rise near the largest source depth and measured costs leave room. |
| Alternative score normalization methods | Revisit if score distributions or outliers repeatedly suppress useful candidates under Min-Max normalization. |
| Parallel retrieval execution and further efficiency optimizations | Revisit if live component timings or peak RAM identify a CPU deployment bottleneck. Measure contention, tail latency and memory alongside any speedup. |
| Additional retriever combinations, including BM25 F2 + E5 F5 | Revisit if the initial combinations leave recurring coverage gaps or a simpler pair could improve the measured quality–cost trade-off. |

## Experiment Selection Policy

Optional experiments should be prioritized when they:

- Address an observed limitation of an existing configuration.
- Offer a measurable quality or efficiency improvement.
- Can be evaluated using the established experimental protocol.
- Fit the available computational and development budget.

The held-out test split must not be used to prioritize backlog experiments.

Deferred experiments remain optional. R5 Q0 hybrid refinement is complete. R6 has completed pretrained comparisons and both matched supervised runs. The initial hybrid runs remain historical references. Use bounded comparisons tied to observed limitations. [Current execution roadmap](experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07)

| Deferred experiment | Priority and revisit condition |
|---|---|
| P4 numeric and unit normalization | Revisit if numerical or unit mismatches limit the resulting pipeline. |
| S6 BM25F | Revisit if independent field saturation causes recurring judged regressions from overlapping terms. S4 and S5 are complete. |
| Q1 and Q2 query expansion | Deferred from R5, which uses Q0 exclusively. Revisit only when validation evidence justifies a separate query-side comparison. |
| Q3 explicit and Q4 learned class compatibility | Deferred from R5. Reconsider for candidate generation or fixed-pool ranking if justified. Keep train-only estimation safeguards for Q4. |
| Query category prediction | Deferred from R5. Revisit with a separate query category-assisted protocol. |
| R5 top-100 CPU series | Deferred. Finish missing measurements only if CPU comparisons at this budget become material to pipeline selection. The frozen validation pools are available now. [Benchmark closeout](experiments/05_retrieval_benchmarking.md#r5-benchmark-closeout) |
| S7 final sparse comparison | Revisit if a separate comparison helps final pipeline selection. Provisional sparse baselines support earlier work. |

## Advanced Text Preprocessing

### PRE-01 — Lemmatization

Compare protected lemmatization against Porter stemming and unmodified lexical forms.

Investigate whether linguistically informed normalization reduces overstemming and preserves product-specific terminology.

Evaluate retrieval quality, preprocessing latency, dependencies, and index statistics.

### PRE-02 — Word N-grams

Extend unigram representations with word bigrams and, optionally, higher-order n-grams.

Investigate whether local word order improves matching of product types, compound expressions, and specific attributes.

Evaluate the effect on term frequencies, document length normalization, vocabulary size, index memory, and retrieval latency.

### PRE-03 — Character N-grams

Investigate character-level representations for spelling variations, typographical errors, compound words, and partially matching product identifiers.

Compare standalone character-based retrieval with combinations of word-level and character-level scores.

Account for increased index size and potentially noisy partial matches.

### PRE-04 — Spelling Correction

Investigate catalog-aware spelling correction and query expansion for misspelled search terms.

Compare dictionary-based and frequency-based approaches.

Preserve valid brand names, product identifiers, technical specifications, and rare catalog terminology.

### PRE-05 — Semantic Attribute Normalization

Investigate normalization of equivalent attribute expressions, abbreviations, and domain-specific terminology.

Examples include color aliases, material terminology, and abbreviated product characteristics.

Distinguish semantic equivalence from broader or merely related concepts to avoid introducing false matches.

### PRE-06 — Structured Numerical Matching

Extract numerical attributes and measurement units into structured representations.

Investigate explicit matching of dimensions, quantities, numerical ranges, and unit-converted values.

Compare structured compatibility signals against lexical numeric normalization from P4.

Avoid treating numerical similarity as sufficient evidence of attribute compatibility.

## Advanced Category-aware Search

### CAT-07 — Adaptive Query Expansion

Investigate query-dependent category expansion and weighting.

Potential signals include:

- Original query length.
- Number and proportion of newly introduced category terms.
- Lexical overlap between the original query and supplied category.
- Category prediction confidence, when available.
- Specific numerical or attribute constraints in the query.

Motivation: Q1 improved aggregate retrieval quality across all evaluated product representations, but individual queries also degraded. The largest observed mean gains occurred for queries containing 3–4 P0 tokens, while the 5+ token subgroup declined across all three representations.

These subgroup results are exploratory and insufficient to justify a fixed length-based expansion policy.

Compare adaptive expansion against Q0, Q1, and fixed-weight Q2 using the established experimental protocol.

Do not derive decision rules from the held-out test split.


### PRE-07 — Apostrophe and Abbreviation Normalization

Investigate specialized normalization of contractions, possessives and abbreviations. Test typographic punctuation normalization separately, including Unicode variants of hyphens, slashes, apostrophes and measurement marks.

Preserve negation, lexicalized expressions, technical abbreviations, product identifiers, and measurement notation.

Avoid generic apostrophe or period removal.

### PRE-08 — Context-aware Compound Decomposition

Investigate context-aware handling of internal separators beyond the ASCII hyphen and slash patterns in P1. Mixed alphanumeric forms such as e26/medium are outside P1. Alphabetic technical forms such as p-trap and l-shaped can match P1 and motivate contextual protection.

Examples include:

- 3-piece
- 1-year
- e26/medium
- e12/candelabra
- p-trap
- l-shaped

Compare context-aware decomposition with conservative preservation.

Preserve original technical expressions where decomposition introduces additional matching terms.

Evaluate the effect on retrieval quality, false matches, term frequencies, and index statistics.
## R6 cross-encoder follow-ups

The current quality priority is retrieval–reranker score fusion on frozen validation pools. CE-R4 is the reference (Ettin 68M, F5/R1, Q0, 256 tokens, 0.7483 Full NDCG@10 with category-aware R5 at budget 50). Pretrained checkpoint, representation, length and 68M size comparisons and both R6.3 objectives are complete. CE-S1 and CE-S2 trailed matched CE-R4. [R6 results and artifacts](experiments/07_cross_encoder_reranking.md#14-rerun-inventory-and-next-quality-priority)

| Area | Planned or deferred work |
|---|---|
| Next quality comparison | Retrieval–reranker score fusion using saved original provider scores or ranks and pretrained raw logits |
| Possible later quality work | Larger pretrained rerankers and cross-encoder-based hard mining from cleaned train judgments |
| Deferred training | CE-S3, distillation, listwise objectives, sampling ablations and learning-rate grids |
| Deferred inputs and CPU work | Further representation and pool-size grids, CPU batch-size grids, length-aware batching, INT8 and ONNX Runtime |

Use the frozen splits and evaluator. Keep the final test split isolated through validation selection and configuration lock.
