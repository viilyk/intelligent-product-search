## 1. Task Definition

### 1.1. Objective

The objective is to develop and evaluate a multi-stage product search system that retrieves and ranks relevant products from a fixed catalog in response to natural-language user queries.

The system consists of two main stages:

- **Candidate retrieval:** identify potentially relevant products from the full catalog using sparse, dense, or hybrid retrieval methods.
- **Reranking:** reorder retrieved candidates using a more expressive relevance model.

The complete pipeline is evaluated in terms of retrieval effectiveness, ranking quality, and computational efficiency.

### 1.2. Generalization Setting

The primary evaluation setting is **unseen-query generalization over a fixed product catalog**.

Models are evaluated on search queries that are not used during supervised training or model selection. The complete product catalog remains available for indexing and retrieval across all data splits.

Generalization to previously unseen products is outside the scope of the primary evaluation protocol. However, the system architecture should support indexing new products without requiring model retraining.

### 1.3. Available Information

At inference time, the system receives a natural-language query and has access to product metadata, including names, descriptions, features, product classes, and category hierarchies.

The category-assisted setting treats the supplied WANDS query class as an optional upstream prediction. The query-only setting uses raw query text and catalog metadata. Report the two settings separately. [Query Understanding and Category-aware Search](experiments/02_category_aware_search.md#2-evaluation-settings)

Relevance judgments are used exclusively for supervised training, model selection, and offline evaluation, subject to the corresponding data split.

### 1.4. Evaluation Scope

The project evaluates three complementary aspects:

1. **Retrieval effectiveness:** the ability to identify relevant products from the complete catalog.
2. **Ranking effectiveness:** the ability to order retrieved candidates according to relevance.
3. **End-to-end effectiveness:** the quality of the final ranked results produced by the complete search pipeline.

Computational efficiency is evaluated separately to characterize the trade-off between relevance quality and system cost.

The primary conclusions concern offline search relevance. User engagement, conversion, personalization, and online satisfaction are outside the scope of the available dataset.

## 2. Data Splitting

### 2.1. Splitting Unit

The dataset is split at the query-group level rather than at the individual query–product pair level.

Queries expressing equivalent search intents are assigned to the same group using the manually reviewed Final Query Groups established during exploratory data analysis. Queries without identified equivalents form singleton groups.

All queries within a group, together with their associated relevance judgments, must belong to the same data split.

Semantically related but non-equivalent queries are not required to belong to the same group.

### 2.2. Catalog Availability

The complete product catalog remains available for indexing and retrieval across all data splits.

A product may appear in relevance judgments associated with training, validation, and test queries. This is consistent with the fixed-catalog evaluation setting.

Supervised training must not use relevance judgments associated with validation or test queries.

### 2.3. Split Sizes and Final Refit

The dataset is partitioned into fixed training, validation, and test sets using a target ratio of 60/20/20.

| Split | Target proportion | Approximate query count |
|---|---:|---:|
| Training | 60% | 288 |
| Validation | 20% | 96 |
| Test | 20% | 96 |

Actual query counts may differ slightly due to query-group constraints.

This allocation prioritizes reliable model selection and final evaluation while retaining sufficient data for supervised domain adaptation. Several planned retrieval and reranking methods do not require supervised training on WANDS.

During development, supervised models are trained exclusively on the training set. The validation set is used for configuration selection, hyperparameter tuning, and early stopping.

After model selection, the selected supervised models are refitted on the combined training and validation sets using a predefined training procedure. Model configurations and training schedules must be finalized before refitting.

The test set remains excluded from training, hyperparameter tuning, early stopping, and configuration selection.

Grouped cross-validation is not required by the primary experimental protocol but may be used for additional validation on development data.

### 2.4. Group-aware Stratification

The split is constructed using five-fold stratified group partitioning, with three folds assigned to training, one to validation, and one to testing.

The stratification variable combines two query-level characteristics:

- The number of Exact relevance judgments.
- The presence of at least one Irrelevant relevance judgment.

Exact judgment counts are discretized into four strata:

| Stratum | Exact count |
|---|---:|
| No exact | 0 |
| Few exact | 1–4 |
| Moderate exact | 5–49 |
| Many exact | ≥ 50 |

Combining these strata with binary Irrelevant judgment availability produces eight stratification categories.

This approach aims to preserve both the distribution of known highly relevant products and the availability of explicitly judged negative examples across data splits.

Query-group integrity takes precedence over exact stratification balance.

Queries without positive relevance judgments are retained in the splitting procedure. Their eligibility for specific training objectives and evaluation metrics is defined separately.

Query length, numerical expressions, total judgment counts, Partial judgment availability, and Query Class distributions are inspected as additional split diagnostics rather than explicit stratification constraints.

### 2.5. Final Split Construction and Diagnostics

The final split is generated using `StratifiedGroupKFold` with five folds, shuffling enabled, and a fixed random seed of 42.

Folds 0–2 are assigned to training, fold 3 to validation, and fold 4 to testing. Fold assignments are specified before inspecting the resulting partition.

The resulting dataset partition is summarized below.

| Split | Queries | Query share | Query groups | Relevance judgments |
|---|---:|---:|---:|---:|
| Training | 289 | 60.2% | 286 | 149,524 |
| Validation | 96 | 20.0% | 95 | 40,426 |
| Test | 95 | 19.8% | 95 | 41,909 |
| Total | 480 | 100% | 476 | 231,859 |

All queries and cleaned relevance judgments are retained. All four non-singleton query groups remain intact, with three assigned to training and one to validation.

The complete catalog of 42,994 products remains available across all splits.

The composite stratification procedure achieves comparable relevance availability across the three subsets.

| Query-level characteristic | Training | Validation | Test |
|---|---:|---:|---:|
| At least one Exact judgment | 78.89% | 79.17% | 78.95% |
| At least one Partial judgment | 96.89% | 100.00% | 96.84% |
| At least one Irrelevant judgment | 88.24% | 87.50% | 88.42% |
| Both Exact and Irrelevant | 71.97% | 71.88% | 72.63% |
| All three relevance levels | 69.20% | 71.88% | 69.47% |

Additional diagnostics indicate comparable query-length distributions and broadly similar Query Class frequency distributions.

Among validation and test queries, 32.29% and 32.63%, respectively, have a Query Class absent from the training set. After combining training and validation for final refitting, 30.53% of test queries still have a Query Class absent from the development data.

Query Class coverage is treated as a descriptive characteristic rather than a guarantee of domain-level novelty.

Some residual imbalances remain. In particular, queries containing numerical expressions account for 4.17% of validation queries and 13.68% of test queries. Training also contains a moderately larger share of relevance judgments than its share of queries.

These differences are retained rather than addressed through post-hoc split optimization. They are considered when interpreting experimental results and subgroup analyses.

The final supervised refit uses 385 queries, 381 query groups, and 189,950 relevance judgments from the combined training and validation sets.

The split is accepted as the fixed partition for subsequent experiments.

### 2.6. Reproducibility

The splitting procedure is implemented in `scripts/create_splits.py`.

The following artifacts are stored in `data/splits/`:

- `query_splits.csv`: fixed query-level split assignments.
- `split_config.json`: splitting configuration and input metadata.
- `split_summary.csv`: split-level descriptive statistics.

Repeated execution with identical inputs and configuration produced byte-identical output artifacts.

The split assignments remain unchanged throughout subsequent retrieval, ranking, and end-to-end experiments.

## 3. Relevance Definitions

### 3.1. Original Relevance Labels

The original WANDS relevance labels are preserved throughout the experimental pipeline:

- **Exact:** the product fully satisfies the search query.
- **Partial:** the product partially satisfies the search query.
- **Irrelevant:** the product does not satisfy the search query.

Different relevance representations are used for candidate retrieval and ranking evaluation.

### 3.2. Binary Relevance

Two binary relevance definitions are used to evaluate candidate retrieval.

| Original label | Strict relevance | Broad relevance |
|---|---:|---:|
| Exact | 1 | 1 |
| Partial | 0 | 1 |
| Irrelevant | 0 | 0 |

**Strict relevance** is the primary retrieval evaluation definition. It measures the ability to retrieve products that fully satisfy the query.

**Broad relevance** is a complementary definition that measures the retrieval of both fully and partially relevant products.

Both definitions are evaluated using the same retrieved candidate lists.

The binary relevance definitions used for evaluation do not impose identical positive and negative sample definitions for supervised training. Training objectives and sample construction are specified separately.

### 3.3. Graded Relevance

Ranking evaluation preserves the ordinal structure of the original relevance labels.

| Original label | Relevance grade |
|---|---:|
| Exact | 2 |
| Partial | 1 |
| Irrelevant | 0 |

The numerical grades represent ordered relevance levels rather than fixed utility ratios.

The gain function used by graded ranking metrics is defined separately in the Evaluation Metrics section.

### 3.4. Unjudged Query-Product Pairs

The absence of a relevance judgment does not imply irrelevance.

Unjudged query-product pairs are distinguished from explicitly labeled Irrelevant pairs throughout data preparation, training, and evaluation.

For full-catalog evaluation:

- Unjudged products remain eligible for retrieval.
- Their original positions in the retrieved ranking are preserved.
- They receive no positive relevance credit under the primary evaluation convention.
- Judgment coverage among retrieved candidates is reported as an additional diagnostic.

Consequently, retrieval and ranking metrics measure performance relative to the available relevance judgments rather than exhaustive ground-truth relevance.

Differences in judgment coverage are considered when interpreting comparisons between retrieval methods.

Unjudged products are not automatically treated as confirmed negative training examples. Their potential use in negative sampling is specified separately.

### 3.5. Query Eligibility

Query eligibility is determined separately for each relevance definition.

Queries without known positive judgments under a given definition are excluded from metrics that require at least one positive judgment.

Such queries remain part of the dataset and may participate in other applicable evaluation settings.

| Evaluation setting | Training | Validation | Test |
|---|---:|---:|---:|
| All queries | 289 | 96 | 95 |
| Strict relevance eligible | 228 | 76 | 75 |
| Broad relevance eligible | 288 | 96 | 95 |
| Graded relevance eligible for NDCG | 288 | 96 | 95 |

All models are evaluated on identical eligible query subsets for each metric.

The number of evaluated queries is reported alongside aggregated results. Absolute metric values obtained under different relevance definitions are not directly interpreted as measurements of the same objective.

## 4. Evaluation Settings

The experimental protocol distinguishes between candidate retrieval evaluation, controlled reranking evaluation, and end-to-end pipeline evaluation.

These settings address complementary objectives while allowing predictions to be reused across experiments.

### 4.1. Candidate Retrieval Evaluation

All retrieval methods operate over the same full catalog of 42,994 products.

The available relevance judgments are used for evaluation rather than for restricting the search space. Both judged and unjudged products remain eligible for retrieval.

Retrieval methods are evaluated at multiple retrieval depths to characterize their ability to recover relevant products under different candidate budgets.

The evaluation considers:

- Strict relevance retrieval performance.
- Broad relevance retrieval performance.
- Judgment coverage among retrieved candidates.
- The ranking potential of retrieved candidate sets.
- Computational efficiency.

Retrieved candidate lists are stored with product identifiers, retrieval scores, and ranking positions to ensure reproducibility and enable subsequent reranking experiments.

Promising retrieval configurations are shortlisted based on validation performance and computational efficiency. The selection is not restricted to a single retriever, since superior retrieval performance does not necessarily guarantee superior end-to-end ranking performance.

The exact evaluation cutoffs and shortlisting criteria are specified in the Evaluation Metrics and Model Selection sections.

### 4.2. Controlled Reranking Evaluation

Reranking methods are evaluated on fixed candidate sets produced by the shortlisted retrieval configurations.

For each retrieval configuration and candidate pool size, all compared rerankers receive identical candidate sets.

This design controls for differences in candidate availability and composition, allowing the contribution of the reranking model to be evaluated independently of changes in the retrieval stage.

Use a bounded set of retrieval, reranker and pool-size combinations chosen to answer specific questions. Keep candidate pools identical within each controlled reranker comparison.

A separate preliminary reranker selection stage is not required under the primary experimental protocol. Evaluation on an independent candidate pool or on all judged products may be introduced if additional diagnostic experiments or computational constraints justify it.

Reranking performance is assessed using both:

- **Pool-normalized ranking metrics**, which measure how effectively the reranker orders the available candidates.
- **Full-reference ranking metrics**, which measure the quality of the resulting ranking relative to all available relevance judgments for the query.

Pool-normalized metrics are primarily used for diagnostic purposes rather than final pipeline selection.

### 4.3. End-to-End Evaluation

End-to-end evaluation measures the combined effectiveness of candidate retrieval and optional reranking.

For each query, the pipeline:

1. Retrieves candidates from the full product catalog.
2. Selects a candidate pool of the specified size.
3. Optionally reranks the retrieved candidates.
4. Returns the final ranked results.

Ranking metrics are computed relative to all available relevance judgments for the query, rather than only the judgments associated with retrieved candidates.

This ensures that the evaluation reflects both retrieval limitations and ranking errors.

Each shortlisted retrieval configuration is also evaluated without reranking. These results serve as reference points for measuring the incremental benefit and computational cost of reranking.

Different candidate pool sizes may be evaluated to investigate the trade-off between final ranking quality and computational efficiency.

Final pipeline selection is based on validation end-to-end performance and computational efficiency, rather than on isolated component performance alone.

### 4.4. Oracle Reranking

Oracle reranking is used to estimate the maximum achievable ranking quality for a fixed candidate set under the available relevance judgments.

The oracle orders retrieved candidates by their known relevance grades in descending order. Unjudged candidates receive no positive relevance gain under the primary evaluation convention.

Oracle reranking does not introduce additional candidates and therefore remains subject to the limitations of the retrieval stage.

The following comparisons are used for diagnostic analysis:

| Comparison | Interpretation |
|---|---|
| Reranked results vs. original retrieval ranking | Actual improvement introduced by reranking |
| Oracle ranking vs. reranked results | Remaining ranking improvement potential |
| Full-reference ideal ranking vs. oracle ranking | Quality limitations introduced by candidate retrieval |

Oracle results represent upper bounds relative to the available relevance judgments, not exhaustive ground-truth relevance.

Oracle rankings are used exclusively for evaluation and diagnostic analysis. Relevance judgments are not provided to the operational retrieval or reranking pipeline.

### 4.5. Fair Comparison

All primary experiments share the following evaluation conditions:

- The same product catalog.
- The same fixed query splits.
- The same cleaned relevance judgments.
- The same relevance definitions and evaluation conventions.
- The same eligible query subsets for each metric.

Two complementary comparison settings are distinguished.

**Controlled comparison**

Models receive the same underlying product information to reduce the influence of differences in input features.

Method-specific preprocessing and representation strategies are permitted, provided that they are documented.

**Optimized comparison**

Each method may use an individually optimized product representation, preprocessing strategy, and hyperparameter configuration.

Optimization is performed using the development data without using test judgments for configuration selection.

Controlled comparisons are intended to investigate methodological differences under comparable information conditions. Optimized comparisons are intended to identify the most effective practical configurations.

### 4.6. Computational Reuse

To reduce experimental costs, retrieval results and reusable reranking scores are cached.

For pointwise rerankers whose predictions depend exclusively on the query-product pair and a fixed model configuration, each unique pair can be scored once and reused across multiple candidate sets.

Cached scores may also be reused across nested candidate pool sizes.

Score reuse is permitted only when the model checkpoint, input representation, preprocessing, and scoring configuration remain unchanged.

Methods that depend on retrieval scores, candidate positions, or interactions between candidates require separate evaluation whenever these inputs change.

Caching reduces redundant experimental computation but does not replace measurement of the actual inference cost of the deployed pipeline.

## 5. Evaluation Metrics

### 5.1. Candidate Retrieval Metrics

Candidate retrieval is evaluated using Recall@K and Capped Recall@K (R-cap@K) under both strict and broad relevance definitions.

Let R(q) denote the set of known relevant products for query q, and C_K(q) denote the set of unique products retrieved within the first K positions.

**Recall@K**

Recall@K(q) = |C_K(q) ∩ R(q)| / |R(q)|

Recall measures the proportion of known relevant products recovered within the retrieval budget.

Its maximum achievable value depends on the number of relevant products:

Recall_max@K(q) = min(K, |R(q)|) / |R(q)|

Consequently, queries with more than K relevant products cannot achieve perfect Recall@K.

**Capped Recall@K**

R-cap@K(q) = |C_K(q) ∩ R(q)| / min(K, |R(q)|)

R-cap measures how effectively the available candidate budget is used to retrieve relevant products.

Unlike standard Recall, R-cap can reach its maximum value regardless of the number of known relevant products, provided that at least one relevant product exists.

This distinction is particularly important for WANDS, where the number of known Exact products varies substantially across queries. Among the 379 queries with at least one Exact product, 136 (35.88%) have 50 or more Exact products.

Strict R-cap@50 is selected as the primary retrieval metric because the system is designed to generate a limited candidate pool for subsequent ranking rather than recover the entire set of relevant products.

Strict Recall@50 remains a key complementary metric for assessing retrieval completeness.

Both metrics are considered when shortlisting retrieval configurations. A single retrieval metric is not sufficient to determine the best end-to-end pipeline.

Broad Recall and Broad R-cap are reported as secondary metrics to assess the recovery of partially relevant products alongside exact matches.

### 5.2. Graded Ranking Metrics

Normalized Discounted Cumulative Gain (NDCG) is used as the primary ranking metric because it accounts for both graded relevance and ranking positions.

Discounted Cumulative Gain is computed as:

DCG@K(q) = Σᵢ₌₁ᴷ g(rᵢ) / log₂(i + 1)

where rᵢ is the relevance grade of the product at position i and g is the gain function.

NDCG is obtained by normalizing DCG by the corresponding ideal DCG:

NDCG@K(q) = DCG@K(q) / IDCG@K(q)

The primary evaluation uses exponential gain:

g(r) = 2ʳ − 1

| Relevance label | Grade | Gain |
|---|---:|---:|
| Exact | 2 | 3 |
| Partial | 1 | 1 |
| Irrelevant | 0 | 0 |
| Unjudged | Unknown | 0 |

Exponential gain assigns greater importance to products that fully satisfy the query while retaining positive credit for partially relevant products.

This gain assignment represents an explicit evaluation preference rather than an empirically estimated measure of user utility.

Linear gain may be considered in an optional sensitivity analysis.

Unjudged products receive zero gain under the primary evaluation convention but are not treated as confirmed irrelevant products outside metric computation.

### 5.3. NDCG Evaluation Settings

Three complementary NDCG formulations are used to distinguish overall pipeline quality from component-level performance.

Let L denote the candidate pool size and K denote the final ranking cutoff, with K ≤ L.

**End-to-end NDCG**

NDCG_full@K = DCG_model@K / IDCG_full@K

The ideal ranking is constructed using all available relevance judgments for the query.

This formulation accounts for both retrieval limitations and ranking errors and serves as the primary measure of final pipeline quality.

**Pool-normalized NDCG**

NDCG_pool@K = DCG_model@K / IDCG_pool@K

The ideal ranking is restricted to the retrieved candidate pool.

This formulation measures how effectively the ranking model orders the available candidates. It is used primarily for diagnostic analysis.

**Oracle NDCG**

NDCG_oracle@K = IDCG_pool@K / IDCG_full@K

Oracle NDCG measures the maximum achievable ranking quality for a given candidate pool under the available relevance judgments.

For individual queries with positive normalization denominators:

NDCG_full@K = NDCG_pool@K × NDCG_oracle@K

This relationship enables the analysis of retrieval and ranking limitations separately.

The equality applies at the individual query level and does not generally hold for products of macro-averaged metrics.

### 5.4. Judgment Coverage

Judgment coverage is measured using Judged@K:

Judged@K(q) = |C_K(q) ∩ J(q)| / K

where J(q) denotes the set of all judged products for query q, including products labeled Irrelevant.

Judged@K is reported for both retrieved candidate lists and final ranked results.

Given the incomplete relevance judgments in WANDS, judgment coverage provides important context for interpreting retrieval and ranking metrics.

Low judgment coverage indicates that a substantial proportion of retrieved products cannot be reliably assessed using the available annotations.

Judgment coverage is a diagnostic metric and is not directly optimized during model selection.

### 5.5. Evaluation Cutoffs

Retrieval depth, reranking candidate pool size, and final ranking cutoff are treated as separate experimental parameters.

| Parameter | Values |
|---|---|
| Retrieval evaluation depth | 10, 20, 50, 100, 200, 500 |
| Primary retrieval cutoff | 50 |
| Candidate pool sizes considered for reranking | 50, 100, 200, 500 |
| Final ranking evaluation cutoffs | 5, 10, 20 |
| Primary final ranking cutoff | 10 |

The primary retrieval cutoff reflects the limited candidate generation budget.

The primary ranking cutoff emphasizes the quality of the highest-ranked search results.

The operational candidate pool size is selected using validation experiments that consider both end-to-end ranking quality and computational efficiency.

The specified candidate pool sizes define the initial experimental search space rather than a requirement to evaluate every possible configuration.

### 5.6. Metric Hierarchy

| Metric | Evaluation stage | Role |
|---|---|---|
| Strict R-cap@50 | Retrieval | Primary |
| Strict R-cap@K | Retrieval | Secondary |
| Strict Recall@50 | Retrieval | Key complementary |
| Strict Recall@K | Retrieval | Secondary |
| Broad Recall@K | Retrieval | Secondary |
| Broad R-cap@K | Retrieval | Secondary |
| End-to-end NDCG@10 | Final ranking | Primary |
| End-to-end NDCG@5, @20 | Final ranking | Secondary |
| Pool-normalized NDCG@10 | Reranking | Diagnostic |
| Oracle NDCG@10 | Retrieval / Reranking | Diagnostic |
| Judged@K | All stages | Diagnostic |

Strict R-cap@50 is used as the primary objective for retrieval configuration optimization.

Retrieval shortlisting considers multiple criteria, including Strict R-cap, Strict Recall, Oracle NDCG, and computational efficiency.

Final pipeline selection is based on validation end-to-end NDCG@10 and computational efficiency.

MAP, MRR, Hit Rate, and Precision are not included in the mandatory evaluation suite because the selected metrics sufficiently address the primary experimental objectives. Additional metrics may be introduced for targeted diagnostic analyses.

Metric aggregation, query eligibility, and undefined metric values are addressed in the Aggregation section.

## 6. Aggregation

### 6.1. Query-level Macro Averaging

All primary and secondary effectiveness metrics are aggregated using query-level macro averaging.

For a metric M and its eligible query set Q_M:

M_macro = (1 / |Q_M|) Σ M(q), q ∈ Q_M

Each eligible query contributes equally to the aggregate result, regardless of the number of relevance judgments or known relevant products associated with it.

This approach is motivated by the substantial variation in annotation density and relevance counts across WANDS queries. The number of available judgments does not represent query popularity or user traffic.

Micro averaging is not included in the mandatory evaluation protocol.

### 6.2. Equivalent Query Groups

The primary aggregation operates at the individual query level.

Equivalent queries retain their original relevance judgments and are evaluated independently. Relevance judgments are not merged across queries within the same group.

Group-level macro averaging may be performed as an optional sensitivity analysis. Under this approach, metric values are first averaged across eligible queries within each group and then across eligible groups.

The limited number of multi-query groups does not justify replacing query-level macro averaging as the primary aggregation method.

| Split | Queries | Query groups | Multi-query groups |
|---|---:|---:|---:|
| Train | 289 | 286 | 3 |
| Validation | 96 | 95 | 1 |
| Test | 95 | 95 | 0 |

Query-level and group-level macro averaging are equivalent on the test split because every test query belongs to a singleton group.

Query group membership is retained for statistical analysis to account for potential dependencies between equivalent queries.

### 6.3. Metric Eligibility

Queries without known positive relevance judgments under the corresponding relevance definition are excluded from metrics with undefined normalization denominators.

Undefined metric values are not replaced with zero or one.

| Metric | Eligibility condition |
|---|---|
| Strict Recall@K | At least one known Exact product |
| Strict R-cap@K | At least one known Exact product |
| Broad Recall@K | At least one known Exact or Partial product |
| Broad R-cap@K | At least one known Exact or Partial product |
| End-to-end NDCG@K | Positive full-reference IDCG |
| Oracle NDCG@K | Positive full-reference IDCG |
| Judged@K | All queries |

The resulting eligible query counts are:

| Metric family | Train | Validation | Test |
|---|---:|---:|---:|
| Strict retrieval metrics | 228 | 76 | 75 |
| Broad retrieval metrics | 288 | 96 | 95 |
| End-to-end NDCG | 288 | 96 | 95 |
| Oracle NDCG | 288 | 96 | 95 |
| Judged@K | 289 | 96 | 95 |

Metric eligibility is determined independently of model predictions for these metrics.

All configurations evaluated using the same metric and data split must be compared on identical eligible query sets.

Queries excluded from a particular metric remain part of the dataset and may participate in other evaluation settings or training procedures where applicable.

### 6.4. Pool-normalized NDCG Aggregation

Pool-normalized NDCG is used for controlled comparisons of reranking models operating on identical candidate pools.

For queries with no known positively relevant products in the candidate pool:

IDCG_pool@K = 0

Consequently, pool-normalized NDCG is undefined.

Such queries are excluded from pool-normalized NDCG aggregation because the candidate pool does not provide an opportunity to rank known positively relevant products.

For a fixed retrieval configuration and candidate pool size, the eligible query set is identical across all compared reranking models.

The number of eligible queries is reported alongside the aggregated pool-normalized NDCG.

Queries with positive full-reference IDCG but zero pool IDCG remain eligible for end-to-end NDCG and Oracle NDCG. Both metrics receive a value of zero for these queries.

Pool-normalized NDCG is not used as a direct selection criterion across different retrieval configurations or end-to-end pipelines.

A separate Pool Coverage metric is not required because the number of eligible queries provides sufficient context for the intended controlled evaluation.

### 6.5. Per-query Evaluation Results

Per-query metric values are retained for every evaluated configuration to support reproducibility, paired statistical comparisons, and diagnostic analyses.

Evaluation results preserve:

- Query identifier.
- Query group identifier.
- Data split.
- Evaluated configuration identifier.
- Metric name and evaluation cutoff.
- Candidate pool size, where applicable.
- Per-query metric value.
- Metric eligibility status.

Undefined metric values are explicitly distinguished from valid zero-valued results.

Aggregated results report the macro mean and the number of eligible queries.

Additional distribution statistics, including medians and quantiles, may be computed for targeted diagnostic analyses without repeating model inference.

Per-query results also support subsequent query-level error analysis, subgroup evaluation, and statistical uncertainty estimation.

## 7. Experimental Design

### 7.1. Experimental Objectives

The experimental design aims to develop and evaluate an effective multi-stage product search system by progressively introducing lexical retrieval, semantic retrieval, supervised domain adaptation, hybrid retrieval, and reranking.

The experiments address the following research questions:

- How does product representation affect retrieval effectiveness?
- How do lexical and semantic retrieval methods compare under controlled and independently optimized configurations?
- Can supervised domain adaptation improve pretrained retrieval and ranking models?
- How does the amount and diversity of training data affect retrieval quality?
- Can external product search datasets improve generalization to the target catalog?
- To what extent do sparse and dense retrieval provide complementary relevance signals?
- How much additional effectiveness can reranking provide?
- Which pipeline configuration offers the most favorable effectiveness–efficiency trade-off?

All model development and configuration selection are performed using the development splits. The held-out test split is reserved for final evaluation.

### 7.2. Sparse Retrieval

The sparse retrieval experiments establish a strong lexical baseline and investigate the contribution of product representation and field-aware scoring.

| ID | Experiment | Objective |
|---|---|---|
| E1.1 | Initial BM25 baseline | Establish a reproducible reference configuration |
| E1.2 | Product field contribution | Evaluate individual fields, field combinations, and field ablations |
| E1.3 | Text preprocessing | Evaluate tokenization, normalization, stemming, and preservation of product-specific information |
| E1.4 | Weighted Field BM25 | Investigate weighted combinations of field-specific BM25 scores |
| E1.5 | BM25F | Evaluate field-aware term frequency aggregation and normalization |
| E1.6 | Hyperparameter optimization | Optimize promising lexical retrieval configurations |

Product representation experiments consider product names, descriptions, structured features, product classes, and category hierarchies.

Preprocessing experiments account for numerical expressions, measurement units, identifiers, compound terms, and other product-specific lexical information.

Additional lexical methods, including TF-IDF, BM25L, and BM25+, may be evaluated if justified by baseline results.

The E1 identifiers above describe the original scope. The execution order is specified in §7.10 and the sparse protocol.

### 7.3. Pretrained Dense Retrieval

Dense retrieval experiments investigate the effectiveness of pretrained bi-encoders without supervised adaptation to WANDS.

| ID | Experiment | Objective |
|---|---|---|
| E2.1 | Pretrained model comparison | Compare selected embedding models |
| E2.2 | Controlled sparse–dense comparison | Compare retrieval methods using the same underlying product information |
| E2.3 | Product representation | Evaluate field composition, serialization, and input length |
| E2.4 | Optimized sparse–dense comparison | Compare independently optimized retrieval configurations |

Exact similarity search is used as the initial dense retrieval reference to avoid introducing approximation errors from approximate nearest-neighbor indexing.

Approximate indexing may subsequently be investigated as a computational optimization.

### 7.4. Supervised Dense Retrieval

The R4 protocol specifies the graded pairwise objective, matched train-only packs, completed five-way validation comparison and preliminary dense shortlist. [R4 supervised bi-encoder protocol](experiments/03_dense_retrieval.md#13-r4-supervised-bi-encoder-protocol)

Supervised retrieval experiments investigate whether relevance judgments from the target domain improve pretrained bi-encoders.

| ID | Experiment | Objective |
|---|---|---|
| E3.1 | WANDS fine-tuning | Measure the effect of target-domain supervision |
| E3.2 | Positive example construction | Investigate the use of Exact and Partial judgments |
| E3.3 | Negative sampling | Compare negative example construction strategies |
| E3.4 | Hard negative mining | Evaluate the contribution of challenging negative examples |
| E3.5 | Graded relevance supervision | Investigate training approaches that distinguish relevance levels |

Training data construction must account for incomplete relevance judgments, potential false negatives, and differences in annotation density across queries.

Specific objectives, sampling strategies, and loss functions are defined in the corresponding experiment protocol.

### 7.5. Training Data Scaling and Cross-domain Transfer

#### 7.5.1. Training Data Scaling

A learning curve experiment investigates the relationship between the number of supervised training queries and retrieval effectiveness.

Nested subsets containing approximately 25%, 50%, 75%, and 100% of the training query groups are constructed.

All configurations are evaluated on the same validation split.

The number of training pairs, sampling strategy, and optimization budget are controlled where feasible and explicitly reported.

The experiment is conducted using a selected supervised bi-encoder configuration.

#### 7.5.2. Cross-domain Transfer Learning

Cross-domain transfer experiments investigate whether supervision from an external product search dataset improves retrieval effectiveness on WANDS.

Amazon ESCI is the planned external dataset.

The following training configurations are considered:

| Configuration | Training sequence |
|---|---|
| A | Pretrained model without additional supervision |
| B | Pretrained model → WANDS |
| C | Pretrained model → ESCI |
| D | Pretrained model → ESCI → WANDS |

All configurations are evaluated on the target WANDS catalog and validation queries.

Dataset compatibility, relevance label mapping, training data volume, and computational budget are addressed in a dedicated experiment protocol.

Differences in training exposure and optimization budget must be considered when interpreting transfer learning results.

### 7.6. Hybrid Retrieval

Hybrid retrieval experiments investigate whether lexical and semantic retrieval provide complementary relevance signals.

| ID | Experiment | Objective |
|---|---|---|
| E5.1 | Retrieval complementarity | Analyze candidate overlap and uniquely retrieved relevant products |
| E5.2 | Reciprocal Rank Fusion | Combine retrieval results using ranking positions |
| E5.3 | Weighted Score Fusion | Combine normalized retrieval scores |
| E5.4 | Fusion optimization | Optimize fusion parameters and source retrieval depths |

Hybrid configurations are compared with their individual retrieval components.

The [hybrid retrieval protocol](experiments/04_hybrid_retrieval.md) specifies the initial validation grid, benchmarking and shortlisting. Deferred fusion extensions are tracked in the [backlog](experiment_backlog.md#5-hybrid-retrieval).

### 7.7. Reranking

R5 completed retrieval selection on validation. R6 receives the four frozen providers at budgets 50 and 100. For each provider and budget, preserve query IDs, candidate membership and the no-reranking control, including shorter lists and unjudged candidates. Keep the held-out split reserved for final evaluation. [Frozen retrieval handoff](experiments/06_retrieval_results.md#r5-closeout-and-r6-validation-handoff) · [Reduced R6 protocol](experiments/07_cross_encoder_reranking.md)

R6 quality experiments are closed. The initial retrieval–reranker fusion grid reached 0.7621 validation Full NDCG@10. Its Ettin 150M/400M extension raised the best result to 0.7662. The frozen best-quality pipeline uses `h2_l500_a50_rrf_k60`, budget 100, CE-R7 Ettin 400M revision `5dca36282a5d85f368d2544002513a29159b4c9e`, Q0, F5/R1, 256 tokens, and weighted RRF (k=60, CE weight 0.4). Comparable end-to-end CPU benchmarking under §§8.4 and 10 remains pending for efficiency selection. The frozen pretrained pipeline requires no supervised refit. Existing split, metric, eligibility and final test isolation rules apply. [Quality lock and artifact provenance](experiments/07_cross_encoder_reranking.md#17-quality-lock-and-held-out-handoff)

Reranking experiments evaluate improvements in candidate ordering using pretrained and supervised relevance models.

| ID | Experiment | Objective |
|---|---|---|
| E6.1 | No-reranking baseline | Establish the original retrieval ranking |
| E6.2 | Pretrained cross-encoder | Evaluate pretrained relevance scoring |
| E6.3 | Fine-tuned cross-encoder | Measure the effect of target-domain supervision |

Reranking models are evaluated on identical candidate pools within each shortlisted retrieval configuration.

Both pool-normalized and full-reference ranking metrics are reported according to the evaluation protocol.

Feature-based Learning-to-Rank and cross-encoder distillation may be investigated as additional extensions.

### 7.8. End-to-End Pipeline Optimization

Shortlisted retrieval configurations are combined with the considered reranking models to evaluate complete search pipelines.

| ID | Experiment | Objective |
|---|---|---|
| E7.1 | Pipeline comparison | Compare retrieval and reranking combinations |
| E7.2 | Candidate pool size | Investigate the effect of reranking depth |
| E7.3 | Oracle reranking | Quantify retrieval limitations and remaining ranking potential |
| E7.4 | Effectiveness–efficiency analysis | Identify practically favorable pipeline configurations |

Each shortlisted retrieval configuration retains a corresponding no-reranking baseline.

Final pipeline selection is based on validation effectiveness and computational efficiency rather than isolated retrieval or reranking performance.

### 7.9. Robustness and Catalog Evolution

Additional diagnostic experiments investigate model behavior beyond aggregate effectiveness metrics.

These include:

- Query-level error analysis.
- Performance across query characteristics and relevance distributions.
- Robustness to intent-preserving query transformations.
- Incremental catalog indexing and product insertion without mandatory model retraining.

Robustness experiments are reported separately from the primary evaluation benchmark.

Catalog insertion experiments evaluate engineering feasibility and computational cost. They do not establish cold-product generalization.

A dedicated product-holdout evaluation may be conducted as an optional extension. Temporal catalog drift is outside the scope of the primary benchmark because the required catalog history is unavailable.

### 7.10. Experimental Scope and Execution

The experimental scope includes the following directions. The current execution order and deferred work are identified below.

- Standard and field-aware BM25 retrieval.
- Query understanding and category-aware search across sparse, dense, hybrid and reranking stages.
- Pretrained and supervised dense retrieval.
- Negative sampling and hard negative mining.
- Training data scaling.
- Cross-domain transfer learning.
- Hybrid retrieval.
- Pretrained and supervised cross-encoder reranking.
- End-to-end effectiveness and computational evaluation.
- Query-level diagnostic analysis.

Additional experiments are conducted when justified by observed results and available computational resources.

The experiments follow a progressive development strategy. Each stage establishes a reproducible reference before introducing additional complexity.

Detailed model configurations, preprocessing rules, training objectives, hyperparameter search spaces, and implementation choices are specified in dedicated experiment protocols before the corresponding experiments are executed.

Local CPU resources are used for development and suitable retrieval experiments. External GPU resources may be used for neural model training, embedding generation, and computationally intensive inference.

Hardware-dependent measurements are interpreted according to the computational evaluation protocol.

#### Validation-driven execution amendment (2026-12-03)

The original sparse scope and E1 experiment identifiers remain in §7.2. After reviewing S2, the project adds [Query Understanding and Category-aware Search](experiments/02_category_aware_search.md) as a core cross-stage direction. Descriptions consistently improved the tested sparse contrasts, and catalog categories showed promising effects. An early controlled Q1 comparison will test whether a supplied query-side category adds value beyond catalog fields. These validation-driven changes were introduced after S2. They preserve the relevance definitions, evaluation criteria and held-out restrictions.

The earlier plan placed Q1 after S1 and S2 (including F7 and representation selection), followed by S3, S4, S5–S6, Q2–Q4 and S7. Q1 may inform later development. Category prediction and class compatibility remain conceptually independent of individual models. The corresponding dense, hybrid and reranking applications are planned research directions. [Sparse protocol](experiments/01_sparse_retrieval.md#9-experimental-sequence)

#### Pipeline-first execution amendment (2026-12-03, after P3)

The earlier plan placed extensive sparse optimization before the complete pipeline. After S1, S2, Q1 and the individual P1–P3 experiments, the revised plan prioritizes building a complete search system and measuring the marginal contribution of sparse optimizations to that system. Existing experiment IDs, decisions at the time, outputs and evaluation rules are preserved.

1. Complete reduced P5 on the fixed validation split, including the targeted transfer check.
2. Establish provisional sparse baselines.
3. Develop pretrained dense retrieval and then perform domain adaptation.
4. Develop hybrid retrieval.
5. Develop reranking.
6. Run targeted optimizations that address observed system limitations.
7. Lock the best-quality and efficiency-oriented configurations, perform the prescribed final refit where applicable, and evaluate on the held-out split.

Targeted optimizations may move earlier when intermediate results justify them. Use limited comparisons tied to a specific limitation and avoid exhaustive factorial searches. P4 and S7 are deferred. S4, S5 and S6 are high-priority deferred sparse experiments. Q2 is a high-priority candidate after a dense baseline is available. Reconsider Q3 and Q4 across dense, hybrid and ranking architectures. Deferred work is optional and should be justified by observed limitations, expected system-level improvements and available time. Sparse baselines remain provisional until final lock. Fixed data splits, evaluation definitions and held-out isolation continue to apply. [Sparse protocol](experiments/01_sparse_retrieval.md#9-experimental-sequence) · [Category-aware protocol](experiments/02_category_aware_search.md)

#### End-to-end execution amendment (2026-12-05)

This amendment supersedes the earlier execution order that placed domain adaptation before hybrid retrieval. Initial sparse and pretrained dense validation experiments are complete. Train retrieval artifacts have been prepared and remain available for supervised work.

1. Evaluate [hybrid retrieval](experiments/04_hybrid_retrieval.md) and shortlist hybrid and individual retrievers.
2. Evaluate pretrained cross-encoder reranking on fixed pools, starting at 50 candidates, with no-reranking references.
3. Build a working end-to-end search pipeline and demo.
4. Evaluate targeted supervised improvements where validation evidence identifies a pipeline limitation.
5. Lock the best-quality and efficiency-oriented configurations, perform the prescribed final refit where applicable, and evaluate on the held-out split.

Supervised bi-encoder experiments, negative sampling and hard negative mining, the training query-group learning curve and cross-domain pretraining remain deferred. Their experiment definitions and identifiers remain in §§7.4–7.5. Further fusion and retrieval efficiency work follows the [backlog revisit conditions](experiment_backlog.md). Existing splits, eligibility, metrics and selection procedures continue to apply.

#### Retrieval refinement roadmap amendment (2026-12-07)

This amendment supersedes the earlier execution order. Historical decisions, experiment IDs, rankings and results remain part of the record. The frozen split, full catalog, relevance definitions, metric eligibility, CPU reference environment and final evaluation procedure continue to apply. Detailed decisions for later stages require their dedicated protocols.

| Stage | Required work | Conditional work |
|---|---|---|
| R1 · Targeted retrieval error analysis | Completed on frozen validation. Use the existing findings and saved artifacts. | — |
| R2 · Sparse refinement | Completed P5b category-free BM25, separate class and hierarchy ablation, bounded preprocessing fusion, S4 standard BM25 tuning and S5 Weighted Field BM25. | S6 BM25F and preprocessing changes justified by observed failures. |
| R3 · Dense representation | Complete the actual-tokenizer length, truncation and field-retention audit. Compare targeted serialization and field-order refinements and fixed-weight field-wise embeddings. Retain a strong category-free representation and bound new full-catalog encodings. | Attribute filtering, deduplication, grouping, field budgets and further audit-driven variants. |
| R4 · Supervised bi-encoder adaptation | Complete. The five-way validation comparison shortlists D3, B3 and B2-FP16 for subsequent hybrid experiments. | Epoch-one evaluation, further training, alternative losses, query-group learning curves, cross-domain transfer and other adaptation strategies. |
| R5 · Hybrid refinement | Complete. The Q0 grid, top-50 CPU measurements and four-provider validation handoff cover both catalog branches and historical and standalone candidates. | Q1–Q4, query category prediction and completion of the top-100 CPU series. |
| R6 · Cross-encoder reranking | Follow the [quality-first protocol](experiments/07_cross_encoder_reranking.md), with completed pretrained, supervised, offline fusion and scaling comparisons and a frozen best-quality pipeline. | [Deferred variants](experiment_backlog.md#r6-cross-encoder-follow-ups). |
| R7 · Final pipeline evaluation | Compare end-to-end systems and computational costs, lock final configurations, perform the prescribed supervised refit and evaluate on the held-out split. | — |

R4 uses train-only evidence for labels and mining. Partial and Unjudged pairs have distinct semantics and are never automatically treated as confirmed negatives. The pretrained and supervised comparisons reuse the same representation and checkpoint where the comparison isolates adaptation.

Use three information settings. **Category-free** uses raw query text, product name, description and structured features. **Catalog category-aware** also uses product class and/or category hierarchy, with raw query text. **Query category-assisted** uses raw query text plus the supplied WANDS `query_class` prediction, with optional catalog category fields. Hierarchy derives from assigned product class in the intended pipeline. Class-only and hierarchy-only are controlled representation ablations with the same classification dependency. Report offline product classification, hierarchy construction, online query classification, and retrieval and ranking costs separately. The supplied WANDS categories provide no measurement of the original classifiers' quality or cost. Category-related judgment pooling caveats still apply. [Category-aware protocol](experiments/02_category_aware_search.md)

[R1 error analysis](../notebooks/05_retrieval_error_analysis.ipynb) · [R2 sparse protocol and S4/S5 results](experiments/01_sparse_retrieval.md#13-s4-and-s5-optimization) · [R3 dense protocol](experiments/03_dense_retrieval.md) · [R5 hybrid protocol](experiments/04_hybrid_retrieval.md)

## 8. Model Selection

### 8.1. Selection Principles

Model selection is performed exclusively using the development splits.

The selection process consists of four stages:

1. Configuration selection within individual retrieval methods.
2. Retrieval configuration shortlisting.
3. End-to-end pipeline selection.
4. Final refitting and held-out evaluation.

The held-out test split is not used for hyperparameter optimization, configuration selection, candidate pool size selection, or pipeline selection.

### 8.2. Retrieval Configuration Selection

Strict R-cap@50 is the primary effectiveness metric for retrieval configuration selection.

Strict Recall@50, broad relevance metrics, Oracle NDCG, and computational measurements provide complementary information about retrieval behavior.

Configuration selection considers both effectiveness and computational efficiency.

Multiple promising configurations may be retained when they exhibit different effectiveness–efficiency trade-offs or complementary retrieval behavior.

Small observed metric differences are not automatically interpreted as evidence of model superiority.

### 8.3. Retriever Shortlisting

A limited set of promising retrieval configurations is selected for subsequent reranking experiments.

Shortlisting consists of three steps:

1. Identify promising configurations within individual retrieval methods.
2. Perform a global Pareto analysis across the retained configurations.
3. Construct a computationally manageable shortlist for end-to-end evaluation.

The primary Pareto criteria are:

- Strict R-cap@50 — maximization.
- Oracle NDCG@10 — maximization.
- Retrieval latency — minimization.

Oracle NDCG comparisons are performed at equivalent candidate pool sizes. Latency measurements are compared under equivalent computational conditions.

Strict Recall, broad relevance metrics, and candidate complementarity provide additional diagnostic information.

Representation of every retrieval family is not mandatory. Configurations may be excluded when they provide no meaningful advantage over alternative methods.

Pareto dominance is not treated as sufficient evidence of inferior end-to-end performance. Additional configurations may be retained when their candidate composition or retrieval behavior suggests potential benefits for subsequent reranking.

The target shortlist size is approximately three to five retrieval configurations. This range represents a computational planning guideline rather than a strict constraint.

### 8.4. End-to-End Pipeline Selection

Evaluate selected combinations of shortlisted retrievers, rerankers and candidate pool sizes under the bounded comparison design in §4.2.

Each retrieval configuration retains its corresponding no-reranking baseline.

Final pipeline selection is based on full-reference validation NDCG@10 and computational efficiency.

Two final pipeline configurations are selected.

#### Best-quality Pipeline

The best-quality pipeline is the configuration achieving the highest validation NDCG@10 among the evaluated end-to-end configurations.

In the case of identical effectiveness, the more computationally efficient configuration is preferred.

#### Efficiency-oriented Pipeline

The efficiency-oriented pipeline minimizes median end-to-end query latency while maintaining effectiveness within a predefined absolute tolerance of the best-quality pipeline.

A configuration is eligible if:

NDCG@10(candidate) ≥ NDCG@10(best) − δ

The initial quality tolerance is:

δ = 0.02

This tolerance represents an engineering assumption rather than an empirically established user utility threshold.

Sensitivity analysis is performed using the following alternative tolerances:

- δ = 0.01
- δ = 0.02
- δ = 0.03

Latency comparisons are performed within the same reference hardware environment.

Tail latency, memory requirements, and deployment feasibility are reported as complementary computational characteristics.

The absence of a statistically significant effectiveness difference is not interpreted as evidence of model equivalence.

The best-quality and efficiency-oriented selection procedures may identify the same configuration.

### 8.5. Final Refit

After pipeline selection, the selected configurations are frozen.

The following components are fixed before final evaluation:

- Model architectures and checkpoints.
- Product representation and preprocessing.
- Hyperparameters.
- Training data construction and sampling strategies.
- Training schedules.
- Retrieval and fusion parameters.
- Candidate pool sizes.
- Reranking configurations.

Supervised models are refitted using the combined training and validation splits, comprising 385 queries from 381 query groups.

Training schedules are determined during development. The held-out test split is not used for early stopping or checkpoint selection.

Catalog representations and indexes are rebuilt where required by the refitted models.

### 8.6. Final Evaluation

Both selected pipelines are evaluated on the fixed held-out test split containing 95 queries.

Final evaluation reports retrieval effectiveness, end-to-end ranking effectiveness, computational efficiency, and statistical uncertainty according to the corresponding evaluation protocols.

Test results are not used to revise pipeline selection or optimize model configurations.

### 8.7. Protocol Amendments

Experimental decisions may be refined during development when justified by implementation constraints, computational limitations, or methodological findings.

Protocol amendments must document:

- The original decision.
- The revised decision.
- The motivation for the change.
- The experimental stage at which the change was introduced.

Changes informed by development results are explicitly identified as adaptive decisions.

The held-out test split remains excluded from the amendment process.

Selection criteria and final configurations must be frozen before held-out evaluation.

## 9. Statistical Evaluation

### 9.1. Sources of Uncertainty

Statistical evaluation distinguishes between two primary sources of uncertainty:

- Query sampling variability for fixed model configurations.
- Training variability across independent random seeds.

These sources of uncertainty are evaluated separately.

Statistical conclusions are conditional on the available catalog, relevance judgments, and evaluated query distribution. They do not account for systematic annotation bias, incomplete relevance judgments, or potential differences between WANDS queries and real-world search traffic.

### 9.2. Bootstrap Confidence Intervals

Uncertainty in aggregated effectiveness metrics is estimated using nonparametric percentile bootstrap confidence intervals.

The bootstrap procedure uses:

- 10,000 resampling iterations.
- A 95% confidence level.
- Query groups as the resampling unit.
- Query-level macro averaging.
- A fixed and recorded random seed.

For each metric, bootstrap samples are constructed by sampling eligible query groups with replacement. All eligible queries belonging to a sampled group are included together.

The metric is recalculated for each bootstrap sample using query-level macro averaging.

Confidence interval boundaries are determined by the 2.5th and 97.5th percentiles of the bootstrap distribution.

Group-level resampling accounts for potential dependencies between equivalent queries without changing the primary aggregation method.

Because all test query groups are singletons, group-level and query-level bootstrap procedures are equivalent on the held-out test split.

### 9.3. Paired Model Comparisons

Models evaluated on identical eligible query sets are compared using paired per-query metric differences.

For configurations A and B:

d(q) = M_B(q) − M_A(q)

The primary effect size is the absolute difference between their macro-averaged metric values.

Paired bootstrap confidence intervals are constructed by applying identical group-level resampling to both configurations.

Model comparisons report:

- Individual aggregate metric values.
- Absolute metric difference.
- A 95% paired bootstrap confidence interval.
- Number of eligible queries and query groups.

Relative improvements may be reported as complementary descriptive statistics when the reference metric is nonzero.

Confidence intervals containing zero are not interpreted as evidence of model equivalence.

Statistical conclusions are based on paired differences rather than the overlap of individual model confidence intervals.

### 9.4. Statistical Hypothesis Testing

Selected confirmatory comparisons are evaluated using paired permutation tests.

The test statistic is the difference between query-level macro-averaged metric values.

The permutation procedure uses:

- 10,000 random permutations.
- A two-sided alternative.
- A significance level of 0.05.
- A fixed and recorded random seed.

Model assignments are exchanged jointly within each query group to preserve dependencies between equivalent queries.

The validity of the permutation test relies on exchangeability under the null hypothesis.

Monte Carlo p-values are calculated using a correction that prevents zero-valued estimates:

p = (b + 1) / (B + 1)

where b is the number of sampled permutations producing a test statistic at least as extreme as the observed statistic, and B is the total number of sampled permutations.

Statistical significance is interpreted together with effect size, confidence intervals, and practical relevance.

### 9.5. Exploratory and Confirmatory Analysis

Validation experiments are primarily exploratory and support model development, hyperparameter optimization, and configuration selection.

Validation confidence intervals and statistical comparisons are interpreted descriptively because configurations may be selected adaptively using the same validation data.

Confirmatory analysis is restricted to a predefined set of comparisons on the held-out test split.

The compared configurations, metrics, and hypotheses are specified before inspecting test results.

When multiple confirmatory hypotheses are tested, Holm–Bonferroni correction is applied within the predefined hypothesis family to control the family-wise error rate.

Both unadjusted and adjusted p-values are reported.

Bootstrap confidence intervals are reported as individual 95% intervals unless a simultaneous confidence interval procedure is explicitly applied.

Additional exploratory comparisons are clearly distinguished from confirmatory findings.

### 9.6. Training Variability

Initial supervised experiments use a single fixed random seed to limit computational cost.

Selected promising supervised configurations may be evaluated using three independent training seeds, subject to computational feasibility.

Repeated training experiments report:

- Individual seed-level results.
- Mean effectiveness across seeds.
- Standard deviation across seeds.

Seed-level variability is interpreted as a diagnostic of training stability rather than a precise estimate of the underlying training distribution.

Training variability is reported separately from query sampling uncertainty.

Final refitting uses a predetermined training seed and training schedule. Seeds and checkpoints are not selected using held-out test results.

### 9.7. Statistical Analysis and Reproducibility

Per-query evaluation results are retained to support statistical analysis without repeated model inference.

Reusable statistical procedures are implemented as part of the evaluation module.

Extended statistical analysis may be conducted in a dedicated notebook, including:

- Per-query metric distributions.
- Bootstrap confidence intervals.
- Paired effect size analysis.
- Permutation tests.
- Multiple comparison correction.
- Training seed variability.
- Sensitivity to individual queries and query groups.

Additional statistical procedures may be introduced when justified by observed development results.

All methodological amendments are documented according to the protocol amendment rules and finalized before confirmatory test evaluation.

## 10. Computational Evaluation

### 10.1. Computational Cost Categories

Computational evaluation distinguishes between four categories of computational costs:

- **Training:** supervised model adaptation and optimization.
- **Index construction:** catalog preprocessing, product encoding, and search index construction.
- **Online inference:** processing individual search queries and generating ranked results.
- **Index maintenance:** catalog insertion, deletion, and product updates.

These costs are measured and reported separately because they occur at different stages of the system lifecycle.

Online inference efficiency is the primary computational consideration for pipeline selection.

### 10.2. Reference Hardware Environment

CPU inference is the primary deployment scenario and the reference environment for computational comparisons.

The local CPU environment is used for retrieval benchmarks and end-to-end inference evaluation wherever computationally feasible.

External GPU resources, such as Kaggle, may be used for:

- Supervised neural model training.
- Product embedding generation.
- Computationally intensive relevance scoring.
- Other offline neural computations.

GPU-based inference benchmarking is an optional extension and is not required for completion of the primary experimental scope.

Latency and memory measurements are compared only under equivalent hardware and software conditions.

Each benchmark records the relevant execution environment, including:

- CPU and GPU specifications.
- Available RAM and VRAM.
- Operating system.
- Library versions.
- Computational thread settings.
- Numerical precision.
- Batch sizes and inference settings.

Configurations that cannot be evaluated within the available hardware constraints are explicitly identified.

### 10.3. Online Inference Measurement

Online inference latency measures the elapsed time between receiving a raw textual query and producing the final ranked product list.

The measurement includes all applicable online operations:

- Query preprocessing and tokenization.
- Query encoding.
- Candidate retrieval.
- Retrieval result fusion.
- Reranker input construction and tokenization.
- Relevance scoring.
- Final ranking and result construction.

Both component-level and end-to-end latency may be measured to identify computational bottlenecks.

Online latency excludes offline operations, including:

- Model loading.
- Catalog preprocessing.
- Product embedding generation.
- Index construction.
- Evaluation metric computation.
- Relevance judgment access.
- Experimental result persistence.

Models and indexes are assumed to be loaded before online inference begins.

Startup latency may be measured separately.

Precomputed catalog representations are permitted when they constitute part of the deployed retrieval architecture.

Cached query embeddings, retrieval results, and reranker scores for benchmark queries must not be used during online latency measurements.

### 10.4. Latency Benchmarking Procedure

Latency is measured using a high-resolution monotonic wall-clock timer.

The initial benchmarking procedure consists of:

- 10 warm-up queries.
- Five complete passes over the benchmark query set.
- Reproducibly shuffled query order.
- Single-query processing.
- Loaded models and search indexes.

Warm-up measurements are excluded from reported latency statistics.

The primary latency metrics are:

- **p50 latency:** median query processing time.
- **p95 latency:** 95th percentile of query processing time.

Mean latency may be reported as a complementary statistic.

Latency percentiles are calculated across all recorded query executions. Individual measurements are retained for further analysis.

Repeated measurements characterize execution-time variability and are not treated as additional independent queries for effectiveness evaluation.

Warm-up length and repetition count may be refined during development if required for stable measurements.

### 10.5. Neural Inference Conditions

Neural inference is performed in evaluation mode with gradient computation disabled.

The primary online benchmark processes one user query at a time.

Candidate-level batching within a single query is permitted, particularly for cross-encoder reranking.

Reranker batch size may be optimized independently and is recorded as part of the configuration.

If GPU inference benchmarks are conducted, asynchronous device operations must be synchronized appropriately to ensure valid wall-clock measurements.

Required host-to-device and device-to-host transfers are included in end-to-end latency.

Multi-query throughput evaluation is optional. Concurrent-user load testing is outside the primary experimental scope.

### 10.6. Memory and Storage Evaluation

Computational evaluation considers both persistent storage requirements and runtime memory consumption.

The following characteristics are reported where applicable:

- Serialized index size.
- Model checkpoint size.
- Resident RAM after model and index loading.
- Peak RAM during execution.
- Peak GPU memory consumption.
- Total deployment artifact size.

CPU memory consumption is measured using process-level memory statistics, such as Resident Set Size (RSS).

Peak memory measurements obtained through periodic sampling are treated as estimates of actual peak consumption.

GPU memory statistics distinguish between allocated and reserved framework memory where applicable.

Configurations should be evaluated in isolated processes when feasible to reduce interference from previous experiments.

### 10.7. Offline Computational Costs

Offline computational measurements are reported separately from online inference.

For sparse retrieval, the relevant characteristics include:

- Catalog preprocessing time.
- Index construction time.
- Index storage requirements.

For dense retrieval, the relevant characteristics include:

- Product encoding time.
- Index construction time.
- Embedding and index storage requirements.

For supervised neural models, the relevant characteristics include:

- Training wall-clock time.
- Number of optimization steps.
- Number of training examples processed.
- Peak training memory consumption.
- Training hardware and numerical precision.

Cross-domain transfer experiments report computational costs for individual training stages and the complete training sequence.

Catalog update costs may be evaluated separately as part of catalog evolution experiments.

### 10.8. Effectiveness–Efficiency Trade-off

Retrieval configurations are compared using effectiveness and computational efficiency measurements.

The primary retrieval trade-off analysis considers Strict R-cap@50 and retrieval latency, complemented by Oracle NDCG and other retrieval diagnostics.

End-to-end configurations are compared using full-reference NDCG@10 and end-to-end latency.

Pareto analysis is used to identify configurations offering favorable effectiveness–efficiency trade-offs.

The best-quality pipeline is selected independently of its target inference device, according to the effectiveness-based selection procedure.

The efficiency-oriented pipeline is selected for CPU deployment.

Among CPU-feasible configurations satisfying the predefined quality tolerance relative to the best-quality pipeline, the configuration with the lowest median end-to-end CPU latency is selected.

If no CPU-feasible configuration satisfies the predefined tolerance, this limitation is explicitly reported. The fastest qualifying configuration must not be identified by silently relaxing the quality requirement.

Alternative quality tolerances are investigated through the predefined sensitivity analysis.

GPU-specific effectiveness–efficiency analysis may be conducted as an optional extension.

### 10.9. Benchmarking Scope

Computational evaluation is divided into two levels.

**Lightweight benchmarking** supports initial model development and configuration screening. It provides preliminary latency estimates, storage measurements, and relevant offline computational costs.

**Full benchmarking** is performed for configurations considered in global retrieval shortlisting and final pipeline selection.

The [unified CPU retrieval benchmarking protocol](experiments/05_retrieval_benchmarking.md) defines the validation shortlist and the comparable top-50 online workload for sparse, dense, and hybrid retrieval. Its retrieval Pareto frontier uses Strict R-cap@50 and independently measured end-to-end retrieval p95. The final pipeline selection procedure continues to use §8.4.

Full benchmarking includes:

- Repeated latency measurements.
- p50 and p95 latency.
- Runtime memory consumption.
- Storage requirements.
- Relevant offline computational costs.
- Recorded hardware and software conditions.

Final selected pipelines are evaluated using the full benchmarking procedure.

This staged approach limits computational overhead while maintaining comparable measurements for consequential model selection decisions.

### 10.10. Reproducibility and Limitations

Benchmark configurations, execution conditions, and individual computational measurements are retained for reproducibility.

Hardware-dependent measurements are interpreted within their recorded execution environment and are not assumed to generalize directly to production infrastructure.

Computational results obtained on different devices are reported separately rather than combined into a single latency ranking.

Benchmarking procedures may be refined during development according to the protocol amendment rules.

The primary computational evaluation does not aim to reproduce distributed production infrastructure, concurrent-user workloads, or commercial serving costs.

### Optional Experiment: Training Data Scaling

Investigate the sensitivity of supervised retrieval performance to the number of available training query groups.

Train a selected bi-encoder configuration on nested subsets containing approximately 25%, 50%, 75%, and 100% of the training query groups.

Evaluate all configurations on the same validation set. Keep the product catalog, model architecture, product representation, and evaluation protocol fixed.

Control and report the number of training pairs, sampling strategy, and optimization budget to distinguish the effects of query diversity from those of training volume.

The experiment aims to assess data efficiency, identify potential performance saturation, and motivate additional cross-domain training if necessary.

The experiment must not influence the fixed test split.