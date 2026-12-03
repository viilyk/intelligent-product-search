# Experiment Backlog

This document tracks optional experiments and research directions that are not part of the mandatory experimental protocol.

Experiments should be promoted to the active protocol based on baseline results, practical relevance, computational budget, and available time.

## 1. Product Representation

| ID | Experiment | Hypothesis | Target stage |
|---|---|---|---|
| REP-01 | Group repeated attribute keys into lists of values | Preserve attribute semantics while reducing redundant tokens | Dense retrieval, reranking |
| REP-02 | Deduplicate identical attribute pairs | Reduce redundant term frequencies and input length | Sparse, dense |
| REP-03 | Filter boilerplate and administrative attributes | Reduce noise and computational cost without sacrificing relevance | Dense, reranking |
| REP-04 | Normalize compound attribute keys | Improve lexical matching and semantic interpretability | Preprocessing |
| REP-05 | Class-aware attribute selection | Retain attributes that are informative for a particular product class | Dense, reranking |
| REP-06 | Query-aware attribute selection | Reduce cross-encoder input length while preserving query-relevant information | Reranking |
| REP-07 | Explicit key–value token binding | Improve matching of attribute-specific constraints | Sparse retrieval |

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

Experiments already specified in the active protocol retain their original status. Their inclusion here does not make them optional.

## 3. Neural Inference Efficiency

| ID | Experiment | Hypothesis | Target stage |
|---|---|---|---|
| EFF-01 | Maximum input sequence length | Identify the quality–latency trade-off associated with truncation | Dense, reranking |
| EFF-02 | Inference batch size | Improve throughput under CPU and memory constraints | Dense, reranking |
| EFF-03 | Model quantization | Reduce inference cost and memory consumption with acceptable quality degradation | Dense, reranking |

## 4. Query Understanding and Category-aware Search

The [active protocol](experiments/02_category_aware_search.md) defines the core Q0–Q4 experiments. The former sparse CAT notes are retained here as optional methodological extensions. Use train-only evidence for learned class signals and validation for comparison.

| ID | Open research idea |
|---|---|
| CAT-01 | Compare judgment-, query- and query-group-balanced compatibility estimates. Examine sensitivity to a small number of heavily judged queries and report support in distinct training groups. |
| CAT-02 | Compare global, class-specific and hierarchy-level priors for rarely judged or unseen pairs. Check whether backoff across catalog hierarchy levels improves coverage while preserving distinctions among nearby classes. |
| CAT-03 | Compare lexical and embedding similarities on class pairs absent from training judgments. Inspect errors where similar labels conceal incompatible product types. |
| CAT-04 | Combine directional, judgment-based estimates with semantic similarity. Compare a semantic prior with support-dependent score blending and document behavior for unseen pairs. |
| CAT-05 | Study top-k practical class predictions, confidence and abstention. Compare downstream quality and latency with raw-query fallback and the supplied WANDS prediction as separate conditions. |
| CAT-06 | On fixed candidate pools, compare category-augmented cross-encoder inputs with explicit compatibility features. Use group-aware out-of-fold features in training and measure the incremental online cost. |

## Experiment Selection Policy

Optional experiments should be prioritized when they:

- Address an observed limitation of an existing configuration.
- Offer a measurable quality or efficiency improvement.
- Can be evaluated using the established experimental protocol.
- Fit the available computational and development budget.

The held-out test split must not be used to prioritize backlog experiments.

No experiment in this backlog is mandatory unless explicitly included in the active experimental protocol.