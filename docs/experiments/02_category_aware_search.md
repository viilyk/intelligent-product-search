# Query Understanding and Category-aware Search

## 1. Scope and motivation

This protocol establishes a core cross-stage research direction following the validation-driven S2 review. Q1 was completed with BM25. Category prediction and class compatibility are reusable research components whose inputs and outputs should remain conceptually independent of a particular retrieval model. The methods below are planned experiments.

- **Sparse retrieval.** Query expansion, weighted category terms and explicit class compatibility scoring.
- **Dense retrieval.** Category-augmented inputs, separate query and category embeddings, category-aware training and negative sampling.
- **Hybrid retrieval.** Category-aware retrieval signals and score fusion.
- **Reranking.** Category-augmented cross-encoder inputs and explicit or learned compatibility features.

The saved data audit found an exact match between the supplied query class and at least one product class for 73.96% of Exact rows (17,440/23,580), 54.37% of Partial rows (72,657/133,642) and 5.11% of Irrelevant rows (2,887/56,551). These historical figures condition on the relevance label and non-missing class fields. The audit collapsed duplicate query–product–label triples and preceded the EDA removal of conflicting pairs. After splitting multi-valued class strings, 183 of 188 query classes appeared in the catalog. These are aggregate audit observations. A dedicated train-only coverage analysis must precede any learned compatibility estimator. [Data audit, §7.4.3](../../notebooks/01_data_audit.ipynb)

EDA found 98 singleton query classes and 160 of 188 classes with fewer than five queries. Query groups further limit the number of independent observations. Exact class matches miss some relevant products and occur among some irrelevant products, motivating soft signals and fallback behavior. [EDA, query characteristics and findings](../../notebooks/02_eda.ipynb)

The WANDS authors used a proprietary query classifier during iterative mining to add candidates belonging to the predicted class. This may favor category-aligned pairs in the judged pool. Product class and hierarchy are available catalog metadata, and the documentation leaves their exact assignment provenance unverified. Pooling bias is a potential evaluation limitation. The evidence does not establish data leakage. [WANDS paper, §4.3](https://vprover.floc-conference.org/publications/preprint/j2D4/open#page=9)

## 2. Evaluation settings

| Setting | Inputs |
|---|---|
| Category-free | Raw query text and product name, description and structured features. No explicit product class, hierarchy or query class. |
| Catalog category-aware | Raw query text and product text with optional class and/or hierarchy. |
| Query category-assisted | Raw query text and supplied WANDS `query_class` prediction, with optional catalog category fields. |

Q0 denotes raw queries in either of the first two settings. In the intended system the hierarchy is constructed from assigned product class. Class-only and hierarchy-only runs are controlled ablations of the representation and both depend on product classification. Report offline product classification, hierarchy construction, online query classification, and retrieval and ranking costs separately. The supplied WANDS labels and predictions provide neither classifier-quality nor classifier-cost measurements for the original systems. The judgment pooling caveat above applies to all comparisons.

Full-catalog candidate generation can recover products outside the original candidate pool. Fixed-pool reranking can reorder candidates in its input pool. Keep the two evaluations distinct and use the existing metrics for each.

## 3. Experiment plan

| ID | Experiment | Planned comparison |
|---|---|---|
| Q0 | Original query | Use unmodified query text with the same representation and retrieval settings as the corresponding category-assisted run. Use the existing query-only runs as references where settings match. |
| Q1 | Category query expansion | Concatenate the supplied `query_class` to the raw query, then apply existing P0 and binary BM25 term weighting. Missing classes fall back to the original query and remain eligible under the existing rules. Start with F4, F7 and F6-V at their saved settings. Compare each with its own Q0. |
| Q2 | Weighted category query expansion | Vary the weights of added category terms while preserving the original query term weights. Define overlap handling so a term already in the query gains no unintended extra weight. |
| Q3 | Explicit class compatibility | Compare exact class match, lexical similarity and semantic similarity between query and product class names. Start with soft score adjustments and keep the full catalog eligible. |
| Q4 | Learned class compatibility | Estimate directional query-class to product-class compatibility from training judgments. Compare targets such as Exact probability, Exact-or-Partial probability and expected graded relevance. Consider query-balanced and query-group-balanced aggregation, smoothing and backoff for rare or unseen pairs, and semantic priors. |

Q1 is a completed early controlled experiment. Its validation results may inform later development. The original plan placed Q2–Q4 after S5–S6. In the pipeline-first roadmap, Q2 remains a high-priority targeted candidate once a dense baseline is available. Reconsider Q3 and Q4 across dense, hybrid and ranking architectures as candidate pools and system limitations become clearer. These deferred experiments are optional. Proceed when observed limitations, expected system-level benefits and available time justify a targeted comparison. Keep the existing evaluation settings and safeguards. [Current execution roadmap](../experimental_protocol.md#710-experimental-scope-and-execution)

Q4 measures directional empirical compatibility. Semantic similarity between class names is a separate signal and may be symmetric. Relevance probabilities estimated from WANDS are conditional on the judged candidate pool and lack catalog-wide calibration. Use a dedicated train-only coverage analysis before deciding the estimator, smoothing, backoff, multiple-class aggregation or score fusion.

### R5 transfer

After R4, transfer Q1 supplied-class expansion to selected improved sparse and dense retrievers and run bounded Q2 weighting comparisons in both families. Compare against matched Q0 references and report query category-assisted results separately. A standalone query classifier is optional. Q3 and Q4 remain conditional. Detailed sparse weighting and dense query representation choices remain open. [Roadmap amendment](../experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07)

## 4. Safeguards

- Keep the fixed group-aware train, validation and test splits. During development, estimate relevance-based compatibility from training judgments only. Use validation for all configuration and hyperparameter selection.
- If compatibility is used as a feature to train a supervised reranker, construct it out of fold within training data, keeping each query group intact. Estimate features for validation from training only. Account for dependence among judgments for the same query or query group.
- After configuration lock, use the predefined supervised refit on train plus validation. Reserve held-out judgments for the locked final evaluation.
- Preserve missing-class queries and products. Define explicit fallback behavior for missing and unseen classes and keep products with multiple class memberships. Q1 uses the raw-query fallback for missing classes. Later methods must document fallback and multi-class handling before execution.
- Keep the full catalog eligible in the initial candidate-generation experiments. Report query-only and category-assisted results separately, including judgment coverage. Preserve agreed relevance definitions, metric eligibility, primary metrics, query macro averaging, group-aware statistical procedures and held-out restrictions. [General experimental protocol](../experimental_protocol.md)

## 5. Practical query class prediction

Compare classes inferred from raw user text with the supplied WANDS prediction as a reference condition. Candidate approaches include lexical matching against catalog classes, embedding-based class retrieval, retrieval-based classification with pseudo-relevance feedback, zero-shot classification and LLM-based classification. Report downstream effectiveness, prediction coverage, fallback behavior and computational cost. Use group-aware development splits and account for rare classes and the small number of independent queries. The supplied WANDS prediction has no established oracle status. The prediction approach, confidence handling and exact evaluation design remain open. [Optional extensions](../experiment_backlog.md#4-query-understanding-and-category-aware-search)
