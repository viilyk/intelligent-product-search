# Sparse Retrieval Experimental Protocol

## 1. Objective

The sparse retrieval experiments aim to establish a reproducible lexical baseline and investigate the effects of product representation, text preprocessing, field-aware scoring, and hyperparameter optimization.

All experiments follow the data splitting, relevance definitions, evaluation metrics, aggregation, model selection, statistical evaluation, and computational evaluation rules established in the general Experimental Protocol.

## 2. Implementation

BM25 is implemented from scratch using an inverted index and NumPy-based vectorized scoring.

The index stores:

- Term posting lists containing document identifiers and term frequencies.
- Document lengths and average document length.
- Document frequencies.
- Internal document identifier to product ID mapping.
- Catalog size.

Index statistics are computed over the complete product catalog.

Term frequency statistics are retained independently of BM25 hyperparameters to allow parameter optimization without repeated catalog tokenization.

Existing BM25 implementations may be used for correctness verification and computational comparison.

Advanced retrieval optimizations, such as WAND and Block-Max WAND, are outside the initial implementation scope.

## 3. Initial BM25 Configuration

Standard Okapi BM25 is used with positive Lucene-style IDF:

IDF(t) = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))

The initial configuration is:

| Parameter | Value |
|---|---|
| Product representation | Product name only |
| k1 | 1.2 |
| b | 0.75 |
| Query term weighting | Binary |
| IDF | Lucene-style |
| Preprocessing | Minimal |
| Catalog | Full catalog |
| Maximum retrieval depth | 500 |

Repeated query terms contribute only once to the document score.

## 4. Product Representation

The following field combinations are investigated:

| ID | Fields |
|---|---|
| F1 | Product name |
| F2 | Name + description |
| F3 | Name + features |
| F4 | Name + product class + category hierarchy |
| F5 | Name + description + features |
| F6 | All textual fields |

Individual field experiments and leave-one-field-out ablations may be conducted to clarify field contributions.

Missing textual fields contribute no tokens.

Customer feedback statistics are excluded from sparse document representations.

Structured product features are serialized using valid attribute information. Representations with and without attribute names are compared.

Query Class is not used as a mandatory retrieval filter.

### 4.1. Exploratory F7 Follow-up (2026-12-03)

The original S2 design remains F1–F6. F7 is a validation-driven exploratory amendment based on the saved S2 comparison. Adding descriptions improved Strict R-cap@50 in the tested contrasts. Class and hierarchy showed promising point estimates, while the incremental benefit of structured product features remained uncertain.

F7 concatenates product name, description, product class and category hierarchy in that order. It retains existing field serialization, P0, fixed BM25 parameters and validation settings. Compare F7 with F1, F2 and F4, and compare F6-V with F7 and F1. These comparisons are exploratory.

The WANDS authors used a proprietary query classification model during iterative candidate mining to predict a product class and gather items from that class for annotation. F7 treats product class and category hierarchy as available catalog metadata. The supplied query_class is excluded from retrieval. The available documentation does not establish the exact provenance of the product category assignments. Category-aware mining may affect which query–product pairs receive judgments and thereby introduce pooling bias. This is a potential evaluation limitation. The evidence does not establish data leakage. [Chen et al., WANDS, §4.3](https://vprover.floc-conference.org/publications/preprint/j2D4/open#page=9)

### 4.2. S2 Representation Selection (2026-12-03)

S2 representation selection is complete for subsequent sparse development. The four retained representations have provisional roles. Final sparse configuration selection and representation choices for dense retrieval remain open.

| Representation | Role | Strict R-cap@50 | Estimated retriever memory |
|---|---|---:|---:|
| F1 | Reference baseline | 0.507601 | 14.71 MiB |
| F4 | Lightweight candidate | 0.526417 | 16.59 MiB |
| F7 | Balanced candidate | 0.572093 | 42.84 MiB |
| F6-V | Best-quality candidate | 0.587637 | 61.40 MiB |

Adding descriptions raised the primary point estimate in the tested contrasts. Class and hierarchy showed promising gains at relatively low incremental cost in F4. The incremental benefit of adding features remains uncertain. Values-only exceeded keys-plus-values on the primary point estimate for F3, F5 and F6, with lower estimated retriever memory in each case.

F7 retains about 97.4% of F6-V's primary point estimate with about 30.2% less estimated retriever memory. The paired F6-V minus F7 difference is 0.015544 (95% group bootstrap CI [−0.010894, 0.047053]). This exploratory interval includes zero and does not establish equivalence. F7's latency comes from one run, and its recorded CPU field differs from the earlier runs. Retain all original results and configurations. [Saved validation analysis](../../notebooks/03_sparse_retrieval.ipynb)

## 5. Text Preprocessing

### 5.1. Initial Tokenizer

The initial preprocessing pipeline applies:

- Unicode NFC normalization.
- Lowercasing.
- Whitespace-based tokenization.
- Removal of boundary punctuation.
- Preservation of internal punctuation, numerical expressions, and product identifiers.

Empty tokens are discarded.

Stemming, lemmatization, and stop-word removal are disabled in the initial configuration.

The same tokenization rules are applied to queries and product text.

### 5.2. Preprocessing Experiments

| ID | Configuration |
|---|---|
| P0 | Minimal preprocessing |
| P1 | Compound token splitting |
| P2 | Protected Porter stemming |
| P3 | Stop-word removal |
| P4 | Numeric and unit normalization |
| P5 | Combination of promising transformations |

Preprocessing experiments account for product-specific terminology, measurement units, numerical expressions, identifiers, compound terms, and negation.

Protected stemming follows the principles established during exploratory data analysis.

Individual transformations are evaluated before combining promising preprocessing strategies.

Exact tokenization rules and feature serialization decisions are documented alongside their implementation.

### 5.3. P1 Compound Splitting on F6-V

Use the saved F6-V Q0 configuration as the common P0 control. Preserve the original query representation, BM25 settings, catalog, validation split, cutoffs and candidate pool sizes.

| Variant | ASCII hyphen | ASCII slash |
|---|---|---|
| P1a | Split | Preserve |
| P1b | Preserve and split | Preserve |
| P1c | Preserve | Preserve and split |
| P1d | Preserve and split | Preserve and split |

P0 remains unchanged. P1 acts on normalized P0 tokens and matches only complete forms of ASCII letter sequences joined by ASCII hyphens or by ASCII slashes. Numeric, mixed alphanumeric and mixed-separator forms are outside those patterns. When enabled, splitting deduplicates components within each token in first-occurrence order. Repetitions across separate original tokens remain. Preserve-and-split emits the original before its components.

The rule is syntactic, so alphabetic technical terms can match. P1 leaves typographic punctuation, apostrophes, periods and other internal separators for separate investigations. Numeric boundary information such as a removed leading decimal point, sign or unit mark can still be lost in P0. Recovery is deferred to P4. Compare the four variants on validation before selecting any preprocessing configuration.

### 5.4. P2 Protected Porter Stemming

Use F6-V Q0 with the existing validation, catalog, BM25 and evaluation settings. P2 applies NLTK 3.10.4 Porter stemming in `ORIGINAL_ALGORITHM` mode after P0. If combined with P1 later, split compounds before stemming the resulting tokens. The EDA retained-term list protects negation and constraint words, number words and units. Stem only ASCII alphabetic tokens outside that list. Preserve token count, order and repetitions. Numbers, mixed identifiers and punctuation-bearing tokens reaching the stemming stage are preserved. Purely alphabetic brands and identifiers may still change. P0 boundary changes remain for P4.

The production stemmer requires no NLTK language resource downloads. It may yield different stems from the SQLite FTS5 Porter sensitivity check in EDA, which also used a different tokenization context. The process-global LRU holds up to 65,536 token entries. Indexing and warm-up can populate it before timed retrieval. Cache state affects build and query timing, and current retriever memory estimates exclude the cache.

### 5.5. P3 Conservative Stop-word Removal

Use `s3_bm25_f6_v_p3` on F6-V Q0 with the existing validation, catalog, BM25 and evaluation settings. Enable `stopword_removal: {"method": "conservative"}`. Keep compound splitting and stemming disabled for this independent experiment.

The list is a heuristic drawn from selected articles, pronouns, possessives and forms of “be.” Subtract all `PROTECTED_TERMS`, including `a` and `am`, to leave 27 removable tokens. Preserve negations, numbers, units, conjunctions and relational prepositions. Filtering keeps the order and repetitions of retained tokens. An empty token list remains empty without fallback. Documents remain in the catalog and queries remain subject to the existing eligibility rules. Alphabetic catalog identifiers that match a removable token can be filtered.

For combinations, the order is P0, optional compound splitting, optional stop-word removal and optional stemming. The measured latency path uses the same tokenizer as retrieval.

### 5.6. S3 Execution Strategy

The earlier plan called for individual P1–P4 runs on F6-V Q0 followed by combinations and a transfer check. P1–P3 are complete. The pipeline-first amendment defers P4 and limits the initial P5 comparison to two configurations on F6-V Q0:

| Configuration | Hyphen | Slash | Stopword removal | Stemming |
|---|---|---|---|---|
| `s3_bm25_f6_v_p5a` | Split | Preserve | Disabled | Protected Porter |
| `s3_bm25_f6_v_p5b` | Split | Preserve | Conservative | Protected Porter |

Both retained the existing F6-V Q0 BM25 and validation settings. The completed comparison used standalone P2 and the saved controls.

**Provisional transfer decision.** Use P5b on F4 and F7. On F6-V, P5b had the highest observed Strict R-cap@50 (0.642985), with 3.23% fewer postings and 6.13% lower estimated retriever memory than P2. The paired P5b minus P2 gain was +0.009911 (exploratory 95% CI [−0.000884, 0.026114]). P5a had slightly higher full and pool-oracle NDCG point estimates. Keep P5a and standalone P2 as historical alternatives. Timing measurements come from single runs, historical P0 timing excludes query construction, and cache state can affect timing. Memory estimates exclude the stemming cache.

The [F4 P5b](../../configs/sparse/s3_bm25_f4_p5b.json) and [F7 P5b](../../configs/sparse/s3_bm25_f7_p5b.json) transfers are complete. On validation, P5b improved Strict R-cap@50 by +0.039231 for F4, +0.055623 for F7 and +0.055349 for F6-V versus each Q0 control. The exploratory paired group-bootstrap interval spans zero for F4 and sits above zero for F7 and F6-V. Separate intervals do not establish differences across representations.

The completed reduced P5 analysis closes the current sparse development stage. Use `s3_bm25_f6_v_p5b` as the **provisional best-quality** sparse baseline and `s3_bm25_f4_p5b` as the **provisional efficiency-oriented** sparse baseline. F6-V P5b leads the consolidated Q0 comparison on Strict R-cap@50 and Strict Recall@50. F4 P5b improves both metrics and pool-oracle NDCG over S1 with a small increase in estimated retriever memory. Keep F7 P5b as a historical intermediate candidate with higher Strict R-cap and pool-oracle NDCG than F4 P5b at higher estimated memory and postings. Retain `s1_bm25_baseline` as the original reference. Q1 results remain separate. Object memory estimates exclude the stemming cache, and recorded latencies have cache-state, scope and single-run limitations.

These selections support subsequent dense and hybrid comparisons. Final system selection remains open. Pretrained dense retrieval is the next active stage. [Transfer analysis and baseline comparison](../../notebooks/03_sparse_retrieval.ipynb#p5b-transfer-and-provisional-sparse-baseline-selection)

## 6. BM25 Variants

Three primary scoring approaches are evaluated.

### 6.1. Standard BM25

Selected product fields are concatenated into a single document representation.

Term frequencies, document lengths, and document frequencies are computed over the resulting representation.

### 6.2. Weighted Field BM25

BM25 scores are computed independently for individual fields and combined using nonnegative field weights.

Each field maintains its own term frequencies, document frequencies, and length statistics.

### 6.3. BM25F

Field-specific term frequencies are normalized by field length, weighted, and aggregated before applying term frequency saturation.

Document frequency is computed at the product level across the selected fields.

Missing fields contribute zero term frequency.

The implementation explicitly handles empty fields and zero-length normalization edge cases.

BM25L, BM25+, and TF-IDF are optional extensions.

## 7. Hyperparameter Optimization

The initial standard BM25 search space is:

| Parameter | Candidate values |
|---|---|
| k1 | 0.5, 0.8, 1.2, 1.5, 2.0 |
| b | 0, 0.25, 0.5, 0.75, 1.0 |

Product representation and preprocessing are initially investigated using fixed BM25 parameters.

Hyperparameter optimization is subsequently applied to promising configurations.

Limited joint optimization may be conducted to account for interactions between representation, preprocessing, and scoring parameters.

Field-aware configurations initially use equal field weights and shared length normalization parameters.

During field weight optimization, the product name weight is fixed at 1, and other field weights are interpreted relative to it.

Field-specific length normalization parameters may be investigated if justified by development results.

The exact field weight search space is defined after initial field contribution experiments.

Strict R-cap@50 is the primary retrieval configuration selection metric.

## 8. Retrieval Behavior

The following retrieval rules apply:

- All catalog products are eligible for retrieval.
- Unknown query terms are ignored.
- Empty or entirely unmatched queries return an empty result.
- Only products with positive retrieval scores are returned.
- Candidate lists are not artificially padded with zero-score products.
- Score ties are resolved deterministically using ascending product ID.
- Top-K selection must preserve deterministic ordering, including ties at the retrieval boundary.
- Retrieval results contain product identifiers, scores, and ranking positions.

A partial sorting approach may be used for efficient top-K selection.

Retrieval metrics retain their predefined denominators when fewer than K candidates are returned.

## 9. Experimental Sequence

| ID | Experiment |
|---|---|
| S1 | Initial name-only BM25 baseline |
| S2 | Product field contribution |
| S3 | Text preprocessing |
| S4 | Standard BM25 hyperparameter optimization |
| S5 | Weighted Field BM25 |
| S6 | BM25F |
| S7 | Final sparse retrieval comparison |

The table preserves the original S-stage definitions. The amendment after S2 introduced Q1 before S3 and placed Q2–Q4 after S5–S6. S1, S2 (including F7), Q1 and P1–P3 are complete.

Under the pipeline-first amendment after P3, reduced P5 and provisional sparse baseline selection are complete. Continue with pretrained dense retrieval and domain adaptation, hybrid retrieval, reranking, targeted optimization, then final best-quality and efficiency-oriented configuration lock and held-out evaluation. P4 and S7 are deferred. S4, S5 and S6 remain high-priority deferred experiments. Q2 is a high-priority candidate after a dense baseline. Reconsider Q3 and Q4 in the context of dense, hybrid and ranking architectures.

Advance a deferred optimization only when observed limitations, expected system-level benefit and available time justify it. Targeted work may move earlier based on intermediate results. Preserve the fixed splits and relevance and evaluation rules, and avoid exhaustive factorial searches. [General execution roadmap](../experimental_protocol.md#710-experimental-scope-and-execution) · [Category-aware protocol](02_category_aware_search.md)

The [2026-12-05 end-to-end execution amendment](../experimental_protocol.md#end-to-end-execution-amendment-2026-12-05) supersedes the earlier execution sequence above. It governs the order of future work and preserves the sparse experimental methodology and historical decisions recorded here.

Promising configurations are retained throughout the experimental sequence to avoid premature exclusion based on small metric differences.

Final sparse retrieval comparison includes effectiveness, computational efficiency, judgment coverage, oracle ranking potential, and query-level error analysis.

Configuration selection is performed using validation data. The held-out test split remains excluded from model development.

## 10. Implementation Verification

Before conducting comparative retrieval experiments, the following checks are performed:

- Exact consistency of cleaned relevance judgments with the data audit and EDA outputs.
- Exact consistency of query group assignments and fixed split artifacts.
- Correctness of term frequencies, document frequencies, and document lengths.
- BM25 scoring agreement with manually calculated reference examples.
- Agreement between inverted-index scoring and a straightforward reference implementation.
- Correctness of top-K selection and deterministic tie handling.
- Correct handling of empty documents, missing fields, unknown terms, repeated query terms, and unmatched queries.
- Correctness of retrieval metrics, eligibility rules, and aggregation.
- Reproducibility of retrieval results.

Implementation correctness is established before interpreting model effectiveness or computational comparisons.

## 11. Experimental Outputs

Each experiment retains:

- Configuration identifier and parameters.
- Product representation and preprocessing configuration.
- Ranked retrieval results.
- Per-query evaluation metrics.
- Aggregated evaluation metrics and eligible query counts.
- Relevant computational measurements.
- Execution environment and reproducibility information.

Detailed implementation decisions and protocol amendments are documented during development.

Sparse retrieval configurations are subsequently considered for global retrieval shortlisting according to the general Experimental Protocol.

The former category-aware research notes are now developed in the [cross-stage protocol](02_category_aware_search.md). The CAT-01–CAT-06 identifiers are retained in the [experiment backlog](../experiment_backlog.md#4-query-understanding-and-category-aware-search).
