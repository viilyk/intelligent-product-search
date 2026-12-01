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