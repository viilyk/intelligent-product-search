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

The sequence below records the earlier sparse decisions. [Section 12](#12-r2-retrieval-refinement) defines the active R2 scope and S4/S5 proposal.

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

## 12. R2 retrieval refinement

The December 7 amendment makes S4 and S5 required after the initial P5b ablation and bounded preprocessing fusion. S6 and further preprocessing are conditional. The previous baselines, stage IDs and evaluation definitions remain in use. [Roadmap amendment](../experimental_protocol.md#retrieval-refinement-roadmap-amendment-2026-12-07)

### Initial ablation and fusion

At Q0, P5b, k1 = 1.2 and b = 0.75, compare F5-V, F5-C-V, F5-H-V and the verified saved F6-V control. The new representation IDs F5-C and F5-H append class and hierarchy respectively to F5. The V suffix indicates feature values only across all four settings. Both category fields use their existing serialization. All queries search the full catalog. Class-only and hierarchy-only each depend on offline product classification in the intended pipeline.

Replay weighted RRF for saved F6-V P0 and P5b at equal source depths of 100 or 500, P0 weights of 0.25 or 0.50 and smoothing 60. Use the same output cutoffs for the fused and standalone runs. The notebook reports the existing metrics and aligned query-group bootstrap intervals with 10,000 resamples and seed 42. A retained fusion would require live CPU measurement of both retrievers and the merge. [Executed validation notebook](../../notebooks/06_sparse_retrieval_refinement.ipynb)

### Earlier S4 proposal · Standard BM25

1. Carry forward F5-V and one catalog category-aware representation selected from the P5b ablation. Keep F6-V as a historical control. Freeze P5b, Q0, catalog and evaluation. Select a category-aware representation on validation using the primary metric, the Full and Oracle NDCG guardrails and whether both fields offer a useful increment.
2. Build one inverted index per selected representation. Reuse its postings, term frequencies, product IDs, document lengths and average length for every pair. IDF depends only on catalog size and posting document counts, so it can also be reused. Today creating a BM25 instance on the same index recomputes IDF and the length-normalization vector. Start with index reuse. Cache IDF or query tokens if measured startup cost warrants it. The length vector depends on b and can be reused across k1 values.
3. Propose a 3 × 3 grid with k1 in {0.6, 1.2, 1.8} and b in {0, 0.4, 0.75}, including the historical pair. Permit up to two local follow-ups per representation if there is a clear boundary winner and enough evidence to justify them. This caps the plan at 22 settings across two representations, including existing control measurements. Choose on Strict R-cap@50 and report Strict Recall, Full NDCG@10, Oracle NDCG@10 and Judged@50 plus paired intervals against the control. Keep choices provisional. Benchmark live CPU finalists under the common protocol.

Scoring scans the postings for unique query tokens and accumulates a float64 vector over the 42,994-product catalog. Apply the existing positive-score and deterministic score/product-ID ordering rules before evaluating cutoffs. The 18 grid settings require at most 1,728 query scoring passes before reuse of saved controls. Reuse avoids 16 index rebuilds versus rebuilding at every grid point. A full scoring vector is about 0.33 MiB, and the same index can be reused sequentially to bound peak memory.

### Earlier S5 proposal · Weighted Field BM25

Build one aligned full-catalog inverted index per field using P5b and current serialization. Score name, description, structured feature values, class and hierarchy independently. Each field uses its own term frequencies, document frequencies and average length. Keep all catalog products aligned to the same IDs. Missing or empty fields yield a zero score. An entirely empty field has no postings. Use catalog size for IDF and include zero-length documents in each field's average initially, matching the existing implementation on a full-catalog field index.

Sum the independent field scores before final top-k selection. Fix name weight at 1 and constrain the remaining weights to be nonnegative. For the category-free branch, set both category weights to zero. This preserves term evidence even when its product is outside every individual field's top-k. Report field-wise score quantiles on validation to understand scale differences from IDF, length and field structure. Relative weights should account for those differences. Keep score scaling fixed within the first comparison. Query-wise normalization would change the scoring model and should be evaluated separately if needed.

1. Freeze one BM25 parameter pair initially across fields. Use the S4 winner for the matching information setting as a starting point, with the historical pair as an anchor if the S4 result is unstable. S4 optimizes concatenated documents, so its winner need not be optimal for independent fields. Avoid field-by-field k1/b tuning in the first round.
2. Fit the category-free controls first. From weights (name 1, description 1, features 1), try changing description and then feature weight in one coordinate pass, using {0, 0.5, 1, 2} and carrying forward the best eligible setting at each step. Retain the uniform and name-only controls. Compare with tuned concatenated F5-V.
3. For the category-aware branch, carry forward those selected text weights. Compare class-only and hierarchy-only at weights {0.25, 0.5, 1}, then compare the best single-field setting with both best weights and one half-weight combination. If the matching S4 parameters differ from category-free, score the category-free text weights with that same pair as the zero-category control for the incremental S5 contrasts. Keep the two setting selections separate and compare the category-aware winner with its tuned concatenated baseline.
4. Only after weight selection, consider a single shared k1/b sensitivity contrast at fixed weights if the S4 start and the observed field scores justify it. Recompute affected score matrices for that pair. Keep every validation sweep descriptive and live-benchmark only retained finalists. If independently saturated class and hierarchy scores repeatedly reward duplicate terms and degrade judged top ranks despite reducing or removing one weight, consider S6 BM25F. Its shared document-level IDF and saturation across the weighted field term frequencies directly test that explanation.

For one fixed parameter pair, score each field once for each validation query, then reuse the aligned 96 × 42,994 score matrix per field across weight trials. The initial five fields require up to 480 field/query scoring passes at that pair. A float64 matrix is 31.49 MiB, with 157.45 MiB for all five. Float32 would halve that to 78.72 MiB if cutoff ranking and metric parity are verified. Use float64 as the reference. A second pair can be processed sequentially. Start with a query-sized sum buffer (0.33 MiB), accumulate complete weighted scores and run the existing deterministic top-k immediately. Avoid storing a dense result tensor across weight trials. If memory is tight, process query blocks or memory-map the fixed score matrices. The saved concatenated F6-V P5b index has 3,783,259 postings, about 28.86 MiB in posting arrays at two int32 values per posting, plus about 0.49 MiB in catalog ID and length arrays. Per-field indexes can duplicate terms across fields and add Python object and IDF overhead. Measure their actual posting counts, startup peak RSS and live CPU p95 before selection. Cached full-catalog scores estimate validation sweep cost. Live field scoring still requires the retained indexes and per-query accumulation.


## 13. S4 and S5 optimization

The settings below supersede the earlier proposals in §12. Use standalone P5b and Q0 throughout. Keep category-free and catalog category-aware candidates separate. Class and hierarchy require offline product classification. Historical F6-V P5b provides an additional control and its existing pool oracle remains relevant. [Optimization notebook](../../notebooks/07_sparse_optimization.ipynb)

- **S4.** Use F5-V and F5-C-V. Build each index once. Cross k1 values {0.5, 0.8, 1.2, 1.5, 2.0} with b values {0, 0.25, 0.5, 0.75, 1}. Use the direct default BM25 path for ordered-ID and score parity. The previous notebook retained new F5/F5-C rankings only in memory. Its published validation metrics are the historical reproduction target.
- **S5.1.** With shared k1 = 1.2 and b = 0.75, test the 25 pairs of description and feature weights in {0, 0.25, 0.5, 1, 2}. Name weight is 1. Each field includes every product when computing IDF and average length. Missing values are zero-length documents with no postings. Score every candidate before deterministic positive-score top-K selection.
- **S5.2.** Retain two text settings. At each, test class-only and hierarchy-only weights {0.1, 0.25, 0.5, 1}, with zero as the matched text control. Cross the best two positive class weights with the best two positive hierarchy weights. This bounds the category sweep at 24 settings.
- **S5.3.** For the strongest category-free and category-aware S5 settings, hold weights and k1 fixed and compare b in {0, 0.5, 0.75, 1}. This adds six settings; it does not search field-specific normalization.
- **Selection and cost.** Select independently by information setting, using Strict R-cap@50 and Full NDCG@10 to resolve ties, then prefer fewer active fields for S5. Use paired query-group intervals and complementary metrics to interpret choices. Measure only the shortlisted live CPU paths. Each worker builds active indexes from the catalog, checks ordered top-50 parity and reports p50/p95 and initialized and lifetime peak RSS. Lifetime peak includes index construction. Report offline product classification and hierarchy cost separately when such measurements become available. S5 cache matrices are experimental only.

### Results and handoff

The tuned concatenated models both select k1 = 1.5 and b = 0.25. Category-free gains +0.0141 Strict R-cap@50 over its default (95% paired group interval [0.0002, 0.0302]). Class-only gains +0.0111 [−0.0003, 0.0232]. Both gain pool-oracle NDCG and lose Full NDCG@10 at the point estimate. High b and high k1 together are the weakest sampled region for both.

| Q0 P5b configuration | Strict R-cap@50 | Strict Recall@50 | Full NDCG@10 | Oracle NDCG@10, pool 50 | Judged@50 | CPU p95 (ms) | Init RSS delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S4 F5-V | 0.6327 | 0.5300 | 0.6627 | 0.9075 | 0.7254 | 1.528 | 108.7 |
| S4 F5-C-V | 0.6562 | 0.5507 | 0.6736 | 0.9159 | 0.7340 | 1.887 | 109.5 |
| S5 category-free | 0.6188 | 0.5085 | 0.6830 | 0.9073 | 0.8388 | 2.198 | 98.3 |
| S5 hierarchy-only | 0.6306 | 0.5224 | 0.6785 | 0.9109 | 0.8169 | 2.463 | 100.3 |
| Historical F6-V | 0.6430 | 0.5373 | 0.6889 | 0.9093 | 0.7371 | 1.852 | 110.2 |

The S5 category-free winner gives name, description and feature values weights of 1, 0.5 and 0.25 with shared b = 0. The catalog category-aware winner uses the same text weights, class 0 and hierarchy 1 with shared b = 0.5. Both have k1 = 1.2. At b = 0.75 hierarchy alone beats class alone and the bounded class-plus-hierarchy combinations for Strict R-cap@50 at both text seeds. These small differences do not isolate repeated-term reinforcement. Adding hierarchy improves the S5 text control, but the selected hierarchy-only variant trails matching concatenated F5-H-V on Strict R-cap@50 by -0.0058 [-0.0522, +0.0422]. Lower b improved the tested category-free weights. The hierarchy-only sample has its highest Full and Oracle NDCG at b = 0 and highest Strict R-cap at b = 0.5. This is fixed-weight sensitivity, with no field-specific or joint reoptimization.

The selected S5 variants improve Broad Recall@50 and judgment coverage over both tuned concatenated variants. They also incur larger individual query regressions and lag their matching-setting S4 controls on Strict R-cap@50 by 0.0139 and 0.0256. The paired intervals cross zero. The S4 class-only run gives the strongest top-50 union oracle with both existing dense references, 0.7601 with E5 F5 and 0.7610 with E5 F7. Those are judgment-based coverage ceilings. The S5 score grids use full-catalog matrices, while the timed paths build only active indexes and score live. RSS deltas use a common post-load baseline. Upstream product classification and hierarchy construction are outside these CPU timings.

Carry the tuned S4 F5-V and F5-C-V configurations forward as provisional raw-query candidates. Retain historical F6-V and the prior defaults for comparisons that emphasize early ordering. Keep the S5 implementation and validation runs available for future quality–cost comparisons. The observed category-weight effects and trade-offs do not warrant BM25F or a larger S5 sweep at this stage. [Executed results](../../notebooks/07_sparse_optimization.ipynb)


### Saved artifacts and reuse

The two selected Q0 configurations are versionable JSON files under `configs/sparse/` with IDs `s4_f5_v_k1.5_b0.25` and `s4_f5-c_v_k1.5_b0.25`. Both pass the sparse configuration loader. The verified local S4/S5 archive is `artifacts/sparse_s4_s5_20261207T034412Z_2n13ah22/`. It records the frozen input fingerprints, configurations, ordered predictions, metrics, timing samples, benchmark environment and scorer hashes.

The local `artifacts/r1_r2_readiness/` manifest records the recovery sources for the initial ablation and four P0/P5b fusion configurations. Three ablations reuse saved defaults and the historical hierarchy control. F6-V continues to reference its original saved run. The four fusions were replayed on saved rankings. All seven recovered runs match the metric rows in notebook 06. The same export contains per-run CSVs for the two selected S4 sources, verified against the archived scores, ordered IDs and per-query metrics. These generated directories are Git-ignored. A clean checkout requires the local archives or equivalent reconstruction to access the full results.

The current hybrid runner enumerates pre-refinement pairs. R5 should explicitly register the selected source IDs before using the exported Q0 predictions. Query class expansion requires separate derived configurations and fresh rankings under the existing category-expansion path. The Q0 rankings are their matched controls. [Readiness and handoff](../project_status.md#remaining-work-and-dependencies)
