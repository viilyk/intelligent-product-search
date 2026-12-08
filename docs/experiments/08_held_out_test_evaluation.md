# R7 held-out test evaluation

R7 completed on the frozen 95-query WANDS test split against the complete 42,994-product catalog. Candidates were prepared without judgments. The evaluation reused the saved candidates and all eight validation-matched configurations. The CE-R7 fusion pipeline at budget 100 remains the validation-selected configuration. Its test Full NDCG@10 was **0.7777**. The test results were not used for selection. [Frozen evaluation manifest](../../results/final_evaluation/r7/evaluation_manifest.json) · [R6 quality lock](07_cross_encoder_reranking.md#17-quality-lock-and-held-out-handoff)

## Ranking effectiveness

| Configuration | Validation @5 / @10 / @20 | Test @5 / @10 / @20 |
|---|---:|---:|
| S4 BM25 | 0.6813 / 0.6736 / 0.6612 | 0.6883 / 0.6884 / 0.6933 |
| D3 E5 dense | 0.7340 / 0.7195 / 0.6946 | 0.7248 / 0.7112 / 0.7039 |
| H2 hybrid | 0.7417 / 0.7331 / 0.7171 | 0.7755 / 0.7669 / 0.7553 |
| CE-R4 CE-only 50 | 0.7650 / 0.7483 / 0.7280 | 0.7775 / 0.7684 / 0.7596 |
| CE-R4 fusion 50 | 0.7694 / 0.7597 / 0.7332 | 0.7676 / 0.7698 / 0.7592 |
| CE-R4 fusion 100 | 0.7684 / 0.7621 / 0.7322 | 0.7715 / 0.7662 / 0.7601 |
| CE-R7 fusion 50 | 0.7793 / 0.7655 / 0.7436 | 0.7861 / 0.7831 / 0.7705 |
| CE-R7 fusion 100 | 0.7766 / 0.7662 / 0.7402 | 0.7815 / 0.7777 / 0.7711 |

At budget 100 the selected pipeline recorded Pool NDCG@10 of 0.8121, Oracle NDCG@10 of 0.9419 and Judged@10 of 0.8979. [Aggregate ranking metrics](../../results/final_evaluation/r7/evaluation/aggregate_metrics.csv) · [Per-query metrics](../../results/final_evaluation/r7/evaluation/query_metrics.csv)

## Retrieval effectiveness

Cells report cutoffs 50 / 100. Strict relevance uses Exact judgments and broad relevance uses Exact or Partial. These scores describe provider candidate coverage before reranking. [Retrieval aggregates](../../results/final_evaluation/r7/evaluation/retrieval_aggregate_metrics.csv)

| Provider | Strict Recall | Broad Recall | Strict R-cap | Broad R-cap |
|---|---:|---:|---:|---:|
| S4 BM25 | 0.5498 / 0.6864 | 0.2665 / 0.4078 | 0.6831 / 0.7391 | 0.7195 / 0.6750 |
| D3 E5 dense | 0.5249 / 0.6455 | 0.2483 / 0.3834 | 0.6675 / 0.7025 | 0.7155 / 0.6660 |
| H2 hybrid | 0.5962 / 0.7203 | 0.2808 / 0.4414 | 0.7396 / 0.7765 | 0.7668 / 0.7265 |
| Category-aware R5 | 0.5607 / 0.7170 | 0.2751 / 0.4299 | 0.7045 / 0.7742 | 0.7572 / 0.7166 |

## Paired improvements

Deltas are the selected pipeline minus the listed reference, except for the explicitly labeled CE-R4 comparison. Intervals use 10,000 paired query-group percentile bootstrap samples with seed 42. Each comparison uses 95 eligible queries and 95 query groups. Relative improvements divide the absolute difference by the corresponding baseline mean. [Bootstrap results](../../results/final_evaluation/r7/evaluation/paired_bootstrap.csv)

| Reference or comparison | Δ Full NDCG@10 | Relative Δ | Paired 95% CI |
|---|---:|---:|---:|
| S4 BM25 | +0.0893 | +12.96% | [+0.0510, +0.1283] |
| D3 E5 dense | +0.0664 | +9.34% | [+0.0363, +0.0994] |
| H2 hybrid | +0.0107 | +1.40% | [-0.0024, +0.0247] |
| CE-R4 CE-only 50 | +0.0092 | — | [-0.0053, +0.0247] |
| CE-R4 fusion 50 | +0.0079 | — | [-0.0050, +0.0220] |
| CE-R4 fusion 100 | +0.0114 | — | [-0.0021, +0.0258] |
| CE-R7 fusion 50 | -0.0055 | — | [-0.0144, +0.0032] |
| CE-R4 fusion 50 vs. CE-R4 CE-only 50 | +0.0014 | — | [-0.0089, +0.0119] |

## Scoring and reproducibility

Both checkpoints scored all 9,500 requested pairs on Tesla T4. Pinned revisions, model and tokenizer hashes, input fingerprints, score file hashes and exact pair coverage matched. The download was found under `results/reranking/` and imported into the R7 directory. GPU scoring times cover the saved offline scoring workload. Comparable end-to-end CPU measurements remain pending.

| Checkpoint | GPU forward | Scoring wall |
|---|---:|---:|
| CE-R4 | 29.86 s | 41.11 s |
| CE-R7 | 157.77 s | 171.67 s |

The compact release retains the frozen manifest, aggregate and per-query metrics, and scoring provenance. The generated candidate files, full rankings, and transfer ZIPs are local artifacts. Use the [README replay steps](../../README.md#reproducibility) to regenerate them. Retain the original score archive externally for an exact local replay from the saved GPU scores.

[Scoring run](../../results/final_evaluation/r7/evaluation/scoring_run.json) · [Evaluation provenance](../../results/final_evaluation/r7/evaluation/provenance.json) · [Retrieval provenance](../../results/final_evaluation/r7/evaluation/retrieval_provenance.json)

## Supplementary historical baseline

S1 was evaluated on the same 95 held-out queries and full catalog using its original product-name-only F1 representation, P0 tokenizer, raw queries, and BM25 parameters (`k1=1.2`, `b=0.75`). The original retrieval depth was 500. This comparison was added after the R7 configuration lock. The selected pipeline remains CE-R7 fusion at budget 100. [Original S1 configuration](../../results/sparse/s1_bm25_baseline/config.json) · [Supplementary provenance](../../results/final_evaluation/r7/s1-historical/provenance.json)

| Metric | S1 | S4 | Frozen final | S1 → S4 absolute / relative | S1 → final absolute / relative |
|---|---:|---:|---:|---:|---:|
| Full NDCG@5 | 0.6437 | 0.6883 | 0.7815 | +0.0447 / +6.94% | +0.1379 / +21.42% |
| Full NDCG@10 | 0.6469 | 0.6884 | 0.7777 | +0.0415 / +6.41% | +0.1307 / +20.21% |
| Full NDCG@20 | 0.6490 | 0.6933 | 0.7711 | +0.0442 / +6.82% | +0.1220 / +18.80% |
| Strict Recall@50 | 0.4011 | 0.5498 | 0.5962 | +0.1488 / +37.10% | +0.1951 / +48.65% |
| Strict Recall@100 | 0.5282 | 0.6864 | 0.7203 | +0.1582 / +29.94% | +0.1921 / +36.37% |

Strict Recall for the final pipeline describes its H2 candidate provider before reranking. Relative gains use the unrounded S1 mean as their denominator. [S1 aggregates](../../results/final_evaluation/r7/s1-historical/aggregate_metrics.csv) · [Per-query metrics](../../results/final_evaluation/r7/s1-historical/query_metrics.csv) · [Full-precision comparison](../../results/final_evaluation/r7/s1-historical/comparison.csv)
