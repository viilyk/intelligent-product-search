# Cross-encoder Reranking Experimental Protocol

**Status:** R6.1, R6.2 and the final pretrained size comparison completed on Kaggle T4.

## 1. Scope and fixed inputs

Complete E6.2–E6.3 and the bounded end-to-end comparisons in E7. Prioritize validation Full NDCG@10. E6.1 is already complete. Follow the [general protocol](../experimental_protocol.md) and [R5 handoff](06_retrieval_results.md#r5-closeout-and-r6-validation-handoff). Retrieval development is closed.

Use the frozen group-aware splits (289/96/95 queries), full catalog (42,994 products), cleaned judgments and Q0. Train only on train judgments; select on validation; reserve test for locked final evaluation. Preserve Exact/Partial/Irrelevant grades 2/1/0 and distinguish Unjudged from Irrelevant. No query_class, query expansion, customer feedback or new retrieval experiments.

| Provider | Full NDCG@10 without reranking | Oracle NDCG@10 (50 / 100) |
|---|---:|---:|
| `h2_l500_a50_rrf_k60` | .7331 | .9254 / .9418 |
| `r5-free-d3_l500_a50_score` | .7310 | .9290 / .9450 |
| `r5-aware-d3_l200_a50_rrf_k30` | .7258 | .9310 / .9483 |
| `s4_f5-c_v_k1.5_b0.25_l500` | .6736 | .9159 / .9384 |

Use `results/reranking/r6_validation_pools/manifest.json` and matching no-reranking controls. Preserve membership, short lists, empty lists and unjudged candidates. Top-50 pools are prefixes of top-100 pools. Incomplete retrieval-only top-100 benchmarking does not block offline evaluation.

## 2. Architecture and scoring

Use an encoder-only cross-encoder with native pair tokenization and pretrained scalar scoring head. Score each query–product pair independently using raw logits; sort descending with ascending product ID for exact ties. Do not mix retrieval scores into CE scores. Reject nonfinite scores. Preserve all pool members in the reranked output.

Use original text, native tokenization and dynamic padding. No sparse stemming, stopword removal or forced lowercasing. Retain the query when truncating product text; include special tokens in the effective limit. Use checkpoint-native formatting and attention masks. Offline GPU evaluation scores the deduplicated union of top-100 pairs across providers once per configuration; reuse scores for top-50 and top-100. Cache identity includes dataset/pool fingerprints, checkpoint revision or trained checkpoint hash, tokenizer, representation and scoring settings (including precision/backend). GPU scores are not a substitute for live CPU quality/latency verification.

## 3. Execution sequence

| Stage | Required work | Conditional work |
|---|---|---|
| R6.0 | Verify pools, model compatibility, scalar scoring, tokenization and CPU/T4 feasibility | Separate environment for ModernBERT; do not modify validated retrieval environment |
| R6.1 | Compare feasible pretrained checkpoints on F5/R1, Q0, 256 tokens | Skip incompatible models; retain MiniLM as fallback |
| R6.2 | On the leading checkpoint, test F5-C/R1 at 256 and the selected representation at 512 | Field-aware truncation only if audit identifies material field loss |
| R6.3 | Fine-tune selected pretrained model; evaluate each epoch on frozen pools | Second matched loss run if budget permits |
| R6.4 | Compare saved quality results and select finalists across providers and 50/100 | At most one targeted quality follow-up if justified |
| R6.5 | CPU screening and full benchmark of bounded finalists; select pipelines | No mandatory inference optimization grid |

### 3.1. Pretrained checkpoints

| ID | Checkpoint | Role |
|---|---|---|
| CE1 | `cross-encoder/ms-marco-MiniLM-L6-v2` | Classical reference |
| CE2 | `cross-encoder/ettin-reranker-17m-v1` | Compact candidate |
| CE3 | `cross-encoder/ettin-reranker-32m-v1` | Quality candidate |

Checkpoint availability, revisions, licenses and compatibility must be verified before execution. Ettin 68M is a conditional quality follow-up. MiniLM-L4-v2 is a fallback if Ettin cannot run within the time budget. Do not add larger checkpoints automatically. Record actual model and software identity. Compare all feasible models using the same product fields and frozen pools. Keep the validated retrieval environment intact.

### 3.2. Product representation

F5/R1 uses name, description and structured key–value attributes in the existing order. F5-C/R1 adds product class using existing field definitions. Missing fields contribute no text. Preserve existing parsing semantics. Record actual pair-token length and truncation summaries on the candidate workload; inspect whether features or class are systematically removed. If class would be systematically truncated, use a documented class-before-description variant and identify the order change in the comparison. Use the same selected representation, ordering and effective token limit for supervised and matched pretrained comparisons. Start at 256; compare 512 only within checkpoint support. No required 128-token or F2 comparison.

## 4. Supervised training

Start from the selected pretrained scalar-head checkpoint and use full fine-tuning. Prepare shared graded mixed packs by extending the R4 sampler rather than rebuilding the training infrastructure. Use cleaned train judgments and existing train retrieval exports (E5 F5, BM25 F4, BM25 F6-V, E5 F6, MiniLM F1 where available and compatible). No new retrieval export is required unless existing artifacts are insufficient.

- Up to 32 packs per eligible query per epoch, two epochs. Each pack contains one judged product per available grade; skip single-grade queries for matched objectives.
- Sample highest-grade anchors uniformly from judged products; lower grades target 50% hard slots independently. Use deduplicated same-grade candidates from top-100 source unions, expanding to 200/500/1000 if needed. Use same-grade random fallback. Preserve R4 diversity, deterministic sampling and provenance rules. Unjudged products and automatic in-batch negatives are excluded.
- Save a single shared pack schedule for both objectives, recording query coverage, realized grade/hard counts, fallback, duplicates and input lengths. A short feasibility check may reduce budget before training; keep matched runs on identical data and schedule.

Primary run: gain-weighted pairwise logistic loss (CE-S2). For each pack, average `softplus(s_lower - s_higher)` weighted by absolute gain differences (Exact/Partial: 2; Exact/Irrelevant: 3; Partial/Irrelevant: 1), normalized by the sum of present weights. Average pack losses across the batch. No temperature or sigmoid.

Secondary run: pointwise BCE (CE-S1), using `BCEWithLogitsLoss` with targets Irrelevant=0, Partial=1/3, Exact=1. Average within pack and then across packs. Use the same pretrained initialization, products and schedule. Execute after reviewing the primary run if time permits; record omission if deferred. No claim that gains are calibrated user utility.

| Parameter | Initial setting |
|---|---|
| Optimizer | AdamW, lr 1e-5, weight decay .01 |
| Schedule | Linear decay, 10% warmup |
| Effective batch | 16 packs |
| Gradient clipping | 1.0 |
| Device / precision | Kaggle Tesla T4, FP16 mixed precision; FP32 loss arithmetic |
| Seed | 42 |
| Checkpoints | Each epoch; select on validation |

Choose microbatch and accumulation after smoke test. Save checkpoint identity, training settings and loss diagnostics. Evaluate each completed epoch on the same frozen pools. Do not assume adaptation improves pretrained quality. If it does not, retain pretrained as eligible; do not launch an unrestricted tuning grid.

## 5. Evaluation, selection and CPU cost

Reuse `evaluate_ranking` and existing aggregation. Report Full, Pool and Oracle NDCG at 5/10/20 and Judged at the established ranking cutoffs, with query-macro means and eligibility counts. Full NDCG@10 is the primary selection metric. Pool NDCG is diagnostic, not a cross-provider selection objective. Preserve zero evaluation gain for Unjudged without treating it as a confirmed negative. Retain per-query metrics, no-reranking controls and oracle gaps.

Use saved pair scores to evaluate all four providers and both budgets for each completed scoring configuration. Rank by full-precision validation Full NDCG@10. Keep pretrained and no-reranking configurations eligible. Compare matched pretrained versus baseline and supervised versus pretrained with paired query-group bootstrap (10,000 resamples, 95% percentile intervals, seed 42); add final quality/efficiency contrast and loss comparison if both losses run. Validation intervals are exploratory.

Use a short CPU feasibility/latency pilot to screen quality-eligible alternatives. Full benchmark only the bounded finalists, initially targeting 2–3 pipelines; expand only if needed for a defensible selection. Reuse unified benchmark policy: one raw query at a time, two intra-op and one inter-op threads, existing native thread settings, 10 warmups and five shuffled passes over 96 validation queries, seed 42. Record actual candidate batch size, precision, backend, p50/p95, component latency, initialization, sampled RSS and storage. Measure raw-query-to-ranked-results directly, including retrieval, product lookup/input construction, tokenization, model inference and sorting. No cached query embeddings, retrieval results or CE scores in timed workloads. Verify live candidate and ranking compatibility with saved quality evidence; investigate differences or evaluate actual CPU rankings before final selection. Do not sum component percentiles. Complete missing top-100 measurements only for relevant final workloads.

Follow general protocol §8.4: best-quality maximizes validation Full NDCG@10; efficiency-oriented minimizes directly measured end-to-end p50 within .02 absolute NDCG of best quality, with .01/.02/.03 sensitivity analysis. Report p95 and memory as complementary criteria. Selection is among evaluated, feasible configurations; the two roles may coincide. Freeze configurations and supervised training schedule before train+validation refit, then perform held-out evaluation under the existing protocol. Refit uses the same sampling procedure and appropriate development-only retrieval evidence, not test judgments.

## 6. Deferred experiments

The [R6 backlog](../experiment_backlog.md#r6-cross-encoder-follow-ups) tracks deferred variants and the conditions for the single targeted quality follow-up.

## 7. Artifacts and implementation boundaries

Reuse existing loaders, serializers, evaluation and benchmark utilities. Keep retrieval configs, frozen pools and previous artifacts unchanged. Store reranker configuration, pair scores, ranked predictions, per-query and aggregate metrics, training manifests/checkpoints and environment metadata in separate R6 outputs. Record omitted runs and limitations. Use minimal correctness checks for pool membership, pair-score alignment, finite scores, deterministic ties, split isolation and metric consistency. Do not create a large new EDA or duplicate existing test suites.

## 8. R6.0 readiness

| Model | Pinned public revision | Architecture and effective checkpoint limit | Local readiness |
|---|---|---|---|
| CE1 MiniLM-L6 | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Six-layer BERT sequence classifier with one raw logit, 512 tokens | CPU FP32 smoke passed in the unchanged retrieval environment |
| CE2 Ettin 17M | `9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6` | Seven-layer ModernBERT, Sentence Transformers modular scalar head, 7,999 tokens | Config and tokenizer rejected by the locked Transformers version |
| CE3 Ettin 32M | `b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd` | Ten-layer ModernBERT, same head structure, 7,999 tokens | Same runtime blocker |

All three checkpoints are publicly listed with Safetensors and Apache-2.0 licenses. Ettin uses CLS pooling, a GELU projection, layer normalization and a scalar dense output with identity activation. Load its full Sentence Transformers CrossEncoder snapshot, including the module weights and configurations. The ModernBERT backbone alone lacks the released scoring head. [MiniLM model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) · [Ettin 17M model card](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) · [Ettin 32M model card](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1)

The verified Intel Mac environment uses PyTorch 2.2.2, Transformers 4.44.2 and Sentence Transformers 3.1.1. MiniLM produced two finite logits with dynamic padding, preserved all query tokens and truncated only the product at 256 tokens. Both Ettin snapshots specify Transformers 5.7.0 and Sentence Transformers 5.4.1. The old runtime rejected both ModernBERT and TokenizersBackend. Transformers 5.7 requires PyTorch 2.4 or newer, beyond the official Intel Mac wheel line. Keep the retrieval environment intact. Use it for MiniLM CPU and use a separate Linux CPU environment for Ettin if either checkpoint advances. [PyTorch Intel Mac support](https://dev-discuss.pytorch.org/t/pytorch-macos-x86-builds-deprecation-starting-january-2024/1690)

For Kaggle, start a separate T4 notebook session with its CUDA-enabled PyTorch. Pin Transformers 5.7.0, Sentence Transformers 5.4.1 and Tokenizers 0.22.2, then restart the kernel. Use FP16 autocast with SDPA for Ettin and eager attention for MiniLM in the initial smoke. Use FP32 for CPU. T4 is Turing, outside the standard Transformers FlashAttention 2 path. Check three pinned checkpoints on the two synthetic pairs, confirm finite scalar output and query-preserving product truncation, and record the actual versions and hardware before scoring validation. T4 and Ettin full-model inference were not exercised in R6.0. [GPU backend support](https://huggingface.co/docs/transformers/en/nvidia_gpu) · [R6 notebook](../../notebooks/11_cross_encoder_reranking.ipynb)

Reuse the frozen pool manifest and no-reranking controls as supplied. Join candidate IDs to raw product rows and use the shared representation fields and product serializer for F5/R1 and F5-C/R1. The ranking evaluator accepts fixed candidate pools, ordered IDs and validation qrels. Reuse its eligibility and macro aggregation. The local E5 F5, BM25 F4 and F6-V, E5 F6 and MiniLM F1 train exports plus the R4 pack sampler support later hard-pool preparation. R6.0 did not reopen their provenance or regenerate any pool.


## 9. R6.1 Kaggle T4 run

All three pinned checkpoints passed the GPU smoke test and completed validation scoring. CE1 used eager attention and CE2 and CE3 used SDPA. The run recorded Tesla T4, CUDA 13.0, PyTorch 2.11.0+cu130, Transformers 5.7.0, Sentence Transformers 5.4.1 and Tokenizers 0.22.2. The recorded fingerprints and revisions match the R6.1 inputs. The configuration used Q0, F5/R1, a 256-token limit with product-only right truncation, dynamic padding, FP16 autocast and budgets 50 and 100. [Runs](../../results/reranking/r61-results/runs.json) · [Configuration](../../results/reranking/r61-results/config.json)

Each model scored 15,430 unique validation pairs and reused scores for 42,058 of 57,488 candidate entries (73.16%). CE3 with `h2_l500_a50_rrf_k60` at budget 50 led the saved comparison with Full NDCG@10 of 0.7378 (+0.0046 over the matched control).

Each cell lists Full NDCG@10, Pool NDCG@10, Oracle NDCG@10 and absolute change in Full NDCG@10 over the matched control, in that order. [Saved comparison](../../results/reranking/r61-results/comparison.csv)

| Provider | Budget | No reranking | CE1 MiniLM | CE2 Ettin 17M | CE3 Ettin 32M |
|---|---:|---|---|---|---|
| `h2_l500_a50_rrf_k60` | 50 | 0.7331 / 0.7792 / 0.9254 / +0.0000 | 0.7286 / 0.7773 / 0.9254 / -0.0045 | 0.7268 / 0.7773 / 0.9254 / -0.0064 | 0.7378 / 0.7889 / 0.9254 / +0.0046 |
| `h2_l500_a50_rrf_k60` | 100 | 0.7331 / 0.7649 / 0.9418 / +0.0000 | 0.7243 / 0.7571 / 0.9418 / -0.0088 | 0.7160 / 0.7497 / 0.9418 / -0.0171 | 0.7337 / 0.7679 / 0.9418 / +0.0005 |
| `r5-free-d3_l500_a50_score` | 50 | 0.7310 / 0.7684 / 0.9290 / +0.0000 | 0.7224 / 0.7644 / 0.9290 / -0.0087 | 0.7178 / 0.7604 / 0.9290 / -0.0133 | 0.7343 / 0.7788 / 0.9290 / +0.0032 |
| `r5-free-d3_l500_a50_score` | 100 | 0.7310 / 0.7619 / 0.9450 / +0.0000 | 0.7176 / 0.7519 / 0.9450 / -0.0134 | 0.7091 / 0.7431 / 0.9450 / -0.0219 | 0.7265 / 0.7626 / 0.9450 / -0.0045 |
| `r5-aware-d3_l200_a50_rrf_k30` | 50 | 0.7258 / 0.7640 / 0.9310 / +0.0000 | 0.7227 / 0.7638 / 0.9310 / -0.0031 | 0.7177 / 0.7603 / 0.9310 / -0.0080 | 0.7360 / 0.7814 / 0.9310 / +0.0102 |
| `r5-aware-d3_l200_a50_rrf_k30` | 100 | 0.7258 / 0.7533 / 0.9483 / +0.0000 | 0.7211 / 0.7507 / 0.9483 / -0.0047 | 0.7109 / 0.7407 / 0.9483 / -0.0149 | 0.7279 / 0.7597 / 0.9483 / +0.0021 |
| `s4_f5-c_v_k1.5_b0.25_l500` | 50 | 0.6736 / 0.7132 / 0.9159 / +0.0000 | 0.7197 / 0.7714 / 0.9159 / +0.0461 | 0.7111 / 0.7663 / 0.9159 / +0.0374 | 0.7181 / 0.7733 / 0.9159 / +0.0445 |
| `s4_f5-c_v_k1.5_b0.25_l500` | 100 | 0.6736 / 0.7065 / 0.9384 / +0.0000 | 0.7254 / 0.7687 / 0.9384 / +0.0518 | 0.7179 / 0.7616 / 0.9384 / +0.0443 | 0.7291 / 0.7740 / 0.9384 / +0.0555 |

Scoring wall time includes tokenization, transfers and the length audit. GPU forward time sums CUDA event durations around inference. [Saved scoring summary](../../results/reranking/r61-results/scoring_summary.csv)

| Model | Effective tokens mean / p50 / p95 / max | Truncated | GPU forward s / pairs per s | Scoring wall s / pairs per s |
|---|---:|---:|---:|---:|
| CE1 | 248.4 / 256 / 256 / 256 | 88.50% | 16.69 / 924.5 | 46.74 / 330.1 |
| CE2 | 246.1 / 256 / 256 / 256 | 85.00% | 10.02 / 1540.3 | 27.42 / 562.7 |
| CE3 | 246.1 / 256 / 256 / 256 | 85.00% | 18.22 / 847.0 | 35.42 / 435.6 |

## 10. R6.2 representation refinement

Completed on Kaggle T4. All three configurations use pinned CE3 (Ettin 32M), Q0 and a 512-token pair limit with right truncation of the product. They reuse all four frozen providers and budgets 50 and 100.

| Configuration | Representation | Exact field order |
|---|---|---|
| CE-R1 | F5/R1 | Name → Description → Features |
| CE-R2 | F5-C/R1 | Name → Class → Description → Features |
| CE-R3 | F5/R1 | Name → Features → Description |

CE-R1 keeps the R6.1 product representation. CE-R2 adds class immediately after name, so it is a combined representation and field-order contrast. CE-R3 changes the order within F5. Compare against the saved R6.1 CE3 result at 256 for each provider and budget. Use dynamic padding, FP16 autocast, SDPA and an initial batch size of 16 for 512 tokens. Score the same deduplicated pair union once per configuration. Report the existing ranking metrics, effective lengths, truncation, GPU time and retained product tokens by field. The field summary uses pairs with nonempty serialized text for the corresponding field. [Kaggle notebook](../../notebooks/11_cross_encoder_reranking.ipynb)

All three configurations passed the smoke test and scored 15,430 unique validation pairs each. The recorded run used SDPA, FP16 autocast, batch size 16 and the R6.1 software versions. CE-R1 with `h2_l500_a50_rrf_k60` at budget 50 led R6.2 with Full NDCG@10 of 0.7389 (+0.0012 versus R6.1 CE3 and +0.0058 versus no reranking). [Run records](../../results/reranking/r62-results/runs.json) · [Run configuration](../../results/reranking/r62-results/config.json)

Oracle NDCG@10 is shared within each pool. Model cells show Full NDCG@10, Pool NDCG@10, delta versus R6.1 CE3 at 256 tokens, and delta versus no reranking. [Saved comparison](../../results/reranking/r62-results/comparison.csv)

| Provider | Budget | Oracle@10 | CE-R1 | CE-R2 | CE-R3 |
|---|---:|---:|---|---|---|
| `h2_l500_a50_rrf_k60` | 100 | 0.9418 | 0.7318 / 0.7659 / -0.0019 / -0.0013 | 0.7294 / 0.7636 / -0.0043 / -0.0038 | 0.7254 / 0.7623 / -0.0083 / -0.0078 |
| `h2_l500_a50_rrf_k60` | 50 | 0.9254 | 0.7389 / 0.7906 / +0.0012 / +0.0058 | 0.7333 / 0.7830 / -0.0045 / +0.0001 | 0.7323 / 0.7815 / -0.0055 / -0.0009 |
| `r5-aware-d3_l200_a50_rrf_k30` | 100 | 0.9483 | 0.7272 / 0.7598 / -0.0007 / +0.0015 | 0.7289 / 0.7607 / +0.0010 / +0.0031 | 0.7181 / 0.7490 / -0.0098 / -0.0077 |
| `r5-aware-d3_l200_a50_rrf_k30` | 50 | 0.9310 | 0.7354 / 0.7822 / -0.0006 / +0.0097 | 0.7329 / 0.7793 / -0.0031 / +0.0072 | 0.7185 / 0.7595 / -0.0175 / -0.0073 |
| `r5-free-d3_l500_a50_score` | 100 | 0.9450 | 0.7251 / 0.7619 / -0.0014 / -0.0059 | 0.7226 / 0.7594 / -0.0039 / -0.0084 | 0.7159 / 0.7488 / -0.0106 / -0.0151 |
| `r5-free-d3_l500_a50_score` | 50 | 0.9290 | 0.7315 / 0.7778 / -0.0028 / +0.0004 | 0.7319 / 0.7795 / -0.0024 / +0.0009 | 0.7175 / 0.7562 / -0.0168 / -0.0136 |
| `s4_f5-c_v_k1.5_b0.25_l500` | 100 | 0.9384 | 0.7263 / 0.7711 / -0.0028 / +0.0526 | 0.7251 / 0.7692 / -0.0040 / +0.0515 | 0.7162 / 0.7578 / -0.0129 / +0.0426 |
| `s4_f5-c_v_k1.5_b0.25_l500` | 50 | 0.9159 | 0.7214 / 0.7773 / +0.0032 / +0.0477 | 0.7184 / 0.7749 / +0.0003 / +0.0448 | 0.7120 / 0.7657 / -0.0061 / +0.0384 |

Scoring wall time includes tokenization, transfers and the field audit. [Saved scoring summary](../../results/reranking/r62-results/scoring_summary.csv)

| Config | Effective tokens mean / p50 / p95 / max | Truncated | GPU forward s | Scoring wall s |
|---|---:|---:|---:|---:|
| CE-R1 | 404.5 / 444 / 512 / 512 | 35.34% | 39.55 | 77.61 |
| CE-R2 | 407.3 / 448 / 512 / 512 | 36.10% | 41.09 | 79.47 |
| CE-R3 | 404.5 / 444 / 512 / 512 | 35.34% | 41.00 | 78.99 |

Retained tokens by field are mean / median over pairs with nonempty serialized text for that field. [Saved field retention](../../results/reranking/r62-results/field_retention.csv)

| Config | Name | Class | Description | Features |
|---|---:|---:|---:|---:|
| CE-R1 | 10.1 / 9 | — | 107.4 / 95 | 295.3 / 310 |
| CE-R2 | 10.1 / 9 | 4.6 / 4 | 107.4 / 95 | 293.9 / 309 |
| CE-R3 | 10.1 / 9 | — | 69.0 / 62 | 327.9 / 337 |

## 11. Final pretrained model-size comparison

Representation refinement is closed. Retain the original F5/R1 order (Name → Description → Features). The final size comparison uses Ettin 68M revision `d166fa88ddde3c42bc3ee92f7df476d941c8204a` with Q0 and all four frozen providers at budgets 50 and 100.

| Configuration | Pair limit | Saved Ettin 32M reference |
|---|---:|---|
| CE-R4 | 256 | R6.1 CE3 |
| CE-R5 | 512 | R6.2 CE-R1 |

The Kaggle notebook reused the R6.2 input and result bundles. [Kaggle notebook](../../notebooks/11_cross_encoder_reranking.ipynb)

Both configurations passed the T4 smoke test and scored 15,430 unique validation pairs each using SDPA, FP16 autocast and dynamic padding. Batch sizes were 32 at 256 tokens and 16 at 512 tokens. CE-R4 with `r5-aware-d3_l200_a50_rrf_k30` at budget 50 led the size comparison with Full NDCG@10 of 0.7483 (+0.0123 versus matched Ettin 32M and +0.0225 versus no reranking). [Run records](../../results/reranking/r6-size-results/runs.json)

Cells show Full NDCG@10, Pool NDCG@10, delta versus Ettin 32M at the matched length, and delta versus no reranking. [Saved comparison](../../results/reranking/r6-size-results/comparison.csv)

| Provider | Budget | CE-R4 (256) | CE-R5 (512) |
|---|---:|---|---|
| `h2_l500_a50_rrf_k60` | 50 | 0.7418 / 0.7931 / +0.0041 / +0.0087 | 0.7423 / 0.7940 / +0.0034 / +0.0092 |
| `h2_l500_a50_rrf_k60` | 100 | 0.7393 / 0.7739 / +0.0056 / +0.0061 | 0.7386 / 0.7735 / +0.0068 / +0.0055 |
| `r5-free-d3_l500_a50_score` | 50 | 0.7409 / 0.7865 / +0.0067 / +0.0099 | 0.7374 / 0.7826 / +0.0059 / +0.0063 |
| `r5-free-d3_l500_a50_score` | 100 | 0.7359 / 0.7730 / +0.0093 / +0.0048 | 0.7341 / 0.7718 / +0.0090 / +0.0031 |
| `r5-aware-d3_l200_a50_rrf_k30` | 50 | 0.7483 / 0.7944 / +0.0123 / +0.0225 | 0.7468 / 0.7934 / +0.0114 / +0.0211 |
| `r5-aware-d3_l200_a50_rrf_k30` | 100 | 0.7378 / 0.7702 / +0.0099 / +0.0120 | 0.7365 / 0.7695 / +0.0093 / +0.0107 |
| `s4_f5-c_v_k1.5_b0.25_l500` | 50 | 0.7372 / 0.7925 / +0.0190 / +0.0635 | 0.7361 / 0.7919 / +0.0148 / +0.0625 |
| `s4_f5-c_v_k1.5_b0.25_l500` | 100 | 0.7450 / 0.7916 / +0.0159 / +0.0714 | 0.7447 / 0.7912 / +0.0184 / +0.0711 |

[Saved scoring summary](../../results/reranking/r6-size-results/scoring_summary.csv)

| Config | Effective tokens mean / p50 / p95 / max | Truncated | GPU forward | Scoring wall time |
|---|---:|---:|---:|---:|
| CE-R4 | 246.1 / 256 / 256 / 256 | 85.00% | 50.76 s | 68.18 s |
| CE-R5 | 404.5 / 444 / 512 / 512 | 35.34% | 117.64 s | 139.22 s |
