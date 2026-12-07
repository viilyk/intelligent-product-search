# Cross-encoder Reranking Experimental Protocol

**Status:** Planned — R6 quality-first scope, 2026-12-07.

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

Defer F2, R0/R2 and additional representation grids, 128-token inputs, query-aware feature selection, pool 25/200/500, batch-size grid, length-aware batching, INT8, ONNX Runtime, distillation, learned score fusion, listwise objectives, random-vs-mixed ablation, alternative learning-rate grid and dynamic/model-based hard mining. Revisit only when observed validation errors or deployment feasibility justify the cost. The single targeted quality follow-up may use Ettin 68M, model-based hard mining, a lower learning rate or a truncation remedy; choose based on evidence, not test performance.

## 7. Artifacts and implementation boundaries

Reuse existing loaders, serializers, evaluation and benchmark utilities. Keep retrieval configs, frozen pools and previous artifacts unchanged. Store reranker configuration, pair scores, ranked predictions, per-query and aggregate metrics, training manifests/checkpoints and environment metadata in separate R6 outputs. Record omitted runs and limitations. Use minimal correctness checks for pool membership, pair-score alignment, finite scores, deterministic ties, split isolation and metric consistency. Do not create a large new EDA or duplicate existing test suites.
