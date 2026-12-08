# Intelligent Product Search & Ranking System

## Overview

This project retrieves and ranks products for natural-language shopping queries over a fixed e-commerce catalog. It combines a custom BM25 inverted index with exact cosine search over pretrained E5 embeddings, merges their candidate rankings, and reranks the resulting pool with an Ettin cross-encoder. A second fusion step combines the retrieval and cross-encoder ranks. The repository includes retrieval and evaluation libraries, reproducible experiment runners, and a CPU/GPU workflow for offline evaluation.

## Key Results

The Wayfair WANDS benchmark contains **42,994 products** and **480 search queries**. The held-out test contains **95 queries**.

| Pipeline | Test Full NDCG@10 | Absolute gain of final pipeline | Relative gain of final pipeline |
|---|---:|---:|---:|
| Original BM25 (S1) | 0.6469 | +0.1307 | **+20.21%** |
| Optimized BM25 (S4) | 0.6884 | +0.0893 | **+12.96%** |
| D3 E5 dense | 0.7112 | +0.0664 | +9.34% |
| H2 hybrid retrieval | 0.7669 | +0.0107 | +1.40% |
| **H2 + Ettin 400M with weighted RRF, budget 100** | **0.7777** | — | — |

![Horizontal bar chart of held-out Full NDCG@10 for original BM25 (0.6469), optimized BM25 (0.6884), E5 dense (0.7112), H2 hybrid (0.7669), and the frozen final pipeline (0.7777).](docs/experiments/figures/ranking/held-out-ndcg10.png)

S1 is the original product-name-only BM25 baseline. Its held-out result comes from a supplementary evaluation of the previously defined configuration. S4 is the optimized sparse baseline. [Supplementary S1 comparison](docs/experiments/08_held_out_test_evaluation.md#supplementary-historical-baseline)

From S1 to H2 hybrid retrieval, **Strict Recall@50 rose from 0.4011 to 0.5962 (+48.65%)** and **Strict Recall@100 rose from 0.5282 to 0.7203 (+36.37%)**. These relative gains measure candidate generation before reranking.

The paired 95% confidence interval for the final pipeline’s absolute gain over H2 was **[−0.0024, +0.0247]**, which includes zero. A budget-50 Ettin 400M configuration reached 0.7831 on test. The budget-100 pipeline remains the final configuration because it was selected on validation. [Held-out evaluation](docs/experiments/08_held_out_test_evaluation.md)

## System Architecture

```mermaid
flowchart TD
    C["WANDS product catalog"] --> P["Field selection and text preprocessing"]
    P --> I["Inverted index"]
    P --> E["E5 catalog embeddings"]
    P --> T["F5/R1 product text"]
    Q["Raw search query"] --> S["Sparse BM25"]
    Q --> D["E5 query embedding and exact cosine search"]
    I --> S
    E --> D
    S --> H["H2 candidate generation · RRF"]
    D --> H
    H --> K["Top 100 candidates"]
    K --> X["Ettin 400M cross-encoder"]
    Q --> X
    T --> X
    K --> F["Final weighted RRF"]
    X --> F
    F --> R["Ranked search results"]
```

- **Sparse retrieval** indexes token postings and document lengths for BM25 scoring. **Dense retrieval** embeds queries and searches a cached matrix of normalized product embeddings.
- **Hybrid retrieval** merges the sparse and dense top-500 rankings using reciprocal rank fusion (RRF) and retains up to 100 candidates.
- **Reranking** scores raw queries paired with product name, description, and key–value attributes. Ettin uses a 256-token limit with product-only truncation. Final weighted RRF uses `k=60` and cross-encoder weight `0.4`, with ascending product ID for exact ties. [Implementation and interfaces](docs/architecture.md) · [Frozen configuration](docs/experiments/07_cross_encoder_reranking.md#17-quality-lock-and-held-out-handoff)

## Dataset and Evaluation

WANDS supplies human judgments graded **Exact**, **Partial**, or **Irrelevant**. Unjudged pairs remain distinct from explicit negatives. Equivalent query intents stay together in the fixed group-aware split of **289 train**, **96 validation**, and **95 test** queries. Candidate generation searches the complete catalog without judgments. Configuration selection uses validation, and test is reserved for final evaluation. [Dataset documentation](data/README.md) · [Experimental protocol](docs/experimental_protocol.md)

Retrieval reports strict and broad Recall and R-cap. Ranking reports catalog-normalized Full NDCG and the Pool NDCG, Oracle NDCG, and judgment-coverage diagnostics. Main test differences use 10,000 paired query-group bootstrap samples for 95% confidence intervals. [Held-out evaluation](docs/experiments/08_held_out_test_evaluation.md)

## Technical Highlights

- **Sparse search and product representation** — built an inverted index and BM25 scorer, and evaluated preprocessing, product fields, category metadata, and field weighting.
- **Dense retrieval and adaptation** — cached pretrained transformer embeddings for exact cosine retrieval. Compared random and retrieval-mined graded training packs for E5 bi-encoder adaptation using a pairwise logistic ranking objective.
- **Hybrid and cross-encoder ranking** — evaluated rank fusion and normalized score fusion, compared MiniLM and Ettin checkpoints, and tested gain-weighted pairwise and soft-target BCE fine-tuning. The tested supervised runs did not improve validation Full NDCG@10 over their matched pretrained references.
- **Computational evaluation** — measured CPU retrieval latency and memory in isolated workers, and scored deduplicated query–product pairs on Kaggle Tesla T4. [Retrieval results](docs/experiments/06_retrieval_results.md) · [Cross-encoder experiments](docs/experiments/07_cross_encoder_reranking.md)

## Repository Structure

```text
src/intelligent_product_search/
  preprocessing/   Query tokenization and product serialization
  retrieval/       BM25, dense indexes, hybrid retrieval, and fusion
  evaluation/      Ranking metrics, aggregation, and paired bootstrap
  benchmarking/    Timing, memory, and environment utilities
configs/            Sparse and dense experiment configurations
scripts/            Indexing, retrieval, benchmarking, and evaluation runners
notebooks/          Analysis and Kaggle scoring or training workflows
tests/              Data, retrieval, evaluation, and runner tests
docs/               Protocols, architecture, and experiment reports
results/            Evaluation outputs and provenance
```

[Experimental protocol](docs/experimental_protocol.md) · [Architecture](docs/architecture.md) · [Retrieval results](docs/experiments/06_retrieval_results.md) · [R6 reranking protocol](docs/experiments/07_cross_encoder_reranking.md) · [R7 held-out evaluation](docs/experiments/08_held_out_test_evaluation.md)

## Reproducibility

**Local CPU setup.** The dependency snapshot was verified with CPython 3.11 on macOS x86_64. From the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -c requirements-lock.txt -e '.[dev]'
.venv/bin/python -m pip check
```

Download WANDS to `data/raw/wands/` using the [dataset instructions](data/README.md). Restore the frozen files in `data/splits/`, or generate them with `.venv/bin/python scripts/create_splits.py` when they are absent. The loaders verify the data and split fingerprints. To run the S4 validation baseline in a fresh output directory:

```bash
.venv/bin/python scripts/run_sparse.py \
  --config configs/sparse/s4_f5-c_v_k1.5_b0.25.json \
  --output-dir /tmp/wands-s4-validation
```

**Held-out replay.** Restore the saved validation inputs referenced by the [R7 manifest](results/final_evaluation/r7/evaluation_manifest.json), including the S4 validation report under `artifacts/r1_r2_readiness/selected_s4/`. The CPU stage uses the `d3_e5_f5` and `d4_e5_f7` catalog caches under `results/dense/catalog_indexes/`. Raw data, local caches, and transfer bundles are stored separately from source code. If the caches are absent, encode them from the saved configs with access to the pinned E5 checkpoint. [Catalog cache format](docs/architecture.md#dense-catalog-encoding)

```bash
.venv/bin/python scripts/encode_catalog.py \
  --config configs/dense/d3_e5_f5.json \
  --config configs/dense/d4_e5_f7.json
```

1. In a workspace with a fresh R7 output directory, run `.venv/bin/python scripts/run_r7_evaluation.py` to prepare frozen candidate pools and `results/final_evaluation/r7/r7-input.zip`.
2. Attach the ZIP as a private Kaggle dataset and run [the held-out scoring notebook](notebooks/13_held_out_test_scoring.ipynb) on **Tesla T4** with Internet enabled. Its dependency cell installs the pinned GPU scoring packages separately from the local CPU environment.
3. Save the downloaded `r7-scores.zip` under `results/final_evaluation/r7/` and run the local evaluator:

```bash
.venv/bin/python scripts/run_r7_evaluation.py \
  --scores results/final_evaluation/r7/r7-scores.zip
```

The scorer verifies the input checksums. The evaluator verifies the frozen configuration and pair coverage before loading test judgments. [R7 results and provenance](docs/experiments/08_held_out_test_evaluation.md#scoring-and-reproducibility)

## Limitations and Future Work

WANDS has incomplete judgments and limited labeled query diversity. The evaluation measures generalization to unseen queries over a fixed catalog. Supervised adaptation did not improve the tested pretrained baselines. Comparable end-to-end CPU reranking benchmarks remain pending, so efficiency-oriented pipeline selection is open.
