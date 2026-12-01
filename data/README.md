# Data

## WANDS (Wayfair ANnotation Dataset)

**Source:** https://github.com/wayfair/WANDS

**License:** MIT

**Reference:** Chen et al. (2022). WANDS: Dataset for Product Search Relevance Assessment. ECIR 2022.

### Download

Run the following commands from the repository root:

```bash
mkdir -p data/raw/wands

for file in product query label; do
    curl -fL "https://raw.githubusercontent.com/wayfair/WANDS/main/dataset/${file}.csv" \
        -o "data/raw/wands/${file}.csv"
done
```

### Overview

WANDS is a product-search relevance benchmark released by Wayfair. The original release contains 480 English queries, 42,994 products and 233,448 annotation records.

### Official Documentation

- [Official repository and schema][repo]
- [Original paper][paper]
- [Annotation guidelines][guidelines] (detailed rules have not been reviewed for this document)

### Data Schema

| File | Fields |
|---|---|
| `query.csv` | `query_id`, `query`, `query_class` |
| `product.csv` | `product_id`, `product_name`, `product_class`, `category_hierarchy`, `product_description`, `product_features`, `rating_count`, `average_rating`, `review_count` |
| `label.csv` | `id`, `query_id`, `product_id`, `label` |

Product metadata includes textual descriptions, taxonomy, attributes and aggregate customer feedback. The documented separators are `/` for the category hierarchy and `|` between attribute entries.

### Dataset Construction

Source: [paper][paper], Sections 3–5 and 7.

- **Queries:** stratified sampling from Wayfair's US search logs (Q1 2021), considering acquisition source, engagement and historical query frequency.
- **Products:** candidate selection using clicks, cart additions, Solr and neural retrieval; no dedicated easy-negative sampling.
- **Cross-referencing:** iterative expansion of judged pairs using retrieval and predicted product classes. Mining stopped at a 5% Exact yield threshold.
- **Query class:** prediction from Wayfair's proprietary neural query classifier, previously validated in an A/B test.

### Relevance Judgments

| Label | Meaning |
|---|---|
| Exact | Full query satisfaction |
| Partial | Target entity matches, but some modifiers are unmet |
| Irrelevant | No relevant match |

Human judgments were consolidated by majority voting over up to three ratings. Reported Cohen's kappa increased from 0.467 to 0.826 over the annotation period (Section 5, Table 2). Individual votes are not exposed in the CSV schema.

#### Published Annotation Statistics

Source: Section 7.2, Table 5. Percentages refer to the original release.

| Stage | Exact | Partial | Irrelevant |
|---|---:|---:|---:|
| Initial pool | 18,018 (36.48%) | 28,857 (58.43%) | 2,515 (5.09%) |
| Iterative mining | 7,596 (4.12%) | 117,776 (63.99%) | 58,686 (31.88%) |

## Directory Structure

- `raw/` — original, immutable datasets.
- `interim/` — intermediate data transformations.
- `processed/` — datasets prepared for modeling and evaluation.

Dataset files are excluded from version control. Original data must not be modified in place.

[repo]: https://github.com/wayfair/WANDS
[paper]: https://easychair.org/publications/preprint/j2D4/download
[guidelines]: https://github.com/wayfair/WANDS/blob/main/Product%20Search%20Relevance%20Annotation%20Guidelines.pdf
