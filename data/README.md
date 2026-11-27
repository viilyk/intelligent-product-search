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

### Directory Structure

- `raw/` — original, immutable datasets.
- `interim/` — intermediate data transformations.
- `processed/` — datasets prepared for modeling and evaluation.

Dataset files are excluded from version control. Original data must not be modified in place.