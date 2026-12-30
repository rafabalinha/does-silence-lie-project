# Does Silence Lie? Missingness Disparities as Indicators of Algorithmic Unfairness

Code and data to reproduce the study from scratch. Two experiments train Random Forests to predict credit default, with different amounts of missing training data for women and men:

- **Single feature:** missing values in `LIMIT_BAL` only (300 models).
- **All features:** exploratory; missing values across all 22 predictors (270 models).

The report describes the methodology and the findings.

## Install

Requires Python 3.12. The dataset is included.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python reproduce.py
```

This runs every stage from the raw data and stops if a check fails. It uses 8 processes. A local reproduction completed in 4.2 minutes with Python 3.12.3; runtime depends on the machine. To use fewer processes, change `n_jobs` in `config.json`; the results do not depend on it.

Existing results are never overwritten: to run again, move `results/` elsewhere.

## Results

Previously reproduced results are available directly in [`reference_results/`](reference_results/) (no code execution required):

- [Single-feature tables](reference_results/single_feature/analysis/tables.md)
- [All-features tables](reference_results/all_features/analysis/tables.md)
- [Comparative results](reference_results/comparison/comparison.md)
- [Figures (PNG and PDF)](reference_results/figures/)
- [Cross-validation scores](reference_results/setup/tuning/cv_results.csv) and [selected parameters](reference_results/setup/tuning/best_params.json)

These are outputs of the reproduced study, not inputs to the pipeline. Individual predictions, sample IDs, masks and run manifests are not distributed as reference outputs; they are generated locally when the experiment is run. `reference_results/` is kept separate so a fresh clone can execute without removing any published results.

A fresh run writes everything to `results/`:

| Path | Contents |
|---|---|
| `setup/` | Data split, selected parameters and pilot |
| `single_feature/analysis/tables.md` | Main tables of the single-feature experiment |
| `all_features/analysis/tables.md` | Main tables of the all-features experiment |
| `comparison/comparison.md` | Comparison of both experiments |
| `figures/` | All figures, as PNG and PDF |
| `*/analysis/tables/`, `comparison/*.csv` | Full-precision tables |
| `*/plan/`, `*/models/` | Planned samples and masks, metrics and predictions of every model |

Scientific rates and differences in CSV files use proportions; `.md` tables and figures use percentages and percentage points. Group A is women, group B is men, and the positive class is default. To check a new run, compare the corresponding scientific tables in `results/` and `reference_results/`. Timing columns and PDF metadata may differ between runs.

## Tests

```bash
python -m unittest discover -s tests
```

The tests need no previous results. They take about 2 minutes.

## Data

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `data/README.md`.
