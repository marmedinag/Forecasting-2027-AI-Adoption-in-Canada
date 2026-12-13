# Forecasting AI Adoption in Canada: An OLS-Based Framework for Strategic Industry Prioritization

**Author:** Olga Mariana Medina Gallardo  
**Institution:** HEC Montréal  
**Course:** Quantitative Methods — Fall 2026  
**Professor:** Thierry Warin  
**Date:** December 13, 2026

## 1. Research objective

This individual research paper examines the following question:

> Which Canadian industries are projected to lead AI adoption toward 2027, and how can their economic scale and direct exposure to US technology services inform domestic AI business development?

The study combines AI adoption projections, industry economic scale, and direct exposure to US information technology services to construct an exploratory industry prioritization framework for Canadian businesses and policymakers.

## 2. Data

The analysis uses publicly available data from Statistics Canada and the OECD. All analysis inputs are stored locally in `data/raw/`, so the reproduction workflow does not require live data downloads.

| Dataset | Source and identifier | Local file |
|---|---|---|
| AI use, Q2 2024 | [Statistics Canada 33-10-0825-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3310082501) | `Raw_2024.csv` |
| AI use, Q2 2025 | [Statistics Canada 33-10-1004-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3310100401) | `Raw_2025.csv` |
| AI use, Q2 2026 | [Statistics Canada 33-10-1167-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3310116701) | `Raw_2026.csv` |
| Planned AI use, Q3 2026 | [Statistics Canada 33-10-1207-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3310120701) | `Raw_Q3_2026_Canada.csv` |
| GDP by industry, 2025 | [Statistics Canada 36-10-0711-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3610071101) | `gdp_canada_2025.csv` |
| ICIO, 2024 projected tables | [OECD ICIO, 2026 edition](https://www.oecd.org/en/data/datasets/global-value-chain-data-across-trade-multinationals-and-services.html) | `2024_SML.csv` |

The datasets were downloaded on November 10, 2026, as documented in the paper. Statistics Canada data are subject to the Statistics Canada Open Licence; OECD data are subject to the OECD Terms and Conditions and applicable dataset-specific restrictions. See Table 1 of the paper for provenance. The source identifiers, download date and licences above provide the data provenance summary. A separate `provenance.csv` should also accompany the final submission; its presence has not yet been verified.

### Panel construction

The cleaned dataset contains 478 province–industry–year observations covering 16 NAICS industries, ten provinces, and three annual periods (2024–2026). Non-profit categories, non-affirmative responses, and observations without valid numerical estimates are excluded. Adoption percentages are converted to proportions.

Two of the 480 possible combinations are missing:

- Prince Edward Island — Mining, quarrying, and oil and gas extraction (2024).
- Prince Edward Island — Information and cultural industries (2025).

Local data-preparation checks confirmed 478 observations; the missingness diagnostic reported zero duplicate province–industry–year keys. Published survey estimates, rather than firm-level microdata, are used; each observation receives equal weight in OLS.

## 3. Methodology

Ordinary Least Squares (OLS) is the principal predictive method. AI adoption is the dependent variable, with a linear year trend and additive industry and province indicators as predictors.

The analysis includes:

- Comparative evaluation against Ridge, Lasso, and ElasticNet using a 70/30 random split (random seed 7), five-fold cross-validation for regularization tuning, and training-fold feature standardization.
- Matched temporal validation: fit on 2024–2025 and evaluate persistence, drift, additive OLS and OLS with industry-specific trends on the same 159 province–industry observations in 2026. The drift benchmark extrapolates the previous annual change; the one cell missing 2024 data uses the pooled 2024–2025 change. All four predictions are clipped to [0, 1] for this comparison.
- Supplementary specification checks: industry-by-year interactions, an exploratory joint Wald test, Ridge with interactions, and cluster-robust inference for the interaction model. The additive OLS remains the principal specification for parsimony and interpretability with only three annual periods.
- Breusch–Pagan testing, HC3 standard errors, Cook's distance, and confidence intervals for projected conditional mean adoption.
- Final OLS estimation using all 478 observations to project 160 province–industry combinations for 2027.
- Adoption-adjusted economic scale, calculated by multiplying projected adoption proportions by 2025 industry GDP and aggregating across provinces.
- Direct US IT services exposure, calculated from OECD ICIO intermediate purchases from USA_J62_63 relative to Canadian industry gross output.
- Median-based strategic classification using adoption-adjusted economic scale and direct US IT services exposure; an exploratory Spearman correlation assesses H3 across the 16 industries.
- Supplementary external consistency check against Q3 2026 planned AI use, averaged across the ten provinces. Survey intentions are not realized 2027 adoption.
- Consolidated Table 3 and Figure A5, generated directly from the historical panel, projected conditional means and strategic classification.

GDP, OECD exposure, and Q3 planned adoption do not enter the OLS estimation.

## 4. Repository structure

```text
final-paper-mariana-medina/
├── README.md
├── requirements.txt
├── .gitignore
├── run_all.py                  # One-command reproduction launcher
├── data/
│   ├── raw/                    # Cached analysis inputs
│   └── processed/              # Cleaned and harmonized datasets
├── scripts/
│   ├── 01_data_preparation.py
│   ├── 02_data_preparation.py
│   ├── 03_eda.py
│   ├── 04_model_selection.py
│   ├── 05_predict_canada_2027.py
│   ├── 06_market_sizing.py
│   ├── 07_summary_and_charts.py
│   ├── 08_build_us_tech_dependency.py
│   ├── 09_merge_and_strategy.py
│   ├── 10_q3_validation_canada.py
│   ├── 11_paper_outputs.py
│   └── diagnostics/
│       ├── check_missing_480.py
│       ├── check_overfitting.py
│       ├── diagnostics_and_baseline.py
│       ├── temporal_validation.py     # Earlier exploratory diagnostics
│       ├── temporal_validation_matched.py  # Final matched comparison
│       └── inspect_oecd.py
└── outputs/
    ├── tables/
    ├── figures/
    └── run_all.log             # Generated execution log
```

The tree shows the analytical files and the canonical launcher name for submission. Optional inspection scripts and duplicate missingness diagnostics are not required by the launcher. The local `_backup_scripts/` directory is excluded from version control; `fix_paths.py` is a migration utility, not part of reproduction. Include the final paper PDF and the separate provenance file in the submission.

## 5. Reproduction instructions

### Environment setup

The complete 16-script pipeline was successfully run locally with Python 3.12.10 on Windows. From the repository root, create an environment and install the documented dependencies:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### One-command reproduction

Use the **updated 16-step launcher**. The successful local run used `run_all_updated.py`. For the final repository, rename that file to `run_all.py`, replacing the earlier 14-step launcher. If you have not renamed it yet, run `python run_all_updated.py` instead.

After installing the dependencies, run the complete analysis from the repository root:

```bash
python run_all.py
```

The launcher uses the active Python interpreter, checks all six cached raw inputs and required scripts, creates the output directories if needed, and runs the 16 analysis and diagnostic scripts in dependency order. It uses a noninteractive Matplotlib backend (`Agg`) so that plot windows do not block execution. Script output is displayed in the terminal and saved to `outputs/run_all.log` (replaced on each run).

The launcher stops at the first script failure, missing or stale principal output, or failed row-count check, and returns a nonzero exit code. It checks that the historical panel contains 478 rows with unique province–industry–year keys and that the prediction file contains 160 rows. Existing generated files are overwritten by the analysis scripts as usual; the launcher does not delete cached data or modify analytical source code.

The same execution sequence can also be run manually for debugging:

```bash
python scripts/01_data_preparation.py
python scripts/02_data_preparation.py
python scripts/diagnostics/check_missing_480.py
python scripts/03_eda.py
python scripts/04_model_selection.py
python scripts/05_predict_canada_2027.py
python scripts/diagnostics/check_overfitting.py
python scripts/diagnostics/diagnostics_and_baseline.py
python scripts/diagnostics/temporal_validation.py
python scripts/diagnostics/temporal_validation_matched.py
python scripts/06_market_sizing.py
python scripts/07_summary_and_charts.py
python scripts/08_build_us_tech_dependency.py
python scripts/09_merge_and_strategy.py
python scripts/10_q3_validation_canada.py
python scripts/11_paper_outputs.py
```

Use `temporal_validation_matched.py` and its exported metrics for the temporal comparison reported in the paper. The earlier `temporal_validation.py` and `check_overfitting.py` are retained as supplementary diagnostics; their RMSEs are not part of the harmonized four-model comparison.

The optional `scripts/diagnostics/inspect_oecd.py` script inspects the OECD source structure and is not needed for the main reproduction run. The duplicate missingness diagnostics are also excluded.

Scripts use repository-relative paths. Generated tables and figures are written to `outputs/tables/` and `outputs/figures/`; intermediate datasets are written to `data/processed/`.

### Reproduction status

On December 13, 2026, the updated launcher successfully executed all 16 scripts in a local Python 3.12.10 virtual environment. The execution log confirmed that the principal outputs were regenerated, the historical panel contained 478 unique observations, and the 2027 prediction file contained 160 rows. The matched temporal comparison, H3 correlation, Table 3 and Figure A5 were also generated successfully.

The successful run ended with:

```text
PIPELINE COMPLETE: 16/16 scripts executed successfully.
Principal output files were regenerated; panel and prediction row counts passed.
```

The execution log is written to `outputs/run_all.log`. The launcher checks execution, regeneration of specified outputs and row counts; it does not automatically verify every numerical estimate against the manuscript. Reproduction from an independent clean clone and dependency installation in a fresh environment have not yet been verified.

The current `requirements.txt` is the broader course environment and specifies minimum package versions rather than an exact lockfile. For exact environment documentation, record the package versions from the environment that successfully reproduces the paper (`python -m pip freeze`). The OECD input must be present at the exact path `data/raw/2024_SML.csv` with the current scripts. If the file must be compressed for repository hosting, update its readers and the launcher's input check consistently, and verify the applicable data redistribution conditions.

## 6. Expected results

The following checkpoints are drawn from the paper and the successful local execution log. Values are rounded as in the paper; they have not been independently verified from a clean clone.

| Metric | Reported value |
|---|---:|
| Cleaned historical observations | 478 |
| Missing province–industry–year combinations | 2 |
| Duplicate province–industry–year keys | 0 |
| 2027 province–industry projections | 160 |
| OLS random held-out RMSE | 0.0787 |
| OLS random held-out R² | 0.6075 |
| Common annual adoption trend | 6.25 percentage points |
| Information and cultural industries projected adoption | 46.19% |
| Professional, scientific and technical services projected adoption | 38.72% |
| Finance and insurance projected adoption | 38.56% |
| Median adoption-adjusted economic scale | CAD 27.17 bn |
| Median direct US IT services exposure | 0.1565% |
| H3 Spearman rank correlation | 0.0397 |
| H3 exploratory p-value | 0.8838 |
| Q3 consistency check, Pearson correlation | 0.9438 |
| Q3 consistency check, Spearman rank correlation | 0.9118 |

### Matched temporal validation (2026)

All four models use the same 159 held-out province–industry observations. RMSE is expressed in adoption proportions (0.0992 corresponds to 9.92 percentage points).

| Model | RMSE | RMSE reduction vs. persistence |
|---|---:|---:|
| Persistence | 0.1228 | — |
| Drift | 0.1396 | −13.70% |
| Additive OLS (principal model) | 0.0992 | 19.22% |
| Interaction OLS | 0.0921 | 25.02% |

The principal model outperforms both simple benchmarks. The interaction specification performs better over this single horizon, but this does not establish sustained forecasting superiority. The exploratory Ridge interaction RMSE of 0.0869 comes from a separate diagnostic exercise and is not directly part of the matched comparison.

### Strategic results

The final matrix uses the median economic scale and median direct US exposure as thresholds. Each quadrant contains four industries:

| Quadrant | Industries |
|---|---|
| Q1 — Competitive Capture / Substitution | Finance, professional services, health care, information and cultural industries |
| Q2 — Domestic Greenfield | Real estate, manufacturing, construction, wholesale trade |
| Q3 — Specialized Tech Niche | Administrative and support services, accommodation and food, other services, arts and entertainment |
| Q4 — Low Priority | Retail trade, mining and oil and gas, transportation, agriculture |

The labels describe relative positions in an exploratory screening framework, not definitive investment or procurement recommendations. H3 receives no statistical support in the exploratory Spearman test; this does not establish the absence of an association.

### Principal output files

| File | Description |
|---|---|
| `data/processed/clean_ai_adoption.csv` | Cleaned historical panel |
| `data/processed/us_tech_dependency_by_naics.csv` | Harmonized direct US IT services exposure indicator |
| `outputs/tables/canada_2027_predictions.csv` | Province–industry adoption projections |
| `outputs/tables/industry_2027_confidence_intervals.csv` | Industry-level conditional mean confidence intervals |
| `outputs/tables/canada_2027_market_sizing.csv` | Adoption-adjusted economic scale |
| `outputs/tables/canada_2027_strategy_with_us_dep.csv` | Integrated strategic classification |
| `outputs/tables/canada_2027_q3_validation.csv` | Comparison with reported planned AI use |
| `outputs/tables/temporal_validation_matched_metrics.csv` | Final four-model temporal RMSE comparison |
| `outputs/tables/temporal_validation_matched_predictions.csv` | Actual adoption and four predictions for each of the 159 matched observations |
| `outputs/tables/table3_industry_prioritization.csv` | Table 3: observed 2026 adoption, projected 2027 adoption, 95% conditional-mean confidence intervals, economic scale, US exposure and quadrant for all 16 industries |
| `outputs/tables/table3_industry_prioritization.tsv` | Tab-separated version of Table 3 |
| `outputs/tables/table3_industry_prioritization.md` | Markdown version of Table 3 |
| `outputs/figures/canada_ai_vs_us_dependency.png` | Figure A3: projected adoption versus direct US exposure |
| `outputs/figures/figure_A5_strategic_matrix.png` | Figure A5: economic scale versus direct US exposure, with median thresholds and a logarithmic exposure axis |
| `outputs/run_all.log` | Complete execution log |
| `outputs/figures/` | Exploratory and strategic visualizations |

Legacy filenames containing `market_sizing` or `dependency` refer to adoption-adjusted economic scale and direct US IT services exposure, respectively; they do not imply actual AI market revenues or comprehensive technological dependency.

## 7. Limitations

The study is exploratory and predictive rather than causal. Only three annual periods are available, and the principal OLS imposes a common linear trend across industries and provinces. Interaction models indicate specification sensitivity. The random split does not account for panel dependence; temporal validation covers only one forecasting horizon, and 2026 observations also informed initial model selection. Equal weighting of published survey estimates does not account for differences in sampling precision or business counts. HC3 addresses heteroskedasticity but not potential within-panel error correlation; cluster-robust inference was estimated for the supplementary interaction model, not the principal additive OLS. Industry-level adoption rates are unweighted provincial averages, and the reported confidence intervals concern conditional means rather than realized future outcomes.

The economic-scale indicator is a synthetic measure based on projected adoption and 2025 GDP in chained 2017 Canadian dollars, not an estimate of AI expenditure or revenue. Chained-dollar aggregation and the inclusion of imputed housing services in real estate warrant caution. The OECD indicator measures direct US IT services purchases relative to gross output, not AI-specific or comprehensive technological dependency; the NAICS crosswalk is approximate and wholesale and retail share an exposure estimate. Q3 intentions are not realized adoption. The small industry sample and median thresholds limit inference from the strategic classification.

## 8. Authorship and LLM use

This is an individual research project, distinct from the team KNN for Agrigest paper. Large language models were used to assist with research design, Python debugging, methodological review, translation, and academic editing. The author is responsible for the analysis and manuscript.

The paper documents an instance in which an LLM incorrectly assumed a balanced panel of 480 observations. Local inspection of the source files and the missingness diagnostic (`scripts/diagnostics/check_missing_480.py`) established that two combinations were missing and that the valid panel contains 478 observations. See the paper's LLM Use Statement for further details.
