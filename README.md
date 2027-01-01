# Early Warnings in Higher Education

An AI4ALL Ignite project comparing how well Logistic Regression and a Decision Tree classify students as **Dropout**, **Enrolled** or **Graduate** using information available at two points in their first year. The Streamlit app lets you edit a sample, compare model scores and inspect confusion matrices and feature importance.

**Educational use only. Never use these predictions to make consequential decisions about students.**

## Run locally

From the repository root, use Python 3.12 or 3.13. The development requirements include the runtime packages.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python audit_data.py
python -m pytest -q
python model.py
python evaluate.py
streamlit run app.py
```

Alternatively, run `docker compose up --build` and open [localhost:8501](http://localhost:8501). The image trains and evaluates during the build. See [Deployment](DEPLOYMENT.md) for troubleshooting.

## What changes after semester two?

Early warning uses 24 enrollment fields and six first-semester measurements. Full information adds six second-semester measurements and gives a retrospective comparison. Both modes classify status at the normal end of the degree. Enrolled means the student was still enrolled at that point.

On the same 885 historical test rows, early Logistic Regression identified **195 of 284 dropouts**, three fewer than its full counterpart. The early tree identified **189**, eight fewer than its full counterpart. The early tree raised fewer false alerts than early Logistic Regression (53 versus 61) and missed six more dropouts.

| Cutoff | Model | CV macro-F1 ± SD | Test macro-F1 | Accuracy | Balanced accuracy | Dropout precision | Dropout recall | Enrolled recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Early | Logistic Regression | 66.17 ± 1.90 | 63.66 | 67.68 | 64.36 | 76.17 | 68.66 | 51.57 |
| Early | Decision Tree | 63.85 ± 2.12 | 63.80 | 67.23 | 64.88 | 78.10 | 66.55 | 56.60 |
| Full | Logistic Regression | 70.04 ± 1.47 | 66.00 | 69.94 | 66.94 | 77.34 | 69.72 | 55.97 |
| Full | Decision Tree | 67.24 ± 0.75 | 68.35 | 71.86 | 69.52 | 82.08 | 69.37 | 62.26 |

All values are percentages. CV shows five training-fold scores summarized by their mean and population standard deviation. Other columns use the held-out rows. **Earlier development already examined the test split.** The results support paired comparisons on this dataset and may overstate performance on new cohorts.

### Comparison with the original code

We replayed the [original revision](https://github.com/DineshM4/Early-Warnings-in-Higher-Education/tree/3febad4) and two earlier commits on the same split. Changes below are percentage points calculated before rounding.

| Model | Original accuracy → current | Change in macro-F1 | Missed dropouts, original → current |
|---|---:|---:|---:|
| Early Logistic Regression | 70.28% → 67.68% | −2.85 | 89 → 89 |
| Full Logistic Regression | 74.69% → 69.94% | −4.76 | 82 → 86 |
| Full Decision Tree | 71.64% → 71.86% | +0.35 | 87 → 87 |

The original code had no early tree. The historical 74.7% accuracy reproduces for full Logistic Regression. Balancing alone raised **Enrolled recall** from 33.33% to 64.15% for Logistic Regression and from 33.96% to 59.75% for the tree. Both detected fewer dropouts after that change. [The baseline audit](PLAN.md#2-existing-repository-and-measured-baseline) includes the per-class results, matrices and environment details.

## How evaluation works

1. **Load and split.** `data_quality.py` normalizes headers and labels, validates numeric input and removes exact duplicates. `model.py` uses a stratified 80/20 split with seed 42. All experiments reuse five shuffled, stratified folds on the 3,539 training rows.
2. **Build features.** `features.py` selects named raw fields before deriving approved units divided by enrolled units. Zero enrollment gives zero when both counts are known. Missing operands stay missing for imputation. Only Full computes the second grade minus the first. Every fold fits its own median and most-frequent imputers and encoder. Unknown categories are ignored. Only Logistic Regression uses standardization.
3. **Select and freeze.** The [experiment matrix](PLAN.md#9-benchmark-and-experiment-matrix) compares 32 combinations across cutoffs and families. The primary metric is macro-F1 because each class contributes equally and both false positives and missed cases matter. Logistic Regression uses L-BFGS, L2 regularization (`alpha=1`) and at most 1,000 iterations. The Gini tree has maximum depth 5. Both use seed 42.
4. **Evaluate.** For each family, compare balanced and unweighted candidates with all nine nominal fields one-hot encoded. Choose by early CV macro-F1 and carry that weighting into Full for a matched comparison. Both families selected balanced weights. Refit four pipelines on all training rows. `evaluate.py` reloads them without refitting, verifies the split and generates test metrics and explanations.

### What the controlled comparisons showed

Mean changes in training-fold macro-F1, in percentage points. Each row changes one factor relative to its specified control.

| Change | Early logistic | Early tree | Full logistic | Full tree |
|---|---:|---:|---:|---:|
| Balance classes on original codes (B − A) | +5.09 | +2.87 | +2.73 | +2.42 |
| Add available ratios (C − B) | −0.01 | +1.48 | −0.05 | +0.38 |
| Add grade delta alone (D − B) | — | — | +0.03 | −0.06 |
| Encode marital status and course (F − B) | +0.59 | +0.63 | +0.62 | −0.22 |
| Expand two encoded fields to nine with engineered features (H − G) | −1.39 | +0.66 | −1.26 | +0.16 |

The two-field recipe scored higher for Logistic Regression. The preselected candidates encode all nominal fields to avoid imposing numerical order on occupation, qualification and other identifiers. This choice cost predictive performance for Logistic Regression. The full LR validation accuracy changed from 74.40% to 75.36% when adding the two encoded fields to the engineered inputs, then fell to 74.17% with broader encoding. These results do not establish the cause of the decline.

## Artifacts and interpretation

Training writes four complete joblib pipelines, `cv.json` and a versioned environment and file manifest under `artifacts/`. Evaluation adds `metrics.json` with all class metrics, weighted F1, confusion matrices and SHAP rankings, plus 12 charts under `artifacts/plots/`. Pass the same `--output DIRECTORY` to both scripts to compare independent runs. Streamlit reads the default directory.

The leading mean absolute SHAP feature for Logistic Regression shifts from first- to second-semester approved units. For the tree the leading feature shifts from the first to the second approval ratio. Linear SHAP explains class decision scores and Tree SHAP explains class probabilities. Compare ranks within a family. These associations cannot show that changing a feature would change a student's outcome.

## Data and limitations

The checked-in [UCI dataset](https://doi.org/10.24432/C5MC89) comes from Realinho, Vieira Martins, Machado and Baptista (2021), *Predict Students' Dropout and Academic Success*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It covers multiple degree programs at one Portuguese institution. The audit found 4,424 rows, 36 predictors, no missing cells and no duplicate records. Graduate accounts for 2,209 rows, Dropout for 1,421 and Enrolled for 794.

The [source's feature groups](https://valoriza.ipportalegre.pt/piaes/features-info-stats.html) treat socioeconomic and macroeconomic fields as enrollment information. Individual observation dates and exit dates are unavailable, so actual intervention lead time is unknown. Some students may already have left by a cutoff. Scores are uncalibrated, examples can include training rows and sensitive fields may reflect inequities. Performance across institutions, cohorts and demographic groups remains unverified.

## Team and fork contributions

The [original AI4ALL Ignite project](https://github.com/Rishab-rt/Early-Warnings-in-Higher-Education) includes work by Rishab / Rishab-rt, Dinesh Kumar Madasamy, Karthik Voruganti, Wilcy Victoria Lora, Sai Srujana Sri Vangapandu, Nola Olaniyi and Joshua Felipe Shields. The original repository has no explicit code license.

Dinesh's earlier contributions include confusion matrices and SHAP, class weighting, and curricular and categorical features. This DineshM4 fork adds fold-specific pipelines, explicit prediction cutoffs, controlled comparisons, the early tree, consistent sample editing, verified artifacts, regression tests and CI. The [approved plan](PLAN.md) records the pre-implementation audit and decisions.
