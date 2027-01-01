# AI4ALL Ignite | Early Warnings in Higher Education

**Engineering plan for review · DineshM4 fork · Phase 0 complete**

## 1. Executive summary

The existing full-information Logistic Regression (LR) correctly classified **661 of 885 students (74.69%)**. Its first-semester counterpart classified **622 (70.28%)**. The live predictor only offers the former. It can also give inconsistent scores after a grade edit. The first priority is to give training, evaluation and the app a single, time-aware prediction path.

The reported **33% → 64% Enrolled recall** matches LR with balanced weights. The Decision Tree (DT) went from **33.96% to 59.75%** with that change. Both models missed more actual dropouts after balancing. Evaluate those trade-offs explicitly before choosing a configuration.

Keep the existing scripts, two model families and four Streamlit pages. Budget one focused day for a reproducible comparison, four complete pipelines, essential tests and a working demo. **Essential** items define the release, **Recommended** items follow if time permits, and **Optional** work can wait. All measurements below describe existing code. Sections 4–15 propose future work.

## 2. Existing repository and measured baseline

### Scope and provenance

- Inspected all 13 tracked files and the 36 commits reachable from `main`. The only remote is [DineshM4's repository](https://github.com/DineshM4/Early-Warnings-in-Higher-Education). Local `main` and `origin/main` point to `3febad4e0aaf0f613a3fdbcbe46b5fe21d02b2c4`. Keep [the original team repository](https://github.com/Rishab-rt/Early-Warnings-in-Higher-Education) unchanged. Preserve history and credit through normal commits on the fork after review.
- `data/data.csv` entered at `22b440e`. Its name, schema and dimensions match [Realinho et al., UCI dataset 697](https://archive.ics.uci.edu/dataset/697/predict%2Bstudents%2Bdropout%2Band%2Bacademic%2Bsuccess) ([DOI](https://doi.org/10.24432/C5MC89), CC BY 4.0). The repository records no download checksum. Use the checked-in bytes as the experiment input. The source covers multiple fields of study, so remove the STEM-only claim. The outcome is status at the normal end of the degree. “Enrolled” means still enrolled then.
- **Fingerprint** — 533,230 bytes, SHA-256 `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`. Semicolon-delimited, UTF-8 BOM, CRLF. Identical across the three measured revisions.
- **Audit** — 4,424 rows, 36 numeric or numeric-coded predictors and one target. No null cells, duplicate rows, duplicate predictor vectors, constant predictors or invalid labels. One trailing tab in the attendance header. In each semester 180 rows have no enrolled units and none has more approvals than enrollments.
- **Balance** — Graduate is 2.78 times as frequent as Enrolled. Stratification preserves the minority class.

| Class in output order | All | Share | Train | Test |
|---|---:|---:|---:|---:|
| Dropout (0) | 1,421 | 32.12% | 1,137 | 284 |
| Enrolled (1) | 794 | 17.95% | 635 | 159 |
| Graduate (2) | 2,209 | 49.93% | 1,767 | 442 |
| Total | 4,424 | 100% | 3,539 | 885 |

### What ran

Used separate temporary `git archive` exports. Ran the unchanged `model.py` and `evaluate.py` at each revision in environment A, plus `audit_data.py` at HEAD. Recomputed metrics from saved full-model predictions and repeated the exact transient early LR fit for unrounded counts. Repeated audit, training, evaluation and scoring in environment B. **All nine confusion matrices matched across environments.** Both passed `pip check`. These are replays, with no evidence of the original authors' exact runtime.

| Runtime | A · current requirements resolved | B · pins from `457c53a` |
|---|---|---|
| Platform | macOS 26.6.2 arm64, Python 3.13.7 | Same |
| NumPy / pandas / SciPy | 2.6.0 / 3.1.2 / 1.18.1 | 2.4.0 / 2.3.3 / 1.18.1 |
| scikit-learn / joblib / threadpoolctl | 1.10.0 / 1.6.0 / 3.8.0 | 1.9.0 / 1.5.3 / 3.8.0 |
| SHAP / matplotlib / seaborn / Streamlit | 0.54.1 / 3.11.2 / 0.13.2 / 1.69.0 | 0.52.0 / 3.11.1 / 0.13.2 / 1.55.0 |

Every run used stratified `train_test_split(test_size=0.2, random_state=42)` on the mapped target in CSV order. SHA-256 of ordered test positions as little-endian signed 64-bit integers was `ed2415f01f99ae5e09c7bb596b94edbb943cabd06d12c56ac0acb074ff2ed6bb`. LR used training-fitted `StandardScaler` on all columns, L-BFGS, C=1, max_iter=1000. DT used unscaled inputs, Gini, max_depth=5. Both set random_state=42. All other estimator settings used installed defaults.

| Run | Revision and change | Full / early input widths |
|---|---|---:|
| U | `c0dbb9a` before weighting, original numeric codes | 36 / 30 |
| W | `457c53a` changes only class weighting to `balanced` | 36 / 30 |
| HEAD | `3febad4` retains weighting and adds ratios, grade change and two one-hot fields from `96d0f67` | 60 / 52 |

### Reproduced scores on the historical test split

Early always means end of semester one. Full includes semester two. No early DT exists here. All scores are fractions rounded to four decimals. Balanced accuracy is mean class recall.

| Run | Scenario | Model | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---:|---:|---:|---:|
| U | Full | LR | 0.7684 | 0.6754 | 0.6826 | 0.7531 |
| U | Full | DT | 0.7559 | 0.6588 | 0.6725 | 0.7386 |
| U | Early | LR | 0.7345 | 0.6167 | 0.6120 | 0.7032 |
| W | Full | LR | 0.7288 | 0.7047 | 0.6927 | 0.7434 |
| W | Full | DT | 0.6949 | 0.6635 | 0.6555 | 0.7081 |
| W | Early | LR | 0.6960 | 0.6642 | 0.6562 | 0.7127 |
| HEAD | Full | LR | 0.7469 | 0.7188 | 0.7076 | 0.7581 |
| HEAD | Full | DT | 0.7164 | 0.6910 | 0.6799 | 0.7294 |
| HEAD | Early | LR | 0.7028 | 0.6744 | 0.6651 | 0.7178 |

Each class cell gives **precision / recall / F1**. The last column gives the raw confusion matrix, with actual classes as rows and predictions as columns, both in Dropout, Enrolled, Graduate order.

| Run | Dropout | Enrolled | Graduate | Matrix rows |
|---|---|---|---|---|
| U full LR | .7927 / .7676 / .7800 | .5248 / .3333 / .4077 | .8035 / .9253 / .8601 | `218 29 37 / 43 53 63 / 14 19 409` |
| U full DT | .8298 / .6866 / .7514 | .5567 / .3396 / .4219 | .7595 / .9502 / .8442 | `195 32 57 / 29 54 76 / 11 11 420` |
| U early LR | .7518 / .7465 / .7491 | .4308 / .1761 / .2500 | .7621 / .9276 / .8367 | `212 23 49 / 52 28 79 / 18 14 410` |
| W full LR | .8472 / .6831 / .7563 | .4080 / .6415 / .4988 | .8596 / .7896 / .8231 | `194 66 24 / 24 102 33 / 11 82 349` |
| W full DT | .8431 / .6056 / .7049 | .3785 / .5975 / .4634 | .8093 / .7873 / .7982 | `172 71 41 / 23 95 41 / 9 85 348` |
| W early LR | .8103 / .6620 / .7287 | .3586 / .5660 / .4390 | .8408 / .7647 / .8009 | `188 70 26 / 31 90 38 / 13 91 338` |
| HEAD full LR | .8211 / .7113 / .7623 | .4391 / .6352 / .5193 | .8753 / .8100 / .8414 | `202 59 23 / 30 101 28 / 14 70 358` |
| HEAD full DT | .8107 / .6937 / .7476 | .4059 / .6101 / .4874 | .8437 / .7692 / .8047 | `197 55 32 / 31 97 31 / 15 87 340` |
| HEAD early LR | .8091 / .6866 / .7429 | .3770 / .5786 / .4566 | .8375 / .7579 / .7957 | `195 63 26 / 28 92 39 / 18 89 335` |

### What the historical claims support

- **Weighting alone** moved full LR from 53 to 102 correct Enrolled predictions out of 159. DT went from 54 to 95, then 97 with the later bundle (61.01%). The 33% → 64% tree attribution is unsupported. Weighting cut correct Dropout detections by 24 for LR and 23 for DT. DT macro-F1 fell despite better Enrolled recall.
- **74.7%** reproduces to one decimal for full LR. The bundle recovered 16 correct predictions over W, still 19 below U. Full DT moved from 69.49% to 71.64%, consistent with the endpoints in `96d0f67`. That commit changed several features together. It cannot establish the contribution of ratios alone.
- **Earlier prediction** cost HEAD LR 39 correct predictions overall, including 7 fewer Dropout and 9 fewer Enrolled detections. Early Dropout precision was 80.91% versus 82.11% full. The early model missed 89 of 284 actual dropouts.
- **Unverified** — `data_quality.py` cites five-fold LR accuracy near 73.9% → 75.2%, roughly 70% with broader encoding, and overfitting. No fold assignments, scores or runnable CV protocol accompany those comments. Compare anew on training folds. A lower validation score alone cannot diagnose overfitting.

### How to replay the baseline

From the fork root, use a fresh shell with Python 3.13.7. These commands use B for comparable training across revisions. For the original evaluation run, substitute the A versions in the table. Keep exports separate to avoid loading artifacts from another revision.

```sh
work=$(mktemp -d)
python3 -m venv "$work/env"
. "$work/env/bin/activate"
git show 457c53a:requirements.txt > "$work/requirements.txt"
python -m pip install -r "$work/requirements.txt" scipy==1.18.1 threadpoolctl==3.8.0
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for rev in c0dbb9a 457c53a 3febad4; do
  mkdir "$work/$rev"
  git archive "$rev" | tar -x -C "$work/$rev"
  (cd "$work/$rev" && python audit_data.py && python model.py && python evaluate.py)
done
```

The scripts round classification reports and only print normalized early matrices. For exact scores, use `model.load()`, reload the three artifacts and predict on the corresponding raw DT and scaled LR test frames. For early LR, clone the LR and scaler, apply that revision's `early_warning_analysis` column filter and refit both on training rows. Use `classification_report(output_dict=True)`, `balanced_accuracy_score` and `confusion_matrix` on the same mapped labels. This extra measurement step disappears in phase 3.

## 3. Correctness issues and reusable work

| Area | Evidence and consequence | Priority |
|---|---|---|
| Cleaning | `clean_data` strips headers, coerces values, fills global medians, engineers features and calls `get_dummies` before splitting. No missing values and all 23 indicators occur in this training split, so there is no demonstrated score inflation here. Future validation data can still influence fitted transforms. Target nulls evade `dropna` validation, and target trimming depends on object dtype. | Essential |
| Training | Keep stratification, target ordering, train-only scaling and the unscaled tree. `model.py` and `evaluate.py` repeatedly score the same holdout. The latter rebuilds the split and independently trains an unsaved early LR. No CV, run metadata or tests exist. | Essential |
| Timing | Early evaluation correctly removes the six second-term fields, their ratio and `grade delta` today. A substring filter plus a special case lets future derived fields slip through. | Essential |
| Inference | `app.py` edits already engineered samples. Changing row position 1's first grade from 14 to 16 gave a Dropout score of 52.88% with stale delta versus 56.75% after recomputation. NumPy conversion drops column names. Three ages exceed the widget limit of 60. Row positions are labeled as student IDs. | Essential |
| Artifacts and plots | Separate pickles and fixed plot names can be mixed across runs. Keep the matrix helpers, SHAP explainers and multiclass handling. The app shows LR plots only. The generated full LR SHAP axis label clips at the right edge. | Essential |
| Packaging | `7d5d62f` removed all eight pins. Docker trains and evaluates at build time, copies the entire context and calls `curl` without explicitly installing it. The deployment guide lists an absent `.dockerignore`. README calls that guide empty, links upstream for cloning and implies real advising use. | Essential |

Streamlit AppTest in A opened all four current pages and completed the default prediction with generated artifacts. It emitted the feature-name warning and plotting/layout warnings. This checks the existing UI path only. Live server and Docker checks belong to phase 10.

## 4. Proposed architecture

**Essential · one named input schema per scenario.** Keep CSV parsing, header normalization, target validation, exact deduplication and audit statistics in `data_quality.py`. Reject missing or unknown targets before mapping. Report malformed numeric input separately from genuine missing values. Reserve distribution-dependent operations for the pipeline. Keep raw unencoded rows for EDA and sample selection.

Use a literal allowlist, with a test accounting for every source column. The [institution's feature groups](https://valoriza.ipportalegre.pt/piaes/features-info-stats.html) distinguish enrollment information from end-of-term performance. Use the 36 predictors in this CSV and UCI's schema. The institutional summary counts 35 and omits previous qualification grade.

| Available by | Fields and constraints |
|---|---|
| Enrollment (24) | Marital status, Application mode, Application order, Course, Daytime/evening attendance, Previous qualification, Previous qualification (grade), Nacionality, both parents' qualifications and occupations, Admission grade, Displaced, Educational special needs, Debtor, Tuition fees up to date, Gender, Scholarship holder, Age at enrollment, International, Unemployment rate, Inflation rate, GDP. Preserve CSV spelling. |
| First semester (6 more) | First-term curricular units credited, enrolled, evaluations, approved, grade and without evaluations. **Early** accepts these 30 raw fields only. |
| Second semester (6 more) | The analogous six second-term fields. **Full** accepts 36 fields and is retrospective relative to early warning. |
| Never supplied | Target, row index, precomputed ratios, grade delta, dummy columns and unclassified future fields. |

Treat time-varying financial and economic fields as enrollment snapshots following the source grouping. The CSV has no individual timestamps to validate that assumption. Exclude any such field from both modes if its as-of date cannot be supported for the intended data source. Outcomes may already have occurred by either cutoff. Without exit dates, the task measures status classification, with no verified intervention lead time.

**Essential · one scikit-learn Pipeline per model and cutoff.**

1. Select allowed columns **before** deriving features or fitting anything. Validate names, reject duplicates and missing required columns, and reorder consistently. An absent column is a schema error. A null cell follows the imputation policy. Project a sample to its mode before passing it to the predictor. Reject unexpected inputs at that boundary.
2. Reuse row-wise feature logic in an importable, joblib-safe transformer. Approval ratio = approved / enrolled per available semester. Known zero enrollment with zero approvals gives 0. Unknown operands yield missing. Reject negative counts or approvals above enrollment. Full-only grade delta = second grade − first grade, missing if either is unknown. Recompute on every transform. Never accept stale derived inputs.
3. Use `ColumnTransformer` with explicit columns and `remainder="drop"`. Median-impute quantities and derived values. Most-frequent-impute flags and categorical codes. Preserve application order as ordinal and binary flags as flags. Encode selected nominal codes with `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. Dense output is manageable for these dimensions and simplifies SHAP. Keep a fixed feature order per recipe.
4. Apply `StandardScaler` to LR's transformed matrix, including indicators to match historical scaling. Skip scaling for DT. Fit fresh pipelines on each fold. Save one complete fitted pipeline per scenario and family, with a single manifest connecting configurations, data and split fingerprints, versions, class order, feature names, metrics and plots. Load only trusted local artifacts. Refuse mismatched runs and give the rebuild command.

**Essential · explain and serve the same fit.** Transform training background and evaluation rows through the saved preprocessing steps. Pass the final estimator to `LinearExplainer` (LR, class decision scores) or `TreeExplainer` (DT, class probabilities). Use a deterministic training background for LR. Align `get_feature_names_out()` and `classes_` to SHAP axes, test both supported output layouts and verify additivity on a few rows. Retain counts and row-normalized matrices. Use consistent class colors, readable labels, tight export bounds and top features by mean absolute SHAP. Compare ranks within family across cutoffs. Units differ across families. Explain associations, avoid causal claims.

In Streamlit retain overview, audit, sample editing and evaluation. Default to Early. Select model and mode explicitly, reset incompatible widget state, hide later inputs in Early, validate grades 0–20 and support all observed ages 17–70. Display the cutoff, predicted class and three model scores in estimator order. Explain that class weighting can distort probability interpretation. Label examples by row position and warn they may be training rows. Compare four saved scorecards and corresponding plots. If an artifact is missing, disable only the affected action and show recovery steps. **Educational demonstration only. Never use for consequential student decisions.**

## 5. Proposed directory structure

Keep the flat layout. Add one small importable module so serialized transformations can be loaded outside a script's `__main__` context.

```text
data/data.csv
data_quality.py   audit_data.py   features.py
model.py          evaluate.py     app.py
tests/
  test_data.py    test_pipeline.py    test_evaluation.py    test_app.py
artifacts/        # ignored, manifest, CV data, pipelines, metrics and plots/
requirements.txt  requirements-dev.txt
Dockerfile        docker-compose.yml   .dockerignore   .gitignore
.streamlit/config.toml                .github/workflows/tests.yml
README.md         DEPLOYMENT.md        PLAN.md
```

## 6. File-by-file change list

| File | Change and engineering benefit | Priority |
|---|---|---|
| `data_quality.py`, `audit_data.py` | Keep the audit API and CLI. Separate deterministic cleanup from learned transforms and expose raw missingness so audits reflect source quality. | Essential |
| `features.py` (new) | Own named input groups, derivations, validation and preprocessing construction. A shared definition prevents UI and CV drift. | Essential |
| `model.py` | Centralize seeds, split positions, estimator factory and experiment settings. Run training-only CV, freeze choices, refit and persist four pipelines. Remove final-test reporting here. | Essential |
| `evaluate.py` | Keep report and plot helpers. Replace the early refit with loading verified pipelines. Share one metric function with CV, avoiding circular imports by keeping shared scoring in `model.py`. Export final results once. | Essential |
| `app.py` | Use raw named rows, manifest-aware caching, mode-specific validation and saved results. Preserve the four pages and eliminate manual scaling and duplicate labels. | Essential |
| `tests/test_data.py`, `tests/test_pipeline.py`, `tests/test_evaluation.py` | Exercise the boundary between data, folds, saved predictions and reports. | Essential |
| `tests/test_app.py` | Automate the manual mode-switch and edited-row smoke checks with Streamlit AppTest. | Recommended |
| `requirements.txt`, `requirements-dev.txt` | Pin tested direct versions compatible with Docker's Python 3.12, record resolved versions per run and isolate pytest as a development dependency. Verify wheels before selecting pins. | Essential |
| `.gitignore`, `.dockerignore`, `Dockerfile` | Ignore generated runs. Exclude Git metadata, environments, secrets, old pickles, plots and caches from the build. Keep build-time training and evaluation. Use Python's standard library for the health probe. | Essential |
| `README.md`, `DEPLOYMENT.md` | Document tested fork commands, data credit, results, limitations, team and contribution history. Remove unsupported cloud startup advice and stale references. | Essential |
| `.github/workflows/tests.yml` | Run pytest on Python 3.12 on pushes and pull requests without training a Docker image or needing secrets. | Recommended |
| `data/data.csv`, `docker-compose.yml`, `.streamlit/config.toml` | Retain unchanged. Check Compose port 8501 and existing theme/headless settings during verification. | Essential |

## 7. Phased roadmap

| Phase | Priority | Work product | Depends on | Budget |
|---|---|---|---|---:|
| 0 · Audit | Essential | History, data profile, replay, claim reconciliation and this plan | Complete | Done |
| 1 · Preprocessing | Essential | Split first, shared pipeline factory and training-only fits | 0 | 55 min |
| 2 · Availability | Essential | Explicit schema and safe derived features for both cutoffs | 1 | 40 min |
| 3 · Evaluation | Essential | Common folds, metrics, selection rules and result export | 1–2 | 65 min |
| 4 · Ablation | Essential | Controlled training-fold comparisons and trade-off table | 3 | 35 min |
| 5 · Scenarios | Essential | Freeze, refit and score four matched pipelines | 4 | 25 min |
| 6 · Explanations | Essential | Verified matrices and SHAP charts | 5 | 40 min |
| 7 · Streamlit | Essential | Two cutoffs, two families, validation and saved comparisons | 2, 5–6 | 50 min |
| 8 · Regression tests | Essential | Tests written alongside phases 1–7, then full run | 1–7 | 60 min |
| 9 · Packaging and docs | Essential | Reproducible installs, Docker fixes, concise attribution and commands | 3–8 | 40 min |
| 10 · Verification | Essential | Clean replay, application and image checks, final comparison | 8–9 | 45 min |

## 8. Dependencies and decision points

After review, validate the Python 3.12 dependency set first to avoid late wheel issues. Define the split and feature contract before running experiments. Develop tests with each change. Freeze the experiment matrix and selection rule before seeing new scores. Keep test rows out of model selection, SHAP background and debugging samples. Bind plots and app output to the same frozen artifacts. Write final README numbers from those artifacts only.

## 9. Benchmark and experiment matrix

**Primary metric — mean training-fold macro-F1.** Equal class weighting in the metric gives the 17.95% Enrolled class a voice, while precision penalizes excessive alerts. Report Dropout recall and precision immediately beside it, including missed dropouts and false alerts. There is no agreed cost for an error, so avoid inventing a threshold or optimizing recall alone.

**Protocol.** Keep the existing seed-42 stratified 80/20 split for a paired historical comparison. Materialize `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` once on the 3,539 training rows. Reuse the same indices for every applicable run and clone the entire pipeline for each fit. Retain the LR and DT settings in section 2. Fit balanced weights from each training fold. Use default class decisions throughout.

Run each applicable row for **both LR and DT**. These are proposed comparisons, with no projected scores. “Codes” keeps numerical category IDs solely as a historical diagnostic. “Two” one-hot encodes Marital status and Course (6 and 17 observed values). “All” additionally encodes Application mode, Previous qualification, Nacionality and each parent's qualification and occupation. “Ratios” includes only semesters available in that mode.

| ID | Weight | Ratios | Delta | Encoding | Purpose and controlled comparison |
|---|---|---|---|---|---|
| A | None | Off | Off | Codes | Original unweighted controls |
| B | Balanced | Off | Off | Codes | B − A isolates weighting |
| C | Balanced | On | Off | Codes | C − B isolates ratios |
| D | Balanced | Off | On | Codes | D − B isolates grade change, full only |
| E | Balanced | On | On | Codes | E − C checks grade change with ratios, full only |
| F | Balanced | Off | Off | Two | F − B measures low-cardinality encoding alone |
| G | Balanced | On | Full only | Two | G − E full or G − C early isolates encoding with engineered features, matching the current recipe |
| H | Balanced | On | Full only | All | H − G evaluates broader nominal encoding |
| I | None | On | Full only | All | H − I checks weighting after the combined changes |

**Selection.** A–G audit historical assumptions. Use H and I as deployment candidates because they avoid numerical ordering of nominal identifiers. Within each family, choose the higher early CV macro-F1 of H and I. Break exact ties by higher Dropout recall, then prefer unweighted. Carry the same weighting into Full so only information availability changes. This prioritizes the early use case and may forgo a better full-only setting. Report any regressions against G. Keep both families available. Freeze four configurations before final evaluation.

**Reporting.** Save `artifacts/cv.json` with recipe, seed, fold identifiers and split hashes, feature count, per-fold scores, unweighted fold means and population SD (ddof=0), plus pooled out-of-fold matrices. Record paired fold differences for each contrast. For every model report accuracy, balanced accuracy, macro and weighted F1, precision/recall/F1/support by class, raw and row-normalized matrices in fixed label order. Record zero-denominator metrics as zero with a warning. Log convergence failures. Compare training and validation scores before suggesting overfitting.

Refit on the full training partition and score the four frozen pipelines in one test pass. Save `artifacts/metrics.json` and linked plots. Compare to section 2's HEAD results by scenario and family, clearly identifying the new early DT as lacking a predecessor. Report full minus early differences, including alert counts and changes in SHAP rankings. Prior development already inspected this holdout. Reusing it permits comparison but cannot provide an independent estimate of generalization. Changing the seed would recycle previously seen students. Do not tune on the final table.

## 10. Testing strategy

Use small synthetic DataFrames for edge cases and the checked-in data for one integration path. Use pytest temporary directories for all writes.

| Test area | Evidence required |
|---|---|
| Loading and audit | Check the real fingerprint, dimensions, class counts and header cleanup. Exercise duplicate rows, whitespace, invalid and absent labels, malformed values and preserved feature nulls. |
| Train/test and fold isolation | Prove disjoint, exhaustive indices and consistent stratification. Put a unique category and extreme value only in validation. Inspect each fitted clone's encoder categories, imputer statistics and LR means against its training subset. Perturb held-out data and verify fitted state remains unchanged. |
| Feature availability | Check normal, zero and missing ratios, sign of grade delta and invalid counts. Mutate or delete all second-term sources and inject a future-derived column before selection. Early features and predictions must remain identical. Explicitly reject later fields passed directly to early inference. |
| Inference | Test both families and cutoffs with reordered columns, missing values and unseen codes. Round-trip each pipeline through joblib. Compare single-row, batch and edited-row predictions to the same raw inputs. Assert finite probabilities summing to one and label alignment. Fail clearly on mixed manifests. |
| Metrics and repeatability | Hand-check an asymmetric three-class matrix, including a class with no predictions. Verify means, SD, normalized rows, support and pooled fold counts. Repeat a small seeded experiment and compare splits, predictions and metrics. |
| Explainability and app | Assert SHAP feature/class dimensions and reconstruction. Check every displayed plot belongs to its selected model. Reproduce the grade edit from section 3, test a sample over age 60, switch modes and exercise missing-artifact recovery. |

## 11. Phase acceptance criteria

| Phase | Pass condition |
|---|---|
| 0 | Source, data, history, environments, measurements, historical claims and limitations recorded. Only this plan added. |
| 1 | No fitted transforms before partitioning. Missing cells and unseen categories work after serialization. Tree has no scaler. |
| 2 | All 36 fields assigned. Early inputs contain exactly the first 30 allowed names regardless of file order. Future-field mutation tests pass. |
| 3 | Five common validation folds cover every training row once. No test examples enter fit or selection. Exported results include all specified metrics and dispersion. |
| 4 | Every applicable paired contrast is reported for both families, including negative changes. Historical and new measurements are clearly labeled. |
| 5 | Four frozen pipelines reload. Each final matrix totals 885 with the expected row supports. Earlier prediction costs are quantified. |
| 6 | Four sets of labeled raw and normalized matrices and multiclass SHAP summaries render legibly with verified model and feature identities. |
| 7 | All four pages work. The user can score both modes with either model, see matching comparisons and understand limitations. No later fields enter Early. |
| 8 | Core pytest suite passes offline after dependency installation. Determinism and isolation assertions hold. |
| 9 | Fresh setup follows the README. Docker builds its own artifacts. Docs credit the dataset and team and contain only measured claims. |
| 10 | Clean reruns match, test and smoke checks are recorded, and the final comparison reconciles to saved metrics. Record any blocked step explicitly. |

## 12. Risks and mitigations

- **Optimistic results.** The split is historically exposed and the sample comes from one institution. Report descriptive comparisons, fold variation and scope. Avoid deployment or generalization claims.
- **Misleading scores.** Report precision alongside recall, class-level regressions, weighting choices and uncalibrated scores. Sensitive demographic and financial attributes can encode inequities. No demonstrated fairness or causal interpretation follows from SHAP.
- **Version and artifact drift.** Test pins on Python 3.12, retain the environment record, verify manifest and file hashes on load, and rebuild the whole set on a mismatch. Never silently fall back to old pickles.
- **Schedule pressure.** Reuse the existing CLI, plots and pages. If dependency or SHAP compatibility consumes the buffer, defer recommended automation and optional analysis first. Flag unmet acceptance criteria instead of reporting an untested release.

## 13. Estimated effort

Phase estimates total **455 minutes (7 h 35 min)** of focused implementation after planning, including core tests, leaving 25 minutes in eight hours. This assumes local wheels and an available Docker daemon. Start builds while reviewing outputs. **Recommended** AppTest automation and CI take roughly 20–40 additional minutes together. **Optional** pooling of infrequent nominal values or a separate sensitivity analysis excluding financial snapshots can follow in another session if the CV evidence warrants it. No performance improvement is a release requirement.

## 14. Explicit non-goals

No new dataset, model family, broad parameter search, target encoding, resampling campaign, threshold tuning, frontend rewrite, separate API, database, cloud deployment, distributed processing or experiment platform. No changes to upstream, history rewrites, committed model binaries or automated interventions. No live student data collection.

## 15. Final verification checklist for implementation

These checks remain pending until the plan is approved. Planned commands from a clean fork checkout follow.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python audit_data.py
python -m pytest -q
python model.py
python evaluate.py
streamlit run app.py
```

- [ ] Confirm `requirements-dev.txt` includes runtime requirements. Check the data and split hashes. Verify that no legacy files are needed.
- [ ] Run the frozen workflow in two clean output directories. Compare fold assignments, selected settings, predictions and matrices exactly, numerical scores within a documented floating-point tolerance. Use reruns to check reproducibility only. Recompute metrics from saved models and reconcile JSON, plots, app and README.
- [ ] Check the Streamlit health endpoint and exercise all pages, both modes and both families, including grade edits, invalid input and missing files.
- [ ] Run `docker compose build --no-cache` and `docker compose up -d` after stopping the local server. Inspect `docker compose ps`, verify `http://localhost:8501/_stcore/health`, score both modes inside the served app and run `docker compose down`.
- [ ] Review `git status --short`, staged diff and ignore rules for secrets, private records, row-level outputs, caches, models and plots. Retain only intentional aggregate benchmark information.
- [ ] Publish a concise README comparison of current and upgraded scores with absolute percentage-point changes, missed dropouts, Enrolled trade-offs, timing limits, reproducibility commands and remaining gaps. Keep dataset licensing separate from the repository's lack of an explicit code license.
- [ ] Credit AI4ALL Ignite and the original team using Git history, including Rishab / Rishab-rt, Dinesh Kumar Madasamy, Karthik Voruganti, Wilcy Victoria Lora, Sai Srujana Sri Vangapandu, Nola Olaniyi and Joshua Felipe Shields. Distinguish Dinesh's existing matrix/SHAP, weighting and feature work (`ad991df`, `457c53a`, `96d0f67`) from changes actually completed in the fork. Do not claim planned work as delivered.
