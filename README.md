# ICU Length of Stay Prediction — MIMIC-III (Multi-Diagnosis, Cloud Pipeline)

This project was part of the **Big Data and Cloud Computing** class at FCUP Porto.

Accurate prediction of ICU length of stay (LOS) is critical for resource and bed allocation, staff planning, and earlier discharge planning. This project builds and compares machine learning models to estimate LOS across **four cardiovascular diagnosis groups** — Heart Failure, Hypertension, Atrial Fibrillation, and CAD (Medical) — using the MIMIC-III database, a large, de-identified repository of real-world ICU clinical data.

Beyond predictive accuracy, the project emphasizes **cloud-scale data engineering**: moving a multi-gigabyte, high-frequency clinical dataset through a GCS + BigQuery pipeline, profiling bottlenecks, and distributing model training across a Dask cluster on Google Cloud. A second focus is **interpretability**, using SHAP to identify which clinical variables drive LOS predictions.

## Project pipeline

**1 — Cloud data pipeline (GCS + BigQuery)**
- Three-stage pipeline: raw MIMIC-III CSVs → GCS bucket `mimic-iii-bdcc26` (staging) → BigQuery dataset `bdcc26.mimic3` → filtered results pulled into Python
- Benchmarked BigQuery vs. local loading across reference tables: for small tables (e.g. `patients`, 46,520 rows) local loading is up to 20× faster (0.09s vs. 1.80s), while for larger tables (`inputevents`, 3.6M rows) BigQuery reaches time parity but uses ~27% less memory. BigQuery's real value is enabling server-side filtering on tables too large for local RAM, most notably `CHARTEVENTS`

**2 — Data preprocessing & base dataframe construction**
- Excluded `datetimeevents`, `labevents`/`microbiologyevents` (not linked to `ICUSTAY_ID`), `inputevents_cv` (superseded by Metavision), and `prescriptions` (superseded by actual administration records)
- Trained **separate models per diagnosis group** rather than one global model, since LOS drivers differ by disease type: Heart Failure (ICD-9 4280–4289), Hypertension (4010/4011/4019), Atrial Fibrillation (42731/42732), CAD Medical (41400/41401/4149)
- Base dataframe built via a single server-side BigQuery join; engineered features include age at admission, hospital-to-ICU admission lag (hours), number of prior ICU stays per admission, and binary co-diagnosis indicators for ICD-9 codes occurring >1,000 times
- Cleaning retained 5,857–9,951 unique ICU stays per group (from an initial 6,028–10,209)

**3 — Time-series feature engineering with BigQuery**
- Chart events, input events, and procedure events converted to daily tabular features (`ITEM_DAY` format) over a **3-day window**, chosen because later days are increasingly sparse given the LOS distribution
- Feature selection: top ITEMIDs ranked by both overall frequency and cross-patient coverage inside BigQuery, then the top-5 (chart events) / top-10 (inputs, procedures) by correlation with LOS were kept — Pearson for continuous measurements, point-biserial for boolean procedure flags
- Chart events aggregated by daily median; inputs/procedures aggregated by daily sum, with missing values filled as 0 where meaningful (no administration)
- **Profiling**: network transfer, not CPU, was the bottleneck (1.9 MB/s average, CPU <32%). A shared `BigQueryClient` caused internal locking that serialized the four group fetches; switching to a `ThreadPoolExecutor` with one dedicated client per thread resolved this. Each pipeline uses a 3-phase structure — candidate ITEMID ranking, correlation computation (server-side via `CORR()` where possible), and final filtered fetch — reducing `CHARTEVENTS` from 13.4 GB down to 0.12–0.23 GB per diagnosis group

**4 — Individual patient visualization**
- Deep dive into a single representative ICU stay (SUBJECT_ID 199, LOS 5.25 days): time series of vital signs, a combined medication administration timeline, and a procedure timeline

**5 — Statistical analysis**
- Final dataset: Heart Failure (4,461), Hypertension (7,781), Atrial Fibrillation (5,083), CAD Medical (4,654) ICU stays, 133–138 features each
- LOS is right-skewed across all groups (median 2.3–3.0 days, mean 3.9–5.0 days); age distributions peak around 70–80 years
- Missingness in engineered chart features rises sharply with day index (day 2–3: 20–55% missing, up to 87.5% for less common measurements), reflecting patients discharged before later observation windows
- In-hospital mortality ranges from 10.8% (CAD Medical) to 15.5% (Atrial Fibrillation)

**6 — Modelling**
- Features label-encoded, no upfront imputation; target LOS winsorized at the 1st/99th percentile on the training set only (e.g. Heart Failure max LOS clipped from 87 to 29 days)
- `GroupShuffleSplit` by `SUBJECT_ID` (80/20) to prevent leakage; `GridSearchCV` with `GroupKFold` for hyperparameter tuning, scored on negative MSE
- Missing values handled via MICE imputation (Random Forest estimator, `n_estimators=20`, `max_iter=10`) for RF, Ridge, and MLP; `HistGradientBoosting` handles `NaN` natively
- **Profiling-driven optimization**: MICE inside the CV loop accounted for ~71% of GridSearch runtime for Ridge; moving it outside the CV loop (pre-imputing once per group) reduced MICE fits from ~405 to 1 per group, at the cost of minor, accepted imputation leakage
- Four models compared: HistGradientBoosting (324 combos / 1,620 fits), Random Forest (81 / 405), MLP (90 / 450), Ridge (6 / 30)
- **Distributed compute**: a manually configured Dask cluster on Google Cloud Compute Engine (1 scheduler `n1-standard-4` + 4 workers `n1-standard-16`, 16 vCPUs/60 GB RAM each, 64 total threads / 247 GB RAM), dispatching one diagnosis group per worker via `joblib.Parallel`. Total wall time ≈2h16m (8,136s), vs. summed sequential runtimes of ~8h+

**7 — Cross-validation results**

| Group | Best model | CV RMSE | CV R² |
|---|---|---|---|
| Heart Failure | HistGB | 3.26 | 0.585 |
| Hypertension | HistGB | 2.59 | 0.692 |
| Atrial Fibrillation | HistGB | 3.53 | 0.590 |
| CAD Medical | HistGB | 2.34 | 0.666 |

- `HistGradientBoosting` was best in every group, closely followed by Random Forest. Ridge Regression failed catastrophically for Atrial Fibrillation (R² = −162) and CAD Medical (R² = −45) because its linear/Gaussian assumptions are strongly violated by the right-skewed LOS distribution
- Best HistGB configuration was largely consistent across groups: shallow trees (`max_depth=6`), many iterations (`max_iter=500`), small leaves (`min_samples_leaf=20`), low learning rate (`0.01`), near-zero L2 regularization — a slow-learning, high-regularization strategy suited to noisy, MICE-imputed clinical data
- Per-group runtime differences (e.g. Heart Failure finishing fastest for RF) were driven by which hyperparameters the grid search selected (tree depth, forest size), not by dataset size

**8 — Test set performance (HistGB)**

| Group | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| Heart Failure | 1.59 | 3.40 | 0.590 | 29.4% |
| Hypertension | 1.13 | 2.73 | 0.654 | 25.2% |
| Atrial Fibrillation | 1.77 | 4.11 | 0.592 | 30.0% |
| CAD Medical | 1.21 | 3.52 | 0.573 | 21.5% |

- Test performance closely tracked CV, outperforming both median and mean baselines by a wide margin in every group
- Shapiro-Wilk rejects normality of residuals in all groups (p≈0.000): residuals are tightly clustered for typical short stays, but the model systematically underpredicts the long-stay tail

**9 — SHAP interpretability**
- SHAP values computed with `TreeExplainer` on the best HistGB model per group
- **Glasgow Coma Scale components dominate across all four groups**: `Verbal_Response_3` is the single most important feature overall (mean |SHAP| 1.2–1.5 days), with `Eye_Opening_3` and `Motor_Response_3` also consistently ranking high — poor verbal response on day 3 is associated with substantially longer predicted LOS
- Invasive ventilation, respiratory rate, and IV fluid administration (Dextrose 5%, NaCl 0.9%) appear as consistent secondary drivers across groups
- Group-specific signals emerged: FiO₂ overtakes GCS as the top feature for Atrial Fibrillation; arterial blood pressure and Fentanyl are unique top features for Hypertension; central venous pressure and arterial line placement are unique for CAD Medical
- A waterfall-plot case study shows the model uses the *absence* of day-3 measurements as a learned signal for early discharge — a structural weakness of the 3-day feature window

## Limitations & future work
- **Three-day feature window** is the most critical limitation: short stays are partly predicted from the *absence* of later-day observations rather than genuine clinical trajectory reasoning, while accurately predicting long stays would benefit from later-day data that many patients never generate
- **Structural asymmetry**: long-stay patients are the most clinically important cases (highest resource demand), but MSE-trained models implicitly prioritize the majority of short-stay patients, making predictions systematically too optimistic at the tail
- Future directions: quantile regression targeting upper percentiles, survival-style time-to-discharge models, a two-stage pipeline (classify long-stay risk, then estimate duration), longitudinal re-estimation as the ICU stay progresses, and incorporating unstructured clinical notes via NLP

## Data access
MIMIC-III requires credentialed access through PhysioNet. Raw data is not included in this repository.
→ [Apply for access](https://physionet.org/content/mimiciii/)

## Repository structure

| Folder / File | Contents |
|---|---|
| `Notebook_ML.ipynb` | Notebook including explanations and analysis (ipynb) |
| `ICU_Length_of_Stay_Prediction.pdf` | Presentation slides summarising the project |
